"""Train, validate and register the champion model.

Pipeline (all time-ordered, nothing is ever shuffled):

1. Rolling-origin CV on 2011-01-08 .. 2011-02-14 to pick hyper-parameters.
2. Hold-out validation on 2011-02-15 .. 2011-02-28 -> validated MAE / WAPE.
   The validated WAPE becomes the anchor of the degradation SLO.
3. Refit on the whole training period (2011-01-08 .. 2011-02-28).
4. Build the **reference dataset** = the training period with model inputs,
   out-of-fold predictions and actuals. It is logged *with the model version*,
   so a drift report is always computed against the data that version learnt from.
5. Log everything in MLflow, register the model, and point @champion at it.

Run:  python -m bikemon.train
"""
from __future__ import annotations

import itertools
import json
import tempfile
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

from . import tracking
from .config import load_config
from .data import load_hourly, sha256
from .features import build_frame, model_input, to_count
from .metrics import mae, wape
from .model import BikeDemandModel, make_estimator


def _window(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    w = frame.loc[(frame.index >= start) & (frame.index < end)]
    return w[w["cnt"].notna() & w["base"].notna()]


def rolling_origin_folds(train: pd.DataFrame, n_folds: int = 3):
    """Expanding-window folds: train on all weeks before, validate on the next week."""
    first, last = train.index.min(), train.index.max()
    mondays = pd.date_range(first.normalize(), last, freq="W-MON")
    full_weeks = [w for w in mondays if w >= first and w + pd.Timedelta(hours=167) <= last]
    for w in full_weeks[-n_folds:]:
        tr = train[train.index < w]
        va = train[(train.index >= w) & (train.index < w + pd.Timedelta(days=7))]
        yield tr, va


def cross_validate(train: pd.DataFrame, features, categorical, seed, max_iter, grid) -> pd.DataFrame:
    rows = []
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values, strict=False))
        maes = []
        for tr, va in rolling_origin_folds(train):
            est = make_estimator(features, categorical, seed, max_iter, **params)
            est.fit(tr[features], tr["y"])
            maes.append(mae(va["cnt"], to_count(va["base"], est.predict(va[features]))))
        rows.append({**params, "cv_mae": float(np.mean(maes)), "cv_mae_std": float(np.std(maes))})
    return pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)


def out_of_fold_predictions(train: pd.DataFrame, features, categorical, seed, max_iter, params) -> pd.Series:
    """Blocked (by ISO week) cross-fitted predictions for the reference period.

    In-sample predictions are smoother than production predictions, which would
    bias the prediction-drift check. Each week is predicted by a model that never
    saw it.
    """
    wk = train.index.to_period("W-SUN").start_time
    pred = pd.Series(np.nan, index=train.index)
    for w in pd.Index(wk).unique():
        m = wk == w
        est = make_estimator(features, categorical, seed, max_iter, **params)
        est.fit(train.loc[~m, features], train.loc[~m, "y"])
        pred[m] = to_count(train.loc[m, "base"], est.predict(train.loc[m, features]))
    return pred


def naive_count_model_val(frame: pd.DataFrame, cfg) -> float:
    """Ablation: same model on the raw count, without the ratio target."""
    p = cfg["periods"]
    feats = [f for f in cfg.features if f != "r24"]
    tr = _window(frame, p["train_start"], p["val_start"])
    va = _window(frame, p["val_start"], p["train_end"])
    est = make_estimator(feats, cfg["model"]["categorical"], cfg.seed, cfg["model"]["max_iter"])
    est.fit(tr[feats], tr["cnt"])
    return mae(va["cnt"], est.predict(va[feats]))


def main() -> dict:
    cfg = load_config()
    p, mcfg = cfg["periods"], cfg["model"]
    feats, cats, seed = cfg.features, mcfg["categorical"], cfg.seed

    frame = build_frame(load_hourly(cfg))
    fit_part = _window(frame, p["train_start"], p["val_start"])
    val_part = _window(frame, p["val_start"], p["train_end"])
    full = _window(frame, p["train_start"], p["train_end"])

    # 1. hyper-parameter search
    cv = cross_validate(fit_part, feats, cats, seed, mcfg["max_iter"], mcfg["grid"])
    best = {k: cv.loc[0, k] for k in mcfg["grid"]}
    best = {k: (int(v) if float(v).is_integer() and k == "max_leaf_nodes" else float(v)) for k, v in best.items()}

    # 2. validation on the time-ordered hold-out
    est = make_estimator(feats, cats, seed, mcfg["max_iter"], **best).fit(fit_part[feats], fit_part["y"])
    val_pred = to_count(val_part["base"], est.predict(val_part[feats]))
    val = {
        "val_mae": mae(val_part["cnt"], val_pred),
        "val_wape": wape(val_part["cnt"], val_pred),
        "val_mae_naive_baseline": mae(val_part["cnt"], val_part["base"]),
        "val_mae_raw_count_model": naive_count_model_val(frame, cfg),
        "val_mean_demand": float(val_part["cnt"].mean()),
    }
    val["val_skill"] = 1 - val["val_mae"] / val["val_mae_naive_baseline"]

    # 3. refit on the whole training period
    final = make_estimator(feats, cats, seed, mcfg["max_iter"], **best).fit(full[feats], full["y"])

    # 4. reference dataset (saved with the model version)
    reference = full[feats + ["base", "cnt"]].copy()
    reference["prediction"] = out_of_fold_predictions(full, feats, cats, seed, mcfg["max_iter"], best)
    reference["split"] = np.where(reference.index >= p["val_start"], "validation", "train")
    reference.index.name = "ts"

    tol = cfg["monitoring"]["slo_tolerance"]
    card = {
        "model_name": mcfg["name"],
        "features": feats,
        "categorical": cats,
        "target": mcfg["target_transform"],
        "train_period": [p["train_start"], p["train_end"]],
        "validation_period": [p["val_start"], p["train_end"]],
        "hyperparameters": best,
        **{k: round(v, 6) for k, v in val.items()},
        "slo_tolerance": tol,
        "slo_wape_threshold": round((1 + tol) * val["val_wape"], 6),
        "data_sha256": sha256(cfg.raw_data_path),
        "feature_support": {c: [float(full[c].min()), float(full[c].max())]
                            for c in ["temp", "atemp", "hum", "windspeed", "r24"]},
        "seed": seed,
    }

    # 5. MLflow logging + registry
    client = tracking.setup(cfg)
    mlflow.set_experiment(experiment_id=tracking.ensure_experiment(cfg["mlflow"]["experiment_training"], cfg))
    with mlflow.start_run(run_name="train-champion") as run, tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        mlflow.log_params({**best, "max_iter": mcfg["max_iter"], "features": ",".join(feats),
                           "train_start": p["train_start"], "train_end": p["train_end"],
                           "val_start": p["val_start"], "seed": seed})
        mlflow.log_metrics({k: float(v) for k, v in val.items()})
        mlflow.set_tags({"project": "M3-bike-drift", "data_sha256": card["data_sha256"]})
        cv.to_csv(tmp / "cv_results.csv", index=False)
        mlflow.log_artifact(str(tmp / "cv_results.csv"), "training")

        mon = tmp / "monitoring"
        mon.mkdir()
        reference.to_parquet(mon / "reference.parquet")
        (mon / "model_card.json").write_text(json.dumps(card, indent=2))
        mlflow.log_artifacts(str(mon), "monitoring")

        joblib.dump({"estimator": final, "features": feats}, tmp / "estimator.joblib")
        example = model_input(full.head(5), feats)
        wrapper = BikeDemandModel(feats)
        wrapper.estimator = final
        signature = infer_signature(example, wrapper.predict(None, example))
        info = mlflow.pyfunc.log_model(
            name="model", python_model=BikeDemandModel(),
            artifacts={"estimator": str(tmp / "estimator.joblib")},
            code_paths=[str(Path(__file__).parent)],
            signature=signature, input_example=example,
            registered_model_name=mcfg["name"],
        )
        version = info.registered_model_version
        client.set_registered_model_alias(mcfg["name"], mcfg["alias"], version)
        client.update_model_version(mcfg["name"], version,
                                    description=f"HGB log-ratio day-ahead model. val WAPE={val['val_wape']:.3f}")

    # local copies for the dashboard / report
    out = cfg.path("artifacts")
    reference.to_parquet(out / "reference.parquet")
    (out / "model_card.json").write_text(json.dumps({**card, "model_version": version,
                                                     "run_id": run.info.run_id}, indent=2))
    cv.to_csv(out / "cv_results.csv", index=False)
    print(json.dumps({"version": version, "best": best, **{k: round(v, 4) for k, v in val.items()}}, indent=2))
    return card


if __name__ == "__main__":
    main()
