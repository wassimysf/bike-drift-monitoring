"""Q1 — With the fixed reference, how many weeks are flagged, and how many really degrade?

Outputs
-------
* confusion counts per test family (flagged vs degraded), fixed reference
* SLO sensitivity (15 / 25 / 40% tolerance)
* the MAE trap: how many weeks a raw-MAE rule would call "degraded"
* ablation: the naive raw-count model, which degrades every week
* figures: q1_timeline.png, q1_mae_trap.png, q1_ablation.png
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from ..config import load_config
from ..data import load_hourly
from ..features import build_frame
from ..metrics import wape
from ..model import make_estimator
from ..plots import BLUE, CRITICAL, INK2, NEUTRAL, ORANGE, save, style
from . import common

COL_ORDER = ["temp", "atemp", "hum", "windspeed", "weathersit", "r24", "prediction",
             "holiday", "workingday", "weekday", "hr"]


def confusion(s: pd.DataFrame, reference: str = "fixed") -> pd.DataFrame:
    rows = []
    drift_cols = [c for c in s.columns if c.startswith("drifted__")]
    for m, g in s[s["reference"] == reference].groupby("method"):
        flagged = g["dataset_drift"].astype(bool)
        any_col = g[drift_cols].any(axis=1)
        deg = g["degraded"].astype(bool)
        tests = sorted({g[c].iloc[0] for c in g.columns if c.startswith("test__")})
        rows.append({
            "method": m, "tests_used": "/".join(tests), "weeks": len(g),
            "flagged_dataset_drift": int(flagged.sum()), "flagged_any_column": int(any_col.sum()),
            "degraded": int(deg.sum()), "flagged_and_degraded": int((flagged & deg).sum()),
            "precision": float((flagged & deg).sum() / max(flagged.sum(), 1)),
            "recall": float((flagged & deg).sum() / max(deg.sum(), 1)),
            "mean_drift_share": float(g["drift_share"].mean()),
            "column_alerts_total": int(g[drift_cols].sum().sum()),
        })
    return pd.DataFrame(rows)


def naive_model_weekly(cfg) -> pd.Series:
    """Ablation: same estimator trained on the raw count (no ratio target, no r24)."""
    p = cfg["periods"]
    feats = [f for f in cfg.features if f != "r24"]
    frame = build_frame(load_hourly(cfg))
    tr = frame.loc[p["train_start"]:p["train_end"]].iloc[:-1]
    tr = tr[tr["cnt"].notna()]
    est = make_estimator(feats, cfg["model"]["categorical"], cfg.seed, cfg["model"]["max_iter"]).fit(tr[feats], tr["cnt"])
    prod = frame[(frame.index >= p["first_production_week"]) & (frame.index < p["production_end"]) & frame["observed"]]
    pred = pd.Series(est.predict(prod[feats]), index=prod.index)
    wk = prod.index.to_period("W-SUN").start_time
    return pd.Series({w: wape(prod.loc[wk == w, "cnt"], pred[wk == w]) for w in pd.Index(wk).unique()})


def plot_timeline(s: pd.DataFrame, perf: pd.DataFrame, card: dict, path):
    fixed = s[(s["reference"] == "fixed") & (s["method"] == "default")].set_index("week").sort_index()
    weeks = fixed.index
    fig = plt.figure(figsize=(12, 7.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 0.8, 1.6], hspace=0.38)

    ax = fig.add_subplot(gs[0])
    thr = card["slo_wape_threshold"]
    ax.plot(weeks, perf.loc[weeks, "wape"], color=BLUE, lw=1.8, label="weekly WAPE (MAE / mean demand)")
    ax.axhline(card["val_wape"], color=INK2, lw=1, ls=":")
    ax.axhline(thr, color=CRITICAL, lw=1, ls="--")
    ax.text(weeks[-1], 0.735, f"degradation SLO: WAPE > {thr:.3f}  (validated {card['val_wape']:.3f} + 25%)",
            fontsize=8, color=CRITICAL, ha="right", va="top")
    deg = perf.loc[weeks][perf.loc[weeks, "degraded"]]
    ax.scatter(deg.index, deg["wape"], s=36, color=CRITICAL, zorder=3, label=f"degraded week ({len(deg)})",
               edgecolor="white", linewidth=1.5)
    ax.set(ylabel="WAPE", title="Q1 · Every week is flagged as drifted, but only 13 really degrade")
    ax.set_ylim(0.1, 0.78)
    ax.legend(loc="upper left", ncols=2)

    ax2 = fig.add_subplot(gs[1], sharex=ax)
    ax2.bar(weeks, fixed["drift_share"], width=5, color=BLUE)
    ax2.axhline(0.5, color=INK2, lw=1, ls="--")
    ax2.text(weeks[-1], 0.97, "dashed line = Evidently dataset-drift threshold (50% of columns)", fontsize=8,
             color=INK2, ha="right", va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax2.set_ylim(0, 1.08)
    ax2.set(ylabel="share of\ndrifted columns")
    ax2.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax2.set_title(f"Evidently default vs fixed reference → dataset drift in {int(fixed['dataset_drift'].sum())}/"
                  f"{len(fixed)} weeks", fontsize=10, fontweight="normal", color=INK2)

    ax3 = fig.add_subplot(gs[2], sharex=ax)
    mat = np.array([fixed[f"drifted__{c}"].astype(float).to_numpy() for c in COL_ORDER])
    x = (weeks - pd.Timedelta(days=3)).to_numpy()
    ax3.pcolormesh(np.append(x, x[-1] + np.timedelta64(7, "D")), np.arange(len(COL_ORDER) + 1), mat,
                   cmap=ListedColormap(["#f1f1f1", BLUE]), edgecolors="white", linewidth=0.6)
    ax3.set_yticks(np.arange(len(COL_ORDER)) + 0.5,
                   [f"{c}  ({fixed[f'test__{c}'].iloc[0]})" for c in COL_ORDER], fontsize=8)
    ax3.invert_yaxis()
    ax3.grid(False)
    for w in deg.index:
        ax3.axvline(w, color=CRITICAL, lw=1, alpha=0.8)
    ax3.set_title("Column-level drift flags (blue = drifted). Red lines = degraded weeks.",
                  fontsize=10, fontweight="normal", color=INK2)
    for a in (ax, ax2):
        plt.setp(a.get_xticklabels(), visible=False)
    save(fig, path, "Fixed reference = training period (2011-01-08 → 2011-02-28). Out-of-the-box Evidently: "
                    "Wasserstein/Jensen-Shannon because the reference has > 1,000 rows.")


def plot_mae_trap(perf: pd.DataFrame, card: dict, path):
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True)
    mae_thr = card["val_mae"] * (1 + card["slo_tolerance"])
    mae_flag = perf["mae"] > mae_thr
    axes[0].plot(perf.index, perf["mae"], color=ORANGE, lw=1.8)
    axes[0].axhline(mae_thr, color=CRITICAL, ls="--", lw=1)
    axes[0].scatter(perf.index[mae_flag], perf["mae"][mae_flag], s=14, color=CRITICAL, zorder=3)
    axes[0].set(ylabel="MAE (rentals / hour)",
                title=f"Raw MAE rule (MAE > 1.25 × validated MAE) → {int(mae_flag.sum())}/{len(perf)} weeks 'degraded'")
    axes[0].fill_between(perf.index, 0, perf["mean_demand"] / 3, color=NEUTRAL, alpha=0.25, lw=0,
                         label="mean demand ÷ 3 (scale only)")
    axes[0].legend(loc="upper left")
    thr = card["slo_wape_threshold"]
    w_flag = perf["degraded"]
    axes[1].plot(perf.index, perf["wape"], color=BLUE, lw=1.8)
    axes[1].axhline(thr, color=CRITICAL, ls="--", lw=1)
    axes[1].scatter(perf.index[w_flag], perf["wape"][w_flag], s=24, color=CRITICAL, zorder=3)
    axes[1].set(ylabel="WAPE", title=f"Scale-free WAPE rule (the SLO) → {int(w_flag.sum())}/{len(perf)} weeks degraded")
    save(fig, path, "MAE grows with demand (summer ≈ 3× winter) even when the model is equally good: "
                    "'MAE above validation' mostly measures the season.")


def plot_ablation(perf: pd.DataFrame, naive: pd.Series, card: dict, path):
    fig, ax = plt.subplots(figsize=(12, 3.8))
    naive = naive.reindex(perf.index)
    ax.plot(perf.index, naive, color=ORANGE, lw=1.8, label="naive model: raw counts, no lag features")
    ax.plot(perf.index, perf["wape"], color=BLUE, lw=1.8, label="champion: log-ratio to weekly baseline")
    ax.axhline(card["slo_wape_threshold"], color=CRITICAL, ls="--", lw=1)
    n_bad = int((naive > card["slo_wape_threshold"]).sum())
    ax.set(ylabel="WAPE", title=f"Ablation · Same drift, different model: SLO breached in {n_bad}/{len(perf)} weeks "
                                f"(naive) vs {int(perf['degraded'].sum())} (champion)")
    ax.legend(loc="upper left")
    save(fig, path, f"Validation MAE: champion {card['val_mae']:.1f}, naive {card['val_mae_raw_count_model']:.1f} — "
                    "offline validation could not tell them apart. Drift is a property of the data; "
                    "degradation is a property of model × data.")


def main() -> dict:
    cfg = load_config()
    style()
    figs = cfg.path("figures")
    s, perf, card = common.summary(), common.weekly_performance(), common.card()
    conf = confusion(s, "fixed")
    conf_all = pd.concat([confusion(s, r).assign(reference=r) for r in ["fixed", "rolling", "previous_year"]])
    naive = naive_model_weekly(cfg)
    plot_timeline(s, perf, card, figs / "q1_timeline.png")
    plot_mae_trap(perf, card, figs / "q1_mae_trap.png")
    plot_ablation(perf, naive, card, figs / "q1_ablation.png")

    sens = {}
    for tol in cfg["monitoring"]["slo_sensitivity"]:
        sens[str(tol)] = int((perf["wape"] > (1 + tol) * card["val_wape"]).sum())
    out = cfg.path("reports") / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    conf_all.to_csv(out / "q1_confusion_all_references.csv", index=False)
    deg = perf[perf["degraded"]][["wape", "skill", "mean_demand"]]
    hourly = load_hourly(cfg)
    deg_ctx = []
    for w, r in deg.iterrows():
        h = hourly.loc[w: w + pd.Timedelta(hours=167)]
        deg_ctx.append({"week": f"{w:%Y-%m-%d}", "wape": round(r["wape"], 3), "skill": round(r["skill"], 3),
                        "holiday_days": int(h["holiday"].resample("D").max().fillna(0).sum()),
                        "max_temp_celsius": round(float(h["temp"].max() * 41), 1),
                        "hours_heavy_weather": int((h["weathersit"] >= 3).sum()),
                        "missing_hours": int((~h["observed"]).sum())})
    result = {
        "weeks": int(len(perf)),
        "degraded_weeks": int(perf["degraded"].sum()),
        "slo_wape_threshold": card["slo_wape_threshold"],
        "fixed_reference_confusion": conf.to_dict(orient="records"),
        "slo_sensitivity_degraded_weeks": sens,
        "raw_mae_rule_degraded_weeks": int((perf["mae"] > card["val_mae"] * (1 + card["slo_tolerance"])).sum()),
        "naive_model_weeks_breaching_slo": int((naive.reindex(perf.index) > card["slo_wape_threshold"]).sum()),
        "naive_model_mean_wape": float(naive.mean()), "champion_mean_wape": float(perf["wape"].mean()),
        "degraded_week_context": deg_ctx,
    }
    common.save_json(result, "q1_fixed_reference.json")
    return result


if __name__ == "__main__":
    import json
    print(json.dumps(main(), indent=1, default=str))
