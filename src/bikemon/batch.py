"""The weekly batch monitoring job.

For every completed ISO week it produces:

* the week's performance: MAE, WAPE, naive-baseline MAE, skill, and whether the
  week breaches the degradation SLO;
* an Evidently data-drift report against **three references** (fixed training
  period, rolling previous 4 weeks, same week of the previous year), scored with
  **four test families** (Evidently default, KS/chi², Wasserstein/JS, PSI);
* the Evidently HTML report of the out-of-the-box configuration, per reference;
* one row per (week, reference, method) in ``reports/weekly_summary.parquet``;
* MLflow metrics logged step-wise (step = production week number), so the
  MLflow UI shows drift and MAE as time series.

The job is **idempotent and incremental**: weeks already in the summary are
skipped, so it can run on a schedule (``--loop``) while the replay is feeding the
service, exactly like a nightly/weekly cron job in production.

Run:
    python -m bikemon.batch                     # offline scoring, all weeks
    python -m bikemon.batch --source log --loop # monitor the live service
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlflow
import pandas as pd

from . import tracking
from .config import load_config
from .drift import METHODS, REFERENCE_TYPES, build_reference, evidently_drift, save_html_shared_bundle
from .metrics import degraded, performance
from .scoring import production_weeks, score_from_log, score_offline, week_slice


def run(source: str = "offline", methods: tuple[str, ...] = tuple(METHODS), html: bool = True,
        full_refresh: bool = False, log_mlflow: bool = True, verbose: bool = True) -> pd.DataFrame:
    cfg = load_config()
    mon = cfg["monitoring"]
    model, mv, reference, card = tracking.load_champion(cfg)
    if source == "offline":
        scored = score_offline(model, reference, cfg)
    else:
        db = cfg.path("prediction_db")
        if not Path(db).exists():
            if verbose:
                print("[batch] no prediction log yet")
            return pd.DataFrame()
        scored = score_from_log(db, reference, cfg)

    reports_dir = cfg.path("reports")
    summary_path = reports_dir / "weekly_summary.parquet"
    done: set = set()
    previous = pd.DataFrame()
    if summary_path.exists() and not full_refresh:
        previous = pd.read_parquet(summary_path)
        done = set(pd.to_datetime(previous["week"]).unique())

    observed_until = scored.index[scored["cnt"].notna() & (scored["split"] == "production")].max() \
        if (scored["split"] == "production").any() else None
    if observed_until is None:
        return previous
    weeks = [w for w in production_weeks(cfg, until=observed_until) if w not in done]
    if not weeks:
        if verbose:
            print(f"[batch] up to date (data until {observed_until})")
        return previous

    all_weeks = production_weeks(cfg)
    val_wape, tol = card["val_wape"], mon["slo_tolerance"]
    rows = []
    for week in weeks:
        t0 = time.time()
        cur = week_slice(scored, week)
        perf = performance(cur)
        base = {"week": week, "week_index": all_weeks.index(week) + 1,
                "model_version": int(mv.version), **perf,
                "degraded": bool(degraded(perf["wape"], val_wape, tol))}
        for ref_type in REFERENCE_TYPES:
            ref = build_reference(ref_type, week, reference, scored, mon["rolling_weeks"])
            if ref is None:
                continue
            for method in methods:
                res = evidently_drift(cur, ref, mon["numerical"], mon["categorical"], method,
                                      mon["evidently_drift_share"], ref_type,
                                      keep_snapshot=html and method == "default")
                if res.snapshot is not None:
                    save_html_shared_bundle(
                        res.snapshot,
                        reports_dir / "evidently" / ref_type / f"{week:%Y-%m-%d}.html",
                        reports_dir / "evidently" / "_assets")
                rows.append({**base, **res.flat()})
        if verbose:
            print(f"[batch] week {week:%Y-%m-%d}  WAPE={perf['wape']:.3f}  "
                  f"degraded={base['degraded']!s:5}  ({time.time() - t0:.1f}s)")

    new = pd.DataFrame(rows)
    summary = pd.concat([previous, new], ignore_index=True) if len(previous) else new
    summary = summary.sort_values(["week", "reference", "method"]).reset_index(drop=True)
    summary.to_parquet(summary_path)
    summary.to_csv(reports_dir / "weekly_summary.csv", index=False)
    _write_index(summary, reports_dir)
    if log_mlflow:
        _log_mlflow(new, cfg, mv, source)
    return summary


def _write_index(summary: pd.DataFrame, reports_dir: Path) -> None:
    """A small HTML table linking every weekly Evidently report."""
    d = summary[summary["method"] == "default"]
    piv = d.pivot_table(index=["week", "wape", "degraded"], columns="reference",
                        values="drift_share").reset_index()
    rows = []
    for _, r in piv.iterrows():
        wk = pd.Timestamp(r["week"]).strftime("%Y-%m-%d")
        cells = []
        for ref in REFERENCE_TYPES:
            v = r.get(ref)
            cells.append("<td>–</td>" if pd.isna(v) else
                         f'<td><a href="evidently/{ref}/{wk}.html">{v:.0%}</a></td>')
        cls = ' class="bad"' if r["degraded"] else ""
        rows.append(f"<tr{cls}><td>{wk}</td><td>{r['wape']:.3f}</td>"
                    f"<td>{'yes' if r['degraded'] else 'no'}</td>{''.join(cells)}</tr>")
    html = f"""<!doctype html><meta charset="utf-8"><title>Weekly drift reports</title>
<style>body{{font:14px system-ui;margin:2rem;color:#1f2937}}table{{border-collapse:collapse}}
td,th{{padding:4px 10px;border-bottom:1px solid #e5e7eb;text-align:right}}
tr.bad td{{background:#fef2f2}}a{{color:#2563eb}}</style>
<h1>Weekly Evidently drift reports</h1>
<p>Out-of-the-box Evidently configuration. Cells show the share of drifted columns
(dataset drift when &ge; 50%). Red rows breach the degradation SLO.</p>
<table><tr><th>week</th><th>WAPE</th><th>degraded</th><th>fixed</th><th>rolling</th><th>previous year</th></tr>
{''.join(rows)}</table>"""
    (reports_dir / "index.html").write_text(html, encoding="utf-8")


def _log_mlflow(new: pd.DataFrame, cfg, mv, source: str) -> None:
    tracking.setup(cfg)
    mlflow.set_experiment(experiment_id=tracking.ensure_experiment(cfg["mlflow"]["experiment_monitoring"], cfg))
    with mlflow.start_run(run_name=f"weekly-batch-{source}-{pd.Timestamp.now():%Y%m%d-%H%M%S}"):
        mlflow.set_tags({"model_version": mv.version, "source": source})
        for _wk, g in new.groupby("week"):
            step = int(g["week_index"].iloc[0])
            first = g.iloc[0]
            metrics = {"mae": first["mae"], "wape": first["wape"], "skill": first["skill"],
                       "degraded": float(first["degraded"])}
            for _, r in g.iterrows():
                metrics[f"drift_share__{r['reference']}__{r['method']}"] = r["drift_share"]
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)
        reports_dir = cfg.path("reports")
        mlflow.log_artifact(str(reports_dir / "weekly_summary.csv"))
        mlflow.log_artifact(str(reports_dir / "index.html"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["offline", "log"], default="offline")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--full-refresh", action="store_true", help="recompute every week")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--loop", action="store_true", help="poll for newly completed weeks")
    ap.add_argument("--interval", type=float, default=20.0, help="seconds between polls")
    args = ap.parse_args()
    kw = dict(source=args.source, methods=tuple(args.methods.split(",")), html=not args.no_html,
              log_mlflow=not args.no_mlflow)
    if not args.loop:
        s = run(full_refresh=args.full_refresh, **kw)
        print(json.dumps({"weeks": int(s["week"].nunique()) if len(s) else 0}))
        return
    while True:
        try:
            run(**kw)
        except Exception as exc:  # keep the scheduler alive, like a real cron
            print(f"[batch] error: {exc!r}")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
