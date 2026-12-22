"""Q3 — Which reference and threshold make drift alerts match real degradation?

Method
------
1. Treat alerting as a binary classifier of "degraded week" (the WAPE SLO).
2. Score every candidate signal with ROC AUC (threshold-free): the dataset-level
   drift share, an importance-weighted drift score, and single columns, for each
   reference × test family.
3. Calibrate thresholds **out of sample**: tune on 2011 (maximise F1, ties broken
   towards fewer alerts), evaluate on 2012, which the threshold never saw.
   The previous-year reference only exists in 2012: tuned on Jan–Jun, tested on
   Jul–Dec, and shown for completeness.
4. Compare policies on the same 2012 weeks: alerts raised vs degraded weeks caught,
   including a direct performance monitor (WAPE of Mon–Wed > SLO), which is
   possible here because the true counts arrive every hour.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from ..config import load_config
from ..metrics import wape
from ..plots import AQUA, BLUE, CRITICAL, GREEN, INK, INK2, NEUTRAL, ORANGE, VIOLET, save, style
from . import common

PVAL = {"ks", "chisquare", "z"}
TEST_START = pd.Timestamp("2012-01-01")


# ----------------------------------------------------------------------------- signals
def feature_importance(seed: int) -> pd.Series:
    model, _mv, ref, card = common.champion()
    est = model.unwrap_python_model().estimator
    val = ref[ref["split"] == "validation"]
    feats = card["features"]
    y = np.log1p(val["cnt"]) - np.log1p(val["base"])
    pi = permutation_importance(est, val[feats].astype(float), y, n_repeats=30, random_state=seed,
                                scoring="neg_mean_absolute_error")
    return pd.Series(pi.importances_mean, index=feats).clip(lower=0).sort_values(ascending=False)


def signal_frame(s: pd.DataFrame, importance: pd.Series) -> pd.DataFrame:
    """Long table: week, reference, method, signal name, value (higher = more drift)."""
    rows = []
    score_cols = [c[len("score__"):] for c in s.columns if c.startswith("score__")]
    w = importance / importance.sum()
    for (ref, m), g in s.groupby(["reference", "method"]):
        g = g.set_index("week")
        vals = {}
        for c in score_cols:
            v = g[f"score__{c}"]
            vals[c] = -np.log10(v.clip(lower=1e-300)) if g[f"test__{c}"].iloc[0] in PVAL else v
        vals["drift share (all columns)"] = g["drift_share"]
        vals["importance-weighted drift"] = sum(w[c] * vals[c] for c in w.index if c in vals)
        for name, v in vals.items():
            rows.append(pd.DataFrame({"week": g.index, "reference": ref, "method": m, "signal": name,
                                      "value": v.to_numpy(), "degraded": g["degraded"].to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def performance_monitor(scored: pd.DataFrame, weeks, slo: float) -> pd.Series:
    """Mid-week WAPE (Monday–Wednesday): known on Thursday 00:00, 4 days before the batch."""
    out = {}
    for wk in weeks:
        c = scored.loc[wk: wk + pd.Timedelta(hours=71)].dropna(subset=["cnt", "prediction"])
        out[wk] = wape(c["cnt"], c["prediction"])
    return pd.Series(out)


# ----------------------------------------------------------------------------- calibration
def calibrate(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Threshold maximising F1 on (x, y); ties -> the highest threshold (fewest alerts)."""
    best = (-1.0, np.inf)
    for t in np.unique(x.dropna()):
        a = x >= t
        tp = int((a & y).sum())
        f1 = 2 * tp / (a.sum() + y.sum()) if (a.sum() + y.sum()) else 0.0
        if f1 > best[0] + 1e-12 or (abs(f1 - best[0]) < 1e-12 and t > best[1]):
            best = (f1, float(t))
    return best


def evaluate(alert: pd.Series, y: pd.Series) -> dict:
    tp = int((alert & y).sum())
    return {"alerts": int(alert.sum()), "caught": tp, "degraded": int(y.sum()), "weeks": int(len(y)),
            "precision": tp / alert.sum() if alert.sum() else float("nan"),
            "recall": tp / y.sum() if y.sum() else float("nan")}


def calibrated_policies(sig: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ref, m, name), g in sig.groupby(["reference", "method", "signal"]):
        g = g.set_index("week").sort_index()
        g = g[np.isfinite(g["value"])]
        if len(g) < 10 or g["value"].nunique() < 2:
            continue
        split = pd.Timestamp("2012-07-01") if ref == "previous_year" else TEST_START
        cal, tst = g[g.index < split], g[g.index >= split]
        if cal["degraded"].sum() == 0 or tst["degraded"].sum() == 0:
            continue
        f1_cal, thr = calibrate(cal["value"], cal["degraded"])
        ev = evaluate(tst["value"] >= thr, tst["degraded"].astype(bool))
        rows.append({"reference": ref, "method": m, "signal": name, "threshold": thr, "f1_calibration": f1_cal,
                     "auc_all_weeks": roc_auc_score(g["degraded"], g["value"]),
                     "test_period": f"{tst.index.min():%Y-%m-%d}..{tst.index.max():%Y-%m-%d}", **ev,
                     "f1_test": 2 * ev["caught"] / (ev["alerts"] + ev["degraded"])})
    return pd.DataFrame(rows).sort_values("f1_test", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- figures
def plot_auc_heatmap(sig: pd.DataFrame, path):
    signals = ["drift share (all columns)", "importance-weighted drift", "r24", "prediction", "workingday",
               "holiday", "temp", "hum", "weathersit"]
    combos = [(r, m) for r in ["fixed", "rolling", "previous_year"] for m in ["ks", "wasserstein", "psi"]]
    mat = np.full((len(combos), len(signals)), np.nan)
    for i, (r, m) in enumerate(combos):
        for j, sname in enumerate(signals):
            g = sig[(sig.reference == r) & (sig.method == m) & (sig.signal == sname)]
            g = g[np.isfinite(g["value"])]
            if len(g) and g["value"].nunique() > 1 and g["degraded"].sum() > 0:
                mat[i, j] = roc_auc_score(g["degraded"], g["value"])
    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f18a59", "#b3261e"])
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    im = ax.imshow(mat, cmap=cmap, vmin=0.2, vmax=0.8, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if abs(mat[i, j] - 0.5) > 0.22 else INK)
    xl = {"drift share (all columns)": "drift share\n(all columns)", "importance-weighted drift": "importance-\nweighted drift"}
    ax.set_xticks(range(len(signals)), [xl.get(s, s) for s in signals], fontsize=8.5)
    ylab = {"fixed": "fixed", "rolling": "rolling", "previous_year": "prev. year"}
    mlab = {"ks": "KS/χ²", "wasserstein": "Wasserstein/JS", "psi": "PSI"}
    ax.set_yticks(range(len(combos)), [f"{ylab[r]} · {mlab[m]}" for r, m in combos], fontsize=8.5)
    ax.grid(False)
    for k in (2.5, 5.5):
        ax.axhline(k, color="white", lw=3)
    ax.axvline(0.5, color=INK, lw=1.2)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("ROC AUC vs degraded weeks (0.5 = coin flip)", color=INK2, fontsize=8.5)
    ax.set_title("Q3 · The dataset-level drift share is a coin flip; only target-adjacent columns carry signal")
    save(fig, path, "AUC over all available weeks (95; previous year: 50). Red = more drift in degraded weeks. "
                    "First column = what Evidently's 'dataset drift' verdict is based on.")


def plot_frontier(policies: list[dict], path):
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    n_deg = policies[0]["degraded"]
    ax.plot([0, 52], [0, n_deg], color=NEUTRAL, lw=1, ls=":")
    ax.text(40, n_deg * 40 / 52 - 0.45, "random alerting", color=INK2, fontsize=8, rotation=8)
    for p in policies:
        ax.scatter(p["alerts"], p["caught"], s=90, color=p["color"], edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(p["label"], (p["alerts"], p["caught"]), textcoords="offset points",
                    xytext=p.get("offset", (8, -3)), fontsize=8.5, color=INK, ha=p.get("ha", "left"))
    ax.set(xlabel="alerts raised in 2012 (52 weeks) — the on-call cost",
           ylabel=f"degraded weeks caught (of {n_deg})", xlim=(-2, 56), ylim=(-0.4, n_deg + 0.8),
           title="Q3 · Alert budget on unseen 2012 weeks: what each policy costs and catches")
    ax.set_yticks(range(n_deg + 1))
    save(fig, path, "Thresholds tuned on 2011 only. Upper-left is better. Counts arrive hourly, so the week's WAPE "
                    "is known when the batch runs: it is the definition of 'degraded', hence exact by construction.")


def plot_importance(imp: pd.Series, path):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    imp = imp.sort_values()
    ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
    ax.set(xlabel="permutation importance (MAE increase on the log-ratio target, validation)",
           title="What the model actually uses")
    for i, v in enumerate(imp.values):
        ax.text(v + imp.max() * 0.01, i, f"{v:.3f}", va="center", fontsize=8, color=INK2)
    save(fig, path, "weekday and hr never drift (every week has every hour and day); "
                    "weather columns drift every week but matter little to a ratio model.")


def plot_sweep(sig: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=True)
    specs = [("fixed", "wasserstein", "drift share (all columns)", "Fixed · drift share (Wasserstein/JS)"),
             ("fixed", "psi", "r24", "Fixed · PSI of r24 (demand momentum)")]
    for ax, (r, m, sname, title) in zip(axes, specs, strict=False):
        g = sig[(sig.reference == r) & (sig.method == m) & (sig.signal == sname)]
        g = g[g.week < TEST_START]
        ts = np.quantile(g["value"], np.linspace(0, 0.99, 120))
        prec, rec, n = [], [], []
        for t in ts:
            a = g["value"] >= t
            tp = (a & g["degraded"]).sum()
            prec.append(tp / a.sum() if a.sum() else np.nan)
            rec.append(tp / g["degraded"].sum())
            n.append(a.mean())
        ax.plot(ts, prec, color=BLUE, label="precision")
        ax.plot(ts, rec, color=ORANGE, label="recall")
        ax.plot(ts, n, color=NEUTRAL, ls="--", label="share of weeks alerted")
        ax.set(title=title, xlabel="threshold")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].legend(loc="center left")
    save(fig, path, "Calibration period (2011). Left: precision stays at the ~16% base rate until the threshold silences all but one week. "
                    "Right: a column the model relies on separates degraded weeks.")


def main() -> dict:
    cfg = load_config()
    style()
    figs = cfg.path("figures")
    s, perf, card = common.summary(), common.weekly_performance(), common.card()
    imp = feature_importance(cfg.seed)
    sig = signal_frame(s, imp)
    cal = calibrated_policies(sig)

    test_weeks = perf.index[perf.index >= TEST_START]
    y_test = perf.loc[test_weeks, "degraded"].astype(bool)

    def dataset_drift(ref, method):
        g = s[(s.reference == ref) & (s.method == method)].set_index("week")["dataset_drift"]
        g = g.reindex(test_weeks)
        mask = g.notna()
        return evaluate(g[mask].astype(bool), y_test[mask])

    pm = performance_monitor(common.scored(), list(perf.index), card["slo_wape_threshold"])
    pm_eval = evaluate((pm.reindex(test_weeks) > card["slo_wape_threshold"]), y_test)

    def as_eval(row) -> dict:
        return {k: (int(row[k]) if k in ("alerts", "caught", "degraded", "weeks") else float(row[k]))
                for k in ["alerts", "caught", "degraded", "weeks", "precision", "recall"]}

    def pick(ref, method, signal):
        r = cal[(cal.reference == ref) & (cal.method == method) & (cal.signal == signal)]
        return r.iloc[0].to_dict() if len(r) else None

    best_share = cal[(cal.signal == "drift share (all columns)") & (cal.reference != "previous_year")].iloc[0]
    r24_fixed = pick("fixed", "psi", "r24")
    weighted = cal[(cal.signal == "importance-weighted drift") & (cal.reference != "previous_year")].iloc[0]
    policies = [
        {"label": "Out of the box (fixed, Evidently default)", **dataset_drift("fixed", "default"),
         "color": CRITICAL, "offset": (-6, -18), "ha": "right"},
        {"label": "Rolling 4 weeks, Evidently default", **dataset_drift("rolling", "default"), "color": ORANGE,
         "offset": (8, 8)},
        {"label": "Previous year, Evidently default", **dataset_drift("previous_year", "default"), "color": AQUA,
         "offset": (8, -3)},
        {"label": f"Best calibrated drift share ({best_share.reference}, {best_share.method})",
         **as_eval(best_share),
         "color": NEUTRAL, "offset": (8, 7)},
        {"label": f"Importance-weighted drift ({weighted.reference}, {weighted.method})",
         **as_eval(weighted),
         "color": VIOLET, "offset": (8, -16)},
        {"label": "Fixed ref · PSI(r24) ≥ calibrated threshold",
         **as_eval(r24_fixed),
         "color": BLUE, "offset": (8, 7)},
        {"label": "Early warning: Mon–Wed WAPE > SLO (Thursday)", **pm_eval, "color": GREEN, "offset": (8, -16)},
        {"label": "Weekly WAPE SLO check (same time as the drift report)", "alerts": int(y_test.sum()),
         "caught": int(y_test.sum()), "degraded": int(y_test.sum()), "weeks": len(y_test), "precision": 1.0,
         "recall": 1.0, "color": INK, "offset": (8, 4)},
    ]
    plot_auc_heatmap(sig, figs / "q3_auc_heatmap.png")
    plot_frontier(policies, figs / "q3_alert_frontier.png")
    plot_importance(imp, figs / "q3_feature_importance.png")
    plot_sweep(sig, figs / "q3_threshold_sweep.png")

    out = cfg.path("reports") / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    cal.to_csv(out / "q3_calibrated_policies.csv", index=False)
    auc_share = (sig[(sig.signal == "drift share (all columns)") & np.isfinite(sig.value)].groupby(["reference", "method"])
                 .apply(lambda g: roc_auc_score(g["degraded"], g["value"])).rename("auc").reset_index())
    result = {
        "feature_importance": imp.round(4).to_dict(),
        "auc_drift_share": auc_share.to_dict(orient="records"),
        "policies_2012": [{k: v for k, v in p.items() if k not in ("color", "offset")} for p in policies],
        "recommended_drift_rule": {"reference": "fixed", "method": "psi", "column": "r24",
                                   "threshold": r24_fixed["threshold"], **{k: r24_fixed[k] for k in
                                   ["alerts", "caught", "precision", "recall", "auc_all_weeks"]}},
        "top_calibrated": cal.head(10).to_dict(orient="records"),
    }
    common.save_json(result, "q3_alert_calibration.json")
    return result


if __name__ == "__main__":
    import json
    r = main()
    print(json.dumps({k: r[k] for k in ["auc_drift_share", "policies_2012", "recommended_drift_rule"]},
                     indent=1, default=str))
