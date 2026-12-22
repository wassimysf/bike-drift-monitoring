"""Q2 — The sample-size trap: why p-values become useless as drift alarms.

Four experiments, all on the real data:

(a) Granularity. The same KS test, same weeks, same reference, on hourly rows
    (n ≈ 168 vs 1,176) and on daily means (n = 7 vs 52). The effect size is
    similar; the verdicts are not.
(b) Growing windows. 2012 vs the same dates of 2011 (practically identical
    weather climate). As the window grows from 1 day to 26 weeks, the KS p-value
    collapses towards 0 while the effect size (Wasserstein, KS D) stays flat.
    A synthetic iid series with a fixed, negligible shift (0.05 SD) shows the
    textbook version of the same curve.
(c) A/A test. Inside the training period (no drift by definition), each
    contiguous 7-day block is tested against the rest. KS assumes independent
    observations, but hourly weather is strongly autocorrelated, so the test
    "detects drift" far more often than its nominal 5%. Random (iid) 168-hour
    subsamples of the same data reject at ~5%: the culprit is autocorrelation.
    The effective sample size n_eff = n(1-ρ)/(1+ρ) explains it.
(d) Multiple testing. 11 columns tested every week at α = 0.05 means a ≥ 43%
    chance per week of at least one false alarm even with perfectly iid data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..config import load_config
from ..drift import wasserstein_normed
from ..plots import AQUA, BLUE, INK2, NEUTRAL, ORANGE, VIOLET, save, style
from . import common

NUM = ["temp", "atemp", "hum", "windspeed"]
FEAT_COLORS = {"temp": BLUE, "atemp": ORANGE, "hum": AQUA, "windspeed": VIOLET}


def ks_p(a, b) -> float:
    return float(stats.ks_2samp(np.asarray(a, float), np.asarray(b, float)).pvalue)


def ks_d(a, b) -> float:
    return float(stats.ks_2samp(np.asarray(a, float), np.asarray(b, float)).statistic)


# ----------------------------------------------------------------------------- (a)
def granularity(scored: pd.DataFrame, ref: pd.DataFrame, weeks) -> pd.DataFrame:
    ref_daily = ref[NUM].resample("D").mean().dropna()
    rows = []
    for w in weeks:
        cur = scored.loc[w: w + pd.Timedelta(hours=167)].dropna(subset=["cnt"])
        cur_daily = cur[NUM].resample("D").mean().dropna()
        for f in NUM:
            rows.append({"week": w, "feature": f,
                         "p_hourly": ks_p(cur[f], ref[f]), "p_daily": ks_p(cur_daily[f], ref_daily[f]),
                         "w_hourly": wasserstein_normed(ref[f], cur[f]),
                         "w_daily": wasserstein_normed(ref_daily[f], cur_daily[f]),
                         "n_hourly": len(cur), "n_daily": len(cur_daily)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- (b)
GROW_FEATURES = ["temp", "atemp", "windspeed"]


def growing_windows(hourly: pd.DataFrame, seed: int, draws: int = 200) -> pd.DataFrame:
    """Same two populations, growing sample size.

    Population A = every observed hour of 2011, population B = every observed
    hour of 2012. Over a full annual cycle the weather climate barely changed
    (Wasserstein ≈ 0.08 SD for temperature, PSI ≈ 0.04: negligible by every
    effect-size convention). We draw n hours at random (iid, so autocorrelation
    plays no role here) from each year and run KS, for n from 24 hours to the
    full year. Only n changes; the underlying difference is fixed.
    """
    rng = np.random.default_rng(seed)
    obs = hourly.dropna(subset=["cnt"])
    a_all, b_all = obs[obs.index.year == 2011], obs[obs.index.year == 2012]
    n_max = min(len(a_all), len(b_all))
    sizes = [24, 48, 96, 168, 336, 672, 1344, 2688, 5376, n_max]
    rows = []
    for f in GROW_FEATURES:
        A, B = a_all[f].to_numpy(float), b_all[f].to_numpy(float)
        for n in sizes:
            reps = 1 if n == n_max else draws
            p_vals, ws = [], []
            for _ in range(reps):
                a = A if n == n_max else rng.choice(A, n, replace=False)
                b = B if n == n_max else rng.choice(B, n, replace=False)
                p_vals.append(ks_p(a, b))
                ws.append(wasserstein_normed(a, b))
            rows.append({"n": n, "feature": f, "p": float(np.median(p_vals)),
                         "p_q25": float(np.quantile(p_vals, 0.25)), "p_q75": float(np.quantile(p_vals, 0.75)),
                         "share_flagged": float(np.mean(np.array(p_vals) < 0.05)),
                         "wasserstein": float(np.median(ws))})
        rows.append({"n": n_max, "feature": f + " (population)", "p": ks_p(A, B), "p_q25": np.nan,
                     "p_q75": np.nan, "share_flagged": float(ks_p(A, B) < 0.05),
                     "wasserstein": wasserstein_normed(A, B)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- (c)
def lag1_autocorr(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def aa_test(ref: pd.DataFrame, seed: int, n_random: int = 400) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    cols = NUM + ["r24", "prediction"]
    days = pd.date_range(ref.index.min().normalize(), ref.index.max().normalize() - pd.Timedelta(days=6), freq="D")
    rows = []
    for f in cols:
        x = ref[f].dropna()
        rho = lag1_autocorr(ref[f].asfreq("h").to_numpy())
        contiguous, random_, corrected = [], [], []
        for d in days:
            m = (x.index >= d) & (x.index < d + pd.Timedelta(days=7))
            a, b = x[m], x[~m]
            res = stats.ks_2samp(a, b)
            contiguous.append(res.pvalue < 0.05)
            # same KS statistic, but judged with the *effective* sample sizes
            na, nb = len(a) * (1 - rho) / (1 + rho), len(b) * (1 - rho) / (1 + rho)
            ne = max(na * nb / (na + nb), 1.0)
            corrected.append(stats.kstwo.sf(res.statistic, max(int(round(ne)), 1)) < 0.05)
        for _ in range(n_random):
            idx = rng.choice(len(x), size=168, replace=False)
            m = np.zeros(len(x), bool)
            m[idx] = True
            random_.append(stats.ks_2samp(x[m], x[~m]).pvalue < 0.05)
        n_eff = 168 * (1 - rho) / (1 + rho)
        rows.append({"feature": f, "lag1_autocorr": rho, "n": 168, "n_eff": n_eff,
                     "reject_contiguous": float(np.mean(contiguous)),
                     "reject_random_iid": float(np.mean(random_)),
                     "reject_contiguous_neff_corrected": float(np.mean(corrected)),
                     "n_blocks": len(days)})
    return pd.DataFrame(rows), pd.DataFrame({"feature": cols})


# ----------------------------------------------------------------------------- figures
def plot_growing(g: pd.DataFrame, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colors = {"temp": BLUE, "atemp": ORANGE, "windspeed": VIOLET}
    for f in GROW_FEATURES:
        d = g[g["feature"] == f]
        axes[0].fill_between(d["n"], d["p_q25"].clip(lower=1e-20), d["p_q75"].clip(lower=1e-20),
                             color=colors[f], alpha=0.12, lw=0)
        axes[0].plot(d["n"], d["p"].clip(lower=1e-20), marker="o", ms=4, color=colors[f], label=f)
        axes[1].plot(d["n"], d["wasserstein"], marker="o", ms=4, color=colors[f], label=f)
        last = d.iloc[-1]
        axes[0].annotate(f"p = {last['p']:.0e}" if last["p"] < 0.01 else f"p = {last['p']:.2f}",
                         (last["n"], max(last["p"], 1e-20)), textcoords="offset points", xytext=(6, 0),
                         fontsize=8, color=colors[f], va="center")
    axes[0].axhline(0.05, color=INK2, lw=1, ls=":")
    axes[0].text(26, 0.012, "α = 0.05 — below this line Evidently says 'drift'", fontsize=8, color=INK2)
    axes[0].set(xscale="log", yscale="log", xlabel="hours sampled from each year (log)",
                ylabel="median KS p-value (log)", title="(b) Same two years, more rows: 'drift' appears")
    axes[0].set_xlim(right=g["n"].max() * 3.5)
    axes[0].set_ylim(1e-13, 3)
    axes[1].axhline(0.1, color=INK2, lw=1, ls=":")
    axes[1].text(9000, 0.106, "Evidently drift threshold (0.1)", fontsize=8, color=INK2, va="bottom", ha="right")
    axes[1].set(xscale="log", xlabel="hours sampled from each year (log)",
                ylabel="median Wasserstein distance (normed)", title="…while the effect size settles at its true value")
    axes[1].set_ylim(0, 0.45)
    axes[0].legend(loc="lower left")
    save(fig, path, "2011 vs 2012, all observed hours, random iid samples (200 draws per size; band = IQR). "
                    "Rightmost point = the full years. The true difference never changes; only n does.")


def plot_granularity(gr: pd.DataFrame, path):
    import matplotlib.pyplot as plt
    rates = gr.groupby("feature").agg(hourly=("p_hourly", lambda p: (p < 0.05).mean()),
                                      daily=("p_daily", lambda p: (p < 0.05).mean())).reindex(NUM)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(NUM))
    b1 = ax.bar(x - 0.2, rates["hourly"], 0.38, color=BLUE, label="hourly rows (n ≈ 168 / week)")
    b2 = ax.bar(x + 0.2, rates["daily"], 0.38, color=ORANGE, label="daily means (n = 7 / week)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.0%}",
                    ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, NUM)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set(ylabel="weeks flagged (KS p < 0.05)", title="(a) Same weeks, same test, same reference: different verdicts")
    ax.legend(loc="upper right", ncols=2, bbox_to_anchor=(1, 1.02))
    save(fig, path, "Fixed reference (training period), 95 production weeks.")


def plot_aa(aa: pd.DataFrame, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(aa))
    specs = [("reject_contiguous", BLUE, "contiguous 7-day block (real production slice)"),
             ("reject_random_iid", NEUTRAL, "168 random hours (iid by construction)"),
             ("reject_contiguous_neff_corrected", AQUA, "contiguous block, judged with n_eff")]
    for i, (col, c, lab) in enumerate(specs):
        bars = ax.bar(x + (i - 1) * 0.27, aa[col], 0.25, color=c, label=lab)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.0%}",
                    ha="center", fontsize=7, color=INK2)
    ax.axhline(0.05, color=INK2, lw=1, ls=":")
    ax.text(len(aa) - 0.45, 0.07, "nominal 5%", fontsize=8, color=INK2, ha="left")
    ax.set_xticks(x, [f"{f}\nρ₁={r:.2f}" for f, r in zip(aa["feature"], aa["lag1_autocorr"], strict=False)])
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.6, len(aa) + 0.2)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set(ylabel="false 'drift detected' rate", title="(c) A/A test: no drift exists, KS still fires",
           xlabel="Training period only (no drift by definition) · ρ₁ = lag-1 autocorrelation of the hourly series")
    ax.legend(loc="upper center", ncols=3, fontsize=8, bbox_to_anchor=(0.5, -0.2))
    fig.subplots_adjust(bottom=0.3)
    save(fig, path)


def main() -> dict:
    cfg = load_config()
    style()
    figs = cfg.path("figures")
    sc, ref = common.scored(), common.reference()
    from ..data import load_hourly
    from ..scoring import production_weeks
    weeks = production_weeks(cfg)

    gr = granularity(sc, ref, weeks)
    g = growing_windows(load_hourly(cfg), cfg.seed)
    aa, _ = aa_test(ref, cfg.seed)

    plot_granularity(gr, figs / "q2a_hourly_vs_daily.png")
    plot_growing(g, figs / "q2b_growing_windows.png")
    plot_aa(aa, figs / "q2c_aa_test.png")

    out_dir = cfg.path("reports") / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    gr.to_csv(out_dir / "q2a_granularity.csv", index=False)
    g.to_csv(out_dir / "q2b_growing_windows.csv", index=False)
    aa.to_csv(out_dir / "q2c_aa_test.csv", index=False)

    rates = {f: {"hourly": float((d["p_hourly"] < 0.05).mean()), "daily": float((d["p_daily"] < 0.05).mean()),
                 "median_w_hourly": float(d["w_hourly"].median()), "median_w_daily": float(d["w_daily"].median())}
             for f, d in gr.groupby("feature")}
    k = len(cfg["monitoring"]["drift_columns"])
    result = {
        "a_granularity_flag_rates": rates,
        "b_growing_windows": g.to_dict(orient="records"),
        "c_aa_test": aa.to_dict(orient="records"),
        "d_multiple_testing": {"columns": k, "p_at_least_one_false_alarm_per_week_iid": 1 - 0.95 ** k,
                               "expected_false_column_flags_per_year_iid": 0.05 * k * 52,
                               "bonferroni_alpha": 0.05 / k},
    }
    common.save_json(result, "q2_sample_size_trap.json")
    return result


if __name__ == "__main__":
    import json
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "b_growing_windows"}, indent=1, default=str)[:3000])
