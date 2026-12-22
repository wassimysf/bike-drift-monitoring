"""M3 monitoring dashboard: weekly drift vs real degradation.

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bikemon.config import load_config  # noqa: E402

CFG = load_config()
REPORTS = CFG.path("reports")
FIGS = CFG.path("figures")
ART = CFG.path("artifacts")
BLUE, ORANGE, AQUA, CRITICAL, INK2, GRID = "#257de0", "#f47230", "#00b894", "#dc3c3d", "#666666", "#e7e7e7"
REF_COLORS = {"fixed": BLUE, "rolling": ORANGE, "previous_year": AQUA}
REF_LABELS = {"fixed": "Fixed (training period)", "rolling": "Rolling (previous 4 weeks)",
              "previous_year": "Same week, previous year"}
METHOD_LABELS = {"default": "Evidently default", "ks": "KS / chi² (p < 0.05)",
                 "wasserstein": "Wasserstein / JS (≥ 0.1)", "psi": "PSI (≥ 0.1)"}

st.set_page_config(page_title="M3 · Bike demand drift monitoring", page_icon="🚲", layout="wide")


@st.cache_data(ttl=15)
def load_summary() -> pd.DataFrame:
    p = REPORTS / "weekly_summary.parquet"
    if not p.exists():
        return pd.DataFrame()
    s = pd.read_parquet(p)
    s["week"] = pd.to_datetime(s["week"])
    return s


def load_json(name: str) -> dict:
    p = REPORTS / "experiments" / name
    return json.loads(p.read_text()) if p.exists() else {}


def card() -> dict:
    p = ART / "model_card.json"
    return json.loads(p.read_text()) if p.exists() else {}


def layout(fig, height=360, title=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10), title=title,
                      plot_bgcolor="white", paper_bgcolor="white", hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0), font=dict(size=12))
    fig.update_xaxes(gridcolor=GRID, showline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


s = load_summary()
mc = card()
st.title("🚲 Batch drift reports and the statistics trap")
st.caption("M3 · UCI Bike Sharing (hourly) · model trained on Jan–Feb 2011 · weekly Evidently batch job, "
           "Mar 2011 → Dec 2012")

if s.empty:
    st.warning("No weekly summary yet. Run `make batch` (or wait for the monitor service during the replay).")
    st.stop()

perf = s.drop_duplicates("week").set_index("week").sort_index()
tabs = st.tabs(["Overview", "Week by week", "Week drill-down", "Q2 · Statistics trap", "Q3 · Alert calibration",
                "Model card"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    oob = s[(s.reference == "fixed") & (s.method == "default")]
    q3 = load_json("q3_alert_calibration.json")
    rule = q3.get("recommended_drift_rule", {})
    c = st.columns(5)
    c[0].metric("Weeks monitored", f"{perf.shape[0]}")
    c[1].metric("Flagged as drifted (out of the box)", f"{int(oob.dataset_drift.sum())}")
    c[2].metric("Really degraded (WAPE SLO)", f"{int(perf.degraded.sum())}")
    c[3].metric("Precision of out-of-the-box alerts",
                f"{(oob.dataset_drift & oob.degraded).sum() / max(oob.dataset_drift.sum(), 1):.0%}")
    if rule:
        c[4].metric("Recommended rule, 2012 (unseen)", f"{rule['caught']}/{rule['alerts']} alerts true")
    st.markdown(
        f"""
**The story in one paragraph.** A weekly Evidently job compares production data with the training period.
Out of the box it flags **every** week as drifted, but the model only breaches its error SLO
(WAPE > {mc.get('slo_wape_threshold', 0):.3f}) in **{int(perf.degraded.sum())}** weeks. Three traps explain
the flood: the fixed winter reference makes seasons look like drift, p-values shrink with sample size and
autocorrelation, and the dataset-level drift share ignores *which* columns the model relies on (its AUC
against degradation is ≈ 0.5). The fix: effect sizes on model-relevant columns, thresholds calibrated
against real degradation, and the error SLO itself as the primary alert, since labels arrive hourly.
""")
    if (FIGS / "q1_timeline.png").exists():
        st.image(str(FIGS / "q1_timeline.png"), use_container_width=True)

# ------------------------------------------------------------------ week by week
with tabs[1]:
    method = st.radio("Test family", list(METHOD_LABELS), format_func=METHOD_LABELS.get, horizontal=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=perf.index, y=perf.wape, name="weekly WAPE", line=dict(color=BLUE, width=2)))
    deg = perf[perf.degraded]
    fig.add_trace(go.Scatter(x=deg.index, y=deg.wape, mode="markers", name="degraded week",
                             marker=dict(color=CRITICAL, size=10, line=dict(color="white", width=2))))
    if mc:
        fig.add_hline(y=mc["slo_wape_threshold"], line=dict(color=CRITICAL, dash="dash", width=1),
                      annotation_text="SLO", annotation_position="top left")
    st.plotly_chart(layout(fig, 300, "Performance: WAPE (MAE / mean demand)"), use_container_width=True)

    fig2 = go.Figure()
    for ref in ["fixed", "rolling", "previous_year"]:
        d = s[(s.reference == ref) & (s.method == method)].sort_values("week")
        fig2.add_trace(go.Scatter(x=d.week, y=d.drift_share, name=REF_LABELS[ref], mode="lines",
                                  line=dict(color=REF_COLORS[ref], width=2)))
    fig2.add_hline(y=0.5, line=dict(color=INK2, dash="dash", width=1), annotation_text="dataset drift ≥ 50%")
    for w in deg.index:
        fig2.add_vline(x=w, line=dict(color=CRITICAL, width=1), opacity=0.35)
    fig2.update_yaxes(tickformat=".0%", range=[0, 1.05])
    st.plotly_chart(layout(fig2, 320, f"Share of drifted columns · {METHOD_LABELS[method]}"),
                    use_container_width=True)
    tbl = s[s.method == method].pivot_table(index="week", columns="reference", values="drift_share")
    tbl = perf[["mae", "wape", "skill", "degraded"]].join(tbl)
    st.dataframe(tbl.style.format({"mae": "{:.1f}", "wape": "{:.3f}", "skill": "{:+.2f}", "fixed": "{:.0%}",
                                   "rolling": "{:.0%}", "previous_year": "{:.0%}"}, na_rep="–"),
                 use_container_width=True, height=320)

# ------------------------------------------------------------------ drill-down
with tabs[2]:
    weeks = list(perf.index)
    default_week = deg.index[0] if len(deg) else weeks[0]
    week = st.select_slider("Week", options=weeks, value=default_week,
                            format_func=lambda w: f"{w:%Y-%m-%d}" + ("  ⚠ degraded" if perf.loc[w, 'degraded'] else ""))
    r = perf.loc[week]
    c = st.columns(4)
    c[0].metric("MAE", f"{r.mae:.1f}")
    c[1].metric("WAPE", f"{r.wape:.3f}", delta=f"{r.wape - mc.get('val_wape', r.wape):+.3f} vs validation",
                delta_color="inverse")
    c[2].metric("Skill vs naive", f"{r.skill:+.2f}")
    c[3].metric("Degraded", "yes" if r.degraded else "no")
    ref = st.radio("Reference", list(REF_LABELS), format_func=REF_LABELS.get, horizontal=True, key="drill_ref")
    w = s[(s.week == week) & (s.reference == ref)]
    if w.empty:
        st.info("This reference is not defined for this week (previous-year needs 2012).")
    else:
        cols = [c[len("score__"):] for c in s.columns if c.startswith("score__")]
        rows = []
        for _, row in w.iterrows():
            for col in cols:
                rows.append({"column": col, "method": row["method"], "test": row[f"test__{col}"],
                             "score": row[f"score__{col}"], "drifted": bool(row[f"drifted__{col}"])})
        t = pd.DataFrame(rows).pivot_table(index="column", columns="method", values=["score", "drifted"],
                                           aggfunc="first")
        st.dataframe(t, use_container_width=True)
        html_path = REPORTS / "evidently" / ref / f"{week:%Y-%m-%d}.html"
        bundle = REPORTS / "evidently" / "_assets" / "evidently-bundle.js"
        if html_path.exists() and st.toggle("Show the Evidently report for this week", value=False):
            html = html_path.read_text(encoding="utf-8")
            if bundle.exists():
                html = html.replace('<script src="../_assets/evidently-bundle.js"></script>',
                                    f"<script>{bundle.read_text(encoding='utf-8')}</script>")
            components.html(html, height=900, scrolling=True)

# ------------------------------------------------------------------ Q2
with tabs[3]:
    q2 = load_json("q2_sample_size_trap.json")
    st.subheader("Why p-values become useless as drift alarms")
    if q2:
        aa = {r["feature"]: r for r in q2["c_aa_test"]}
        c = st.columns(3)
        c[0].metric("A/A false alarms · temp (7-day blocks)", f"{aa['temp']['reject_contiguous']:.0%}",
                    help="Inside the training period: there is no drift by definition")
        c[1].metric("…same data, iid hours", f"{aa['temp']['reject_random_iid']:.1%}")
        c[2].metric("Effective sample size of a week of temp", f"{aa['temp']['n_eff']:.1f} of 168")
    for f in ["q2a_hourly_vs_daily.png", "q2b_growing_windows.png", "q2c_aa_test.png"]:
        if (FIGS / f).exists():
            st.image(str(FIGS / f), use_container_width=True)

# ------------------------------------------------------------------ Q3
with tabs[4]:
    q3 = load_json("q3_alert_calibration.json")
    st.subheader("Which reference and threshold match real degradation?")
    for f in ["q3_auc_heatmap.png", "q3_alert_frontier.png", "q3_threshold_sweep.png", "q3_feature_importance.png"]:
        if (FIGS / f).exists():
            st.image(str(FIGS / f), use_container_width=True)
    if q3:
        st.dataframe(pd.DataFrame(q3["policies_2012"]), use_container_width=True)

# ------------------------------------------------------------------ model card
with tabs[5]:
    st.json(mc)
