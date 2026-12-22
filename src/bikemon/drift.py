"""Drift detection: Evidently reports, reference builders and fast statistics.

Three families of drift scores are compared throughout the project:

=================  ===========================  =========================  ==========
family             numerical columns            categorical columns        "drifted"
=================  ===========================  =========================  ==========
``ks``             Kolmogorov–Smirnov p-value   chi-square p-value         p < 0.05
``wasserstein``    normed Wasserstein distance  Jensen–Shannon distance    d >= 0.1
``psi``            Population Stability Index   PSI                        psi >= 0.1
``default``        Evidently picks: KS/chi² if the reference has <= 1000 rows,
                   Wasserstein/JS otherwise (so the test silently changes with
                   the size of the reference!)
=================  ===========================  =========================  ==========

The first family answers "is there *any* difference?" (a hypothesis test, whose
p-value shrinks with sample size). The other two answer "*how big* is the
difference?" (an effect size, which does not).
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=SyntaxWarning)
from evidently import DataDefinition, Dataset, Report  # noqa: E402
from evidently.presets import DataDriftPreset  # noqa: E402

METHODS: dict[str, dict] = {
    "default": {},
    "ks": {"num_method": "ks", "cat_method": "chisquare"},
    "wasserstein": {"num_method": "wasserstein", "cat_method": "jensenshannon"},
    "psi": {"method": "psi"},
}
PVALUE_METHODS = {"ks", "chisquare", "z", "fisher_exact", "t_test", "mannw", "anderson",
                  "cramer_von_mises", "g_test", "epps_singleton"}
REFERENCE_TYPES = ("fixed", "rolling", "previous_year")


@dataclass
class DriftResult:
    reference_type: str
    method: str
    n_current: int
    n_reference: int
    drift_share: float
    n_drifted: int
    dataset_drift: bool
    columns: dict[str, dict]
    snapshot: object | None = None

    def flat(self) -> dict:
        row = {"reference": self.reference_type, "method": self.method,
               "n_current": self.n_current, "n_reference": self.n_reference,
               "drift_share": self.drift_share, "n_drifted": self.n_drifted,
               "dataset_drift": self.dataset_drift}
        for col, r in self.columns.items():
            row[f"score__{col}"] = r["score"]
            row[f"drifted__{col}"] = r["drifted"]
            row[f"test__{col}"] = r["method"]
        return row


def _short_method(name: str) -> str:
    n = name.lower()
    for key, short in [("wasserstein", "wasserstein"), ("jensen", "jensenshannon"),
                       ("chi", "chisquare"), ("psi", "psi"), ("k-s", "ks"), ("ks", "ks"),
                       ("z-test", "z"), ("proportion", "z")]:
        if key in n:
            return short
    return n


def evidently_drift(current: pd.DataFrame, reference: pd.DataFrame, numerical: list[str],
                    categorical: list[str], method: str = "default", drift_share: float = 0.5,
                    reference_type: str = "fixed", keep_snapshot: bool = False) -> DriftResult:
    """Run an Evidently DataDriftPreset and return a parsed, typed result."""
    cols = numerical + categorical
    dd = DataDefinition(numerical_columns=numerical, categorical_columns=categorical)
    cur = Dataset.from_pandas(current[cols].reset_index(drop=True), data_definition=dd)
    ref = Dataset.from_pandas(reference[cols].reset_index(drop=True), data_definition=dd)
    snap = Report([DataDriftPreset(drift_share=drift_share, **METHODS[method])]).run(
        current_data=cur, reference_data=ref)
    columns: dict[str, dict] = {}
    for m in snap.dict()["metrics"]:
        conf = m.get("config", {})
        if "ValueDrift" not in conf.get("type", ""):
            continue
        test = _short_method(conf["method"])
        score, thr = float(m["value"]), float(conf["threshold"])
        drifted = score < thr if test in PVALUE_METHODS else score >= thr
        columns[conf["column"]] = {"method": test, "score": score, "threshold": thr, "drifted": bool(drifted)}
    n_drifted = sum(c["drifted"] for c in columns.values())
    share = n_drifted / max(len(columns), 1)
    return DriftResult(reference_type, method, len(current), len(reference), share, n_drifted,
                       share >= drift_share, columns, snap if keep_snapshot else None)


# --------------------------------------------------------------------------- references
def build_reference(kind: str, week: pd.Timestamp, fixed_reference: pd.DataFrame,
                    scored: pd.DataFrame, rolling_weeks: int = 4) -> pd.DataFrame | None:
    """Return the reference frame for a given week, or None when undefined.

    fixed         : the training period, saved with the model version.
    rolling       : the `rolling_weeks` weeks immediately before `week`.
    previous_year : the same 7 days one year earlier (week - 364 days keeps the
                    weekdays aligned). Only defined for 2012.
    """
    if kind == "fixed":
        return fixed_reference
    if kind == "rolling":
        start = week - pd.Timedelta(weeks=rolling_weeks)
        ref = scored.loc[(scored.index >= start) & (scored.index < week)]
        return ref if len(ref) >= 24 * 7 * rolling_weeks * 0.9 else None
    if kind == "previous_year":
        start = week - pd.Timedelta(days=364)
        ref = scored.loc[(scored.index >= start) & (scored.index < start + pd.Timedelta(days=7))]
        ref = ref.dropna(subset=["prediction"])
        return ref if len(ref) >= 24 * 7 * 0.9 else None
    raise ValueError(kind)


# --------------------------------------------------------------------------- HTML helper
_SCRIPT_RE = re.compile(r"<script>(.*?)</script>", re.S)


def _find_bundle(html: str):
    """The renderer bundle is the one script block larger than 1 MB."""
    for m in _SCRIPT_RE.finditer(html):
        head = m.group(1)[:300]
        if len(m.group(1)) > 1_000_000 and "var metric_" not in head and "drawDashboard" not in head:
            return m
    return None


def save_html_shared_bundle(snapshot, path: Path, assets_dir: Path) -> None:
    """Save an Evidently HTML report, moving the 3.5 MB JS bundle to a shared file.

    Every Evidently HTML embeds the same JavaScript renderer. Writing it once in
    `assets_dir/evidently-bundle.js` and referencing it divides the size of each
    weekly report by ~6 while keeping it a normal, self-opening HTML file.
    """
    html = snapshot.get_html_str(as_iframe=False)
    m = _find_bundle(html)
    path.parent.mkdir(parents=True, exist_ok=True)
    if m is None:  # unknown layout: fall back to the self-contained file
        path.write_text(html, encoding="utf-8")
        return
    assets_dir.mkdir(parents=True, exist_ok=True)
    bundle = assets_dir / "evidently-bundle.js"
    if not bundle.exists():
        bundle.write_text(m.group(1), encoding="utf-8")
    rel = Path(*[".."] * (len(path.parent.relative_to(assets_dir.parent).parts))) / assets_dir.name / bundle.name
    path.write_text(html[:m.start()] + f'<script src="{rel.as_posix()}"></script>' + html[m.end():],
                    encoding="utf-8")


# --------------------------------------------------------------------------- fast stats
def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index with reference-quantile bins."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def wasserstein_normed(ref: np.ndarray, cur: np.ndarray) -> float:
    """Wasserstein-1 distance divided by the reference std (Evidently's 'normed')."""
    from scipy.stats import wasserstein_distance
    sd = np.std(ref)
    return float(wasserstein_distance(ref, cur) / sd) if sd > 0 else float("nan")
