"""One visual system for every figure (validated colour-blind-safe palette).

Series colours are assigned in a fixed order and follow the *entity* (e.g. the
fixed reference is always blue, rolling always orange, previous-year always aqua)
across all figures. Red is reserved for the status "degraded week".
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
CRITICAL = "#dc3c3d"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
NEUTRAL = "#b8b8b8"

REF_COLORS = {"fixed": BLUE, "rolling": ORANGE, "previous_year": AQUA}
REF_LABELS = {"fixed": "Fixed (training period)", "rolling": "Rolling (previous 4 weeks)",
              "previous_year": "Same week, previous year"}
METHOD_COLORS = {"ks": BLUE, "wasserstein": ORANGE, "psi": AQUA, "default": VIOLET}
METHOD_LABELS = {"ks": "KS / chi² (p < 0.05)", "wasserstein": "Wasserstein / JS (d ≥ 0.1)",
                 "psi": "PSI (≥ 0.1)", "default": "Evidently default"}


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 10, "axes.grid": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False,
        "legend.fontsize": 9, "lines.linewidth": 2, "font.family": "DejaVu Sans",
        "text.color": INK,
    })


def save(fig, path: Path, note: str | None = None) -> Path:
    if note:
        fig.text(0.01, -0.01, note, fontsize=7.5, color=INK2, ha="left", va="top")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path
