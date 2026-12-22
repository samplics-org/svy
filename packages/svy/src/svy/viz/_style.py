# svy/viz/_style.py
"""matplotlib, loaded on first use, and svy's chart style."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from svy.errors import VizError
from svy.ui.theme import PALETTE


COLORS = tuple(PALETTE["categorical"].values())
# A shape per color, so groups stay apart in grayscale.
MARKERS = ("o", "s", "D", "^", "v", "P", "X", "p")
SURFACE = "#FFFFFF"
REFERENCE = PALETTE["neutral"]["600"]


def load_pyplot(*, where: str) -> ModuleType:
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise VizError.unavailable(where=where) from e
    return plt


def rc_params() -> dict[str, Any]:
    """svy's theme as matplotlib settings, for figures svy creates."""
    neutral = PALETTE["neutral"]
    return {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": neutral["300"],
        "axes.labelcolor": neutral["600"],
        "axes.titlecolor": neutral["900"],
        "axes.titlesize": "medium",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "x",
        "grid.color": neutral["200"],
        "grid.linewidth": 0.8,
        "text.color": neutral["900"],
        "xtick.color": neutral["300"],
        "xtick.labelcolor": neutral["600"],
        "ytick.left": False,
        "ytick.labelcolor": neutral["900"],
        "legend.frameon": False,
        "legend.title_fontsize": "medium",
    }
