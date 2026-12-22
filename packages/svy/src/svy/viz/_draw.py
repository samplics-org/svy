# svy/viz/_draw.py
"""Drawing primitives shared by the charts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from svy.viz._style import SURFACE


if TYPE_CHECKING:
    from matplotlib.axes import Axes


def curve_band(
    ax: Axes,
    x: np.ndarray,
    est: np.ndarray,
    lci: np.ndarray,
    uci: np.ndarray,
    *,
    color: str,
    marker: str,
    label: str | None,
) -> None:
    """A line through the estimates over a band from ``lci`` to ``uci``; markers show where ``x`` was set."""
    ax.fill_between(x, lci, uci, color=color, alpha=0.13, linewidth=0, zorder=2)
    ax.plot(
        x,
        est,
        color=color,
        linewidth=1.5,
        marker=marker,
        markersize=5,
        markeredgecolor=SURFACE,
        markeredgewidth=0.8,
        label=label,
        zorder=3,
    )


def dot_whisker(
    ax: Axes,
    y: np.ndarray,
    est: np.ndarray,
    lci: np.ndarray,
    uci: np.ndarray,
    *,
    color: str,
    marker: str,
    label: str | None,
) -> None:
    """A dot per estimate at height ``y``, over a line from ``lci`` to ``uci``."""
    # NaN bounds are left out: they would make the axis limits NaN.
    drawn = np.isfinite(lci) & np.isfinite(uci)
    if drawn.any():
        ax.hlines(y[drawn], lci[drawn], uci[drawn], color=color, linewidth=1.5, zorder=2)
    ax.plot(
        est,
        y,
        linestyle="none",
        marker=marker,
        markersize=7,
        markerfacecolor=color,
        markeredgecolor=SURFACE,
        markeredgewidth=1.0,
        label=label,
        zorder=3,
    )
