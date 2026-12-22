# svy/viz/_across.py
"""Waves, years or dates along the horizontal axis."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from numbers import Real
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np


if TYPE_CHECKING:
    from matplotlib.axes import Axes


_CHARACTER = 0.09  # inches, for a tick label


def places(values: Sequence[Any]) -> list[float]:
    """Numbers and dates keep their distances; other levels are evenly spaced, in order."""
    if all(isinstance(v, Real) and np.isfinite(v) for v in values):
        return [float(v) for v in values]
    if all(isinstance(v, date) for v in values):
        return [_days(v) for v in values]
    return [float(i) for i in range(len(values))]


def _days(value: date) -> float:
    if not isinstance(value, datetime):
        value = datetime(value.year, value.month, value.day)
    return (value.replace(tzinfo=None) - datetime(1970, 1, 1)) / timedelta(days=1)


def name_places(ax: Axes, spots: Sequence[float], texts: Sequence[str]) -> None:
    """A tick at each place, leaving out those whose names would run into the last one."""
    low, high = ax.get_xlim()
    inches = ax.get_window_extent().width / ax.figure.dpi
    kept: list[tuple[float, str]] = []
    for x, text in sorted(zip(spots, texts)):
        if kept:
            gap = (x - kept[-1][0]) / (high - low) * inches
            if gap < _CHARACTER * ((len(text) + len(kept[-1][1])) / 2 + 1):
                continue
        kept.append((x, text))
    ax.set_xticks([x for x, _ in kept], [text for _, text in kept])
