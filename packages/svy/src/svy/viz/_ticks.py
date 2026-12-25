# svy/viz/_ticks.py
"""Tick marks for a horizontal axis of any width; imported only once a chart is drawn."""

from __future__ import annotations

from typing import Any

import numpy as np

from matplotlib.ticker import MaxNLocator

from svy.viz._across import CHARACTER


TICK_STEPS = [1, 2, 2.5, 5, 10]


class FittingLocator(MaxNLocator):
    """At most ``n`` steps between round values, fewer where their labels would run together."""

    def __init__(self, n: int) -> None:
        super().__init__(n, steps=TICK_STEPS)
        self._most = n

    def tick_values(self, vmin: float, vmax: float) -> Any:
        axis: Any = self.axis
        inches = axis.axes.get_window_extent().width / axis.figure.dpi
        text = axis.get_major_formatter()
        for n in range(self._most, 0, -1):
            self.set_params(nbins=n)
            ticks = np.asarray(super().tick_values(vmin, vmax))
            shown = ticks[(ticks >= vmin) & (ticks <= vmax)]
            if len(shown) < 2:
                return ticks
            gap = (shown[1] - shown[0]) / (vmax - vmin) * inches
            needed = CHARACTER * (1 + max(len(text(v)) for v in shown))
            if gap >= needed:
                return ticks
        return shown[:: min(int(np.ceil(needed / gap)), len(shown) - 1)]
