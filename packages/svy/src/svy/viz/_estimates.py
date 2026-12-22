# svy/viz/_estimates.py
"""The dot-and-interval chart behind ``Estimate.plot()`` and ``viz.estimates()``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from svy.core.enumerations import PopParam
from svy.viz._facet import Layout, assign
from svy.viz._intervals import ValueAxis, draw_intervals, with_level
from svy.viz._normalize import OUTCOME, PROB, PlotData, normalize
from svy.viz._style import load_pyplot


if TYPE_CHECKING:
    import numpy as np

    from matplotlib.axes import Axes


# Parameters every outcome measures on one scale.
_COMMON_SCALE = (PopParam.PROP, PopParam.CORR)


def draw_estimates(
    data: Any,
    *,
    rows: str | None,
    facet: str | None,
    group: str | None,
    ax: Any,
    where: str,
) -> Axes | np.ndarray:
    plt = load_pyplot(where=where)
    d = normalize(data, where=where)
    layout = assign(d, rows=rows, facet=facet, group=group, where=where)
    param = d.only("param")
    axis = ValueAxis(
        title=_value_title(d, layout),
        shared=layout.facet not in (OUTCOME, "param") or param in _COMMON_SCALE,
        percent=param == PopParam.PROP,
    )
    return draw_intervals(plt, d, layout, axis, ax=ax, where=where)


def _value_title(d: PlotData, layout: Layout) -> str:
    param = d.only("param")
    text = "Estimate" if param is None else str(param)
    if param == PopParam.QUANTILE and d.only(PROB) is not None:
        text += f" {d.only(PROB):g}"
    outcome = d.columns.get(OUTCOME)
    unnamed = not d.several_outcomes and d.category in (None, PROB) and OUTCOME not in layout
    if unnamed and outcome and outcome[0]:
        text += f" of {outcome[0].text}"
    return with_level(text, d)
