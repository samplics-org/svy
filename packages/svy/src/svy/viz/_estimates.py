# svy/viz/_estimates.py
"""Estimates with their intervals, as dots in rows or as a line across time."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from svy.core.enumerations import PopParam
from svy.errors import VizError
from svy.viz._across import name_places, places
from svy.viz._facet import Layout, assign
from svy.viz._intervals import ValueAxis, draw_intervals, with_level
from svy.viz._normalize import OUTCOME, PROB, Level, PlotData, normalize
from svy.viz._style import load_pyplot


if TYPE_CHECKING:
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
    return draw_intervals(plt, d, layout, _value_axis(d, layout), ax=ax, where=where)


def draw_trend(
    data: Any,
    *,
    across: str | None,
    facet: str | None,
    group: str | None,
    ax: Any,
    where: str,
) -> Axes | np.ndarray:
    plt = load_pyplot(where=where)
    d = normalize(data, where=where)
    if across is None:
        across = next((v for v in d.domains if v not in (facet, group)), None)
    if across is None:
        raise VizError.invalid_value(
            where=where,
            param="across",
            got=None,
            detail="The estimates are by no variable a line could run across.",
            hint="Estimate by the wave or year, e.g. by='wave'.",
        )
    layout = assign(d, rows=across, facet=facet, group=group, where=where, rows_name="across")
    levels = d.levels(across)
    if any(lev is None for lev in d.columns[across]):
        raise VizError.level_missing(where=where, column=across)
    spots = places([lev.value for lev in levels])
    at = dict(zip(levels, spots))
    d.columns[across] = [Level(at[lev], lev.text) for lev in d.columns[across] if lev]

    drawn = draw_intervals(plt, d, layout, _value_axis(d, layout), ax=ax, where=where, curve=True)
    for a in np.atleast_1d(np.asarray(drawn, dtype=object)):
        name_places(a, spots, [lev.text for lev in levels])
    return drawn


def _value_axis(d: PlotData, layout: Layout) -> ValueAxis:
    param = d.only("param")
    return ValueAxis(
        title=_value_title(d, layout),
        shared=layout.facet not in (OUTCOME, "param") or param in _COMMON_SCALE,
        percent=param == PopParam.PROP,
    )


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
