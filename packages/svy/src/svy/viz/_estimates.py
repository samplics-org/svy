# svy/viz/_estimates.py
"""Estimates with their intervals, as dots in rows or as a line across time."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from svy.core.enumerations import PopParam
from svy.errors import VizError
from svy.viz._across import name_places, places
from svy.viz._facet import Layout, assign, check_labels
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
    level: Any = None,
    rows: str | None,
    facet: str | None,
    group: str | None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> Axes | np.ndarray:
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    d = normalize(data, where=where, allow_mapping=True)
    chosen: Level | None = None
    if level is not None:
        d, chosen = _pick_level(
            d, level, placed={"rows": rows, "facet": facet, "group": group}, where=where
        )
    layout = assign(
        d,
        rows=rows,
        facet=facet,
        group=group,
        where=where,
        mapping_hint=not isinstance(data, pl.DataFrame),
    )
    return draw_intervals(
        plt, d, layout, _value_axis(d, layout, chosen), ax=ax, where=where, labels=labels
    )


def draw_trend(
    data: Any,
    *,
    across: str | None,
    level: Any = None,
    facet: str | None,
    group: str | None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> Axes | np.ndarray:
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    d = normalize(data, where=where)
    chosen: Level | None = None
    if level is not None:
        d, chosen = _pick_level(
            d, level, placed={"across": across, "facet": facet, "group": group}, where=where
        )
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

    drawn = draw_intervals(
        plt,
        d,
        layout,
        _value_axis(d, layout, chosen),
        ax=ax,
        where=where,
        curve=True,
        labels=labels,
    )
    for a in np.atleast_1d(np.asarray(drawn, dtype=object)):
        name_places(a, spots, [lev.text for lev in levels])
    return drawn


def _pick_level(
    d: PlotData,
    level: Any,
    *,
    placed: dict[str, str | None],
    where: str,
) -> tuple[PlotData, Level]:
    params = {lev.value if lev else None for lev in d.columns.get("param", ())}
    if d.category is None or d.category == PROB or params - {PopParam.PROP}:
        raise VizError.invalid_value(
            where=where,
            param="level",
            got=level,
            detail="level= picks one category of a proportion.",
            hint="Leave level= out for estimates without categories.",
        )
    cat = d.category
    for param, name in placed.items():
        if name == cat:
            raise VizError.invalid_value(
                where=where,
                param=param,
                got=name,
                detail=f"Cannot place '{cat}' in {param}= when level= filters it to one category.",
            )
    levels = d.levels(cat)
    found = _match_level(levels, level)
    if found is None:
        hint = None
        if any(lev.text != str(lev.value) for lev in levels):
            hint = "Labels: " + ", ".join(repr(lev.text) for lev in levels) + "."
        raise VizError.invalid_choice(
            where=where,
            param="level",
            got=level,
            allowed=[lev.value for lev in levels],
            hint=hint,
        )
    chosen, by_value = found
    if d.nested:
        by_outcome: dict[Level, list[Level]] = {}
        for y, lev in zip(d.columns[OUTCOME], d.columns[cat]):
            if y is not None and lev is not None:
                by_outcome.setdefault(y, []).append(lev)
        for y, own in by_outcome.items():
            if _match_level(own, level) is None:
                raise VizError.invalid_choice(
                    where=where,
                    param="level",
                    got=level,
                    allowed=[lev.value for lev in list(dict.fromkeys(own))],
                    hint=f"Outcome {y.text!r} has no category matching {level!r}.",
                )
    keep = [
        i
        for i, lev in enumerate(d.columns[cat])
        if lev is not None
        and (_value_matches(lev, level) if by_value else lev.text == chosen.text)
    ]
    filtered = PlotData(
        numbers={k: arr[keep] for k, arr in d.numbers.items()},
        columns={k: [col[i] for i in keep] for k, col in d.columns.items() if k != cat},
        domains=list(d.domains),
        category=None,
        several_outcomes=d.several_outcomes,
        nested=False,
        named=d.named,
        titles=dict(d.titles),
        notes={new_i: d.notes[old_i] for new_i, old_i in enumerate(keep) if old_i in d.notes},
    )
    return filtered, chosen


def _value_matches(lev: Level, target: Any) -> bool:
    # Avoid Python's bool/int equality (True == 1, False == 0) matching the wrong category.
    return isinstance(lev.value, bool) == isinstance(target, bool) and lev.value == target


def _match_level(levels: list[Level], target: Any) -> tuple[Level, bool] | None:
    for lev in levels:
        if _value_matches(lev, target):
            return lev, True
    if isinstance(target, str):
        for lev in levels:
            if lev.text == target:
                return lev, False
    return None


def _value_axis(d: PlotData, layout: Layout, level: Level | None = None) -> ValueAxis:
    param = d.only("param")
    return ValueAxis(
        title=_value_title(d, layout, level),
        shared=layout.facet not in (OUTCOME, "param") or param in _COMMON_SCALE,
        percent=param == PopParam.PROP,
    )


def _value_title(d: PlotData, layout: Layout, level: Level | None = None) -> str:
    param = d.only("param")
    text = "Estimate" if param is None else str(param)
    if param == PopParam.QUANTILE and d.only(PROB) is not None:
        text += f" {d.only(PROB):g}"
    outcome = d.columns.get(OUTCOME)
    unnamed = not d.several_outcomes and d.category in (None, PROB) and OUTCOME not in layout
    if unnamed and outcome and outcome[0]:
        text += f" of {outcome[0].text}"
    if level is not None:
        text += f": {level.text}"
    return with_level(text, d)
