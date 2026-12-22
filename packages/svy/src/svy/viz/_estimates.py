# svy/viz/_estimates.py
"""The dot-and-interval chart behind ``Estimate.plot()`` and ``viz.estimates()``."""

from __future__ import annotations

import textwrap

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import numpy as np

from svy.core.enumerations import PopParam
from svy.errors import VizError
from svy.viz._draw import dot_whisker
from svy.viz._facet import MAX_COLUMNS, Layout, assign, given_panels, make_panels
from svy.viz._normalize import OUTCOME, PROB, Level, PlotData, normalize
from svy.viz._style import COLORS, MARKERS, load_pyplot, rc_params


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

    everything = list(range(len(d.numbers["est"])))
    panels: list[tuple[Level | None, list[int]]] = [(None, everything)]
    if layout.facet is not None:
        column = d.columns[layout.facet]
        panels = [
            (lev, [i for i in everything if column[i] == lev]) for lev in d.levels(layout.facet)
        ]

    # Each outcome has its own categories, so its panel lists only those.
    def own_levels(name: str | None) -> bool:
        return d.nested and layout.facet == OUTCOME and name == d.category

    def levels_of(name: str | None, at: list[int]) -> list[Level | None]:
        if name is None:
            return [None]
        return list(d.levels(name, at if own_levels(name) else None))

    row_levels = [levels_of(layout.rows, at) for _, at in panels]
    group_levels = [levels_of(layout.group, at) for _, at in panels]
    n_groups = max(map(len, group_levels))
    if n_groups > len(COLORS):
        raise VizError.too_many_groups(
            where=where, column=str(layout.group), n=n_groups, limit=len(COLORS)
        )

    shared_rows = not own_levels(layout.rows)
    shared_scale = layout.facet not in (OUTCOME, "param") or d.only("param") in _COMMON_SCALE
    created = ax is None
    with plt.rc_context(rc_params()) if created else nullcontext():
        if created:
            n_cols = min(len(panels), MAX_COLUMNS)
            n_legends = 0 if layout.group is None else n_cols if own_levels(layout.group) else 1
            axes = make_panels(
                plt,
                len(panels),
                width=(6.4 if n_cols == 1 else 1.4 + 2.8 * n_cols) + 1.2 * n_legends,
                height=0.9 + max(map(len, row_levels)) * max(0.36, 0.2 * n_groups),
                sharex=shared_scale,
                sharey=shared_rows,
            )
        else:
            axes = given_panels(ax, len(panels), where=where)

        for a, (level, at), rs, gs in zip(axes, panels, row_levels, group_levels):
            _draw_panel(a, d, layout, at, rs, gs)
            if level is not None:
                named = layout.facet == OUTCOME
                text = level.text if named else f"{d.title(str(layout.facet))}: {level.text}"
                a.set_title(_wrapped(text))
        _finish_axes(axes, d, layout, created=created)
        _add_legend(axes, d, layout, created=created, own=own_levels(layout.group))
    return axes[0] if layout.facet is None else axes


def _draw_panel(
    ax: Axes,
    d: PlotData,
    layout: Layout,
    at: list[int],
    rows: list[Level | None],
    groups: list[Level | None],
) -> None:
    step = min(0.22, 0.75 / len(groups))
    for k, level in enumerate(groups):
        mine = [i for i in at if layout.group is None or d.columns[layout.group][i] == level]
        place = [0 if layout.rows is None else rows.index(d.columns[layout.rows][i]) for i in mine]
        dot_whisker(
            ax,
            np.array(place, dtype=float) + (k - (len(groups) - 1) / 2) * step,
            *(d.numbers[c][mine] for c in ("est", "lci", "uci")),
            color=COLORS[k],
            marker=MARKERS[k],
            label=None if level is None else level.text,
        )
    ax.set_yticks(range(len(rows)), [_wrapped(r.text) if r else "" for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)


def _finish_axes(axes: np.ndarray, d: PlotData, layout: Layout, *, created: bool) -> None:
    from matplotlib.ticker import MaxNLocator

    value, row = _value_title(d, layout), "" if layout.rows is None else d.title(layout.rows)
    if created and len(axes) > 1:
        axes[0].figure.supxlabel(value, color=axes[0].xaxis.label.get_color(), size="medium")
        axes[0].figure.supylabel(row, color=axes[0].yaxis.label.get_color(), size="medium")
    else:
        for a in axes:
            a.set_xlabel(value)
            a.set_ylabel(row)

    share = d.only("param") == PopParam.PROP
    for a in axes:
        a.xaxis.set_major_formatter(_percent if share else _number)
        if created:
            a.xaxis.set_major_locator(MaxNLocator(3 if len(axes) > 1 else 6))
    if share and created:
        # Padding would otherwise run a proportion's axis past 0% or 100%.
        lowest = min(0, *np.nan_to_num(d.numbers["lci"], nan=0))
        highest = max(1, *np.nan_to_num(d.numbers["uci"], nan=1))
        for a in axes:
            low, high = a.get_xlim()
            a.set_xlim(max(low, lowest), min(high, highest))


def _percent(value: float, _pos: int | None = None) -> str:
    return f"{100 * value:.10g}%"


def _number(value: float, _pos: int | None = None) -> str:
    return f"{value:,.10g}"


def _add_legend(
    axes: np.ndarray, d: PlotData, layout: Layout, *, created: bool, own: bool
) -> None:
    if layout.group is None:
        return
    title = d.title(layout.group)
    if created and len(axes) > 1 and not own:
        axes[0].figure.legend(
            *axes[0].get_legend_handles_labels(),
            title=title or None,
            loc="outside right upper",
            alignment="left",
        )
        return
    spot = {"loc": "upper left", "bbox_to_anchor": (1.0, 1.0)} if created else {}
    for a in axes if own else axes[:1]:
        a.legend(title=title or None, alignment="left", **spot)


def _value_title(d: PlotData, layout: Layout) -> str:
    param = d.only("param")
    text = "Estimate" if param is None else str(param)
    if param == PopParam.QUANTILE and d.only(PROB) is not None:
        text += f" {d.only(PROB):g}"
    outcome = d.columns.get(OUTCOME)
    unnamed = not d.several_outcomes and d.category in (None, PROB) and OUTCOME not in layout
    if unnamed and outcome and outcome[0]:
        text += f" of {outcome[0].text}"
    alpha = d.only("alpha")
    return text if alpha is None else f"{text} ({100 * (1 - alpha):g}% CI)"


def _wrapped(text: str) -> str:
    return textwrap.fill(text, 32, break_long_words=False)
