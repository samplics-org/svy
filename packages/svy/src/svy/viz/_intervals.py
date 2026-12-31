# svy/viz/_intervals.py
"""Estimates with their intervals, in rows or along a curve: the chart several results share."""

from __future__ import annotations

import textwrap

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from svy.errors import VizError
from svy.viz._draw import curve_band, dot_whisker
from svy.viz._facet import TITLE_LENGTH, Layout, given_panels, make_panels, panel_grid
from svy.viz._normalize import OUTCOME, Level, PlotData
from svy.viz._options import palette
from svy.viz._style import COLORS, MARKERS, REFERENCE, rc_params


if TYPE_CHECKING:
    from matplotlib.axes import Axes


class ValueAxis(NamedTuple):
    """The axis the estimates are read on."""

    title: str
    shared: bool = True  # by every panel
    percent: bool = False
    log: bool = False
    reference: float | None = None  # where "no effect" lies


def draw_intervals(
    plt: Any,
    d: PlotData,
    layout: Layout,
    axis: ValueAxis,
    *,
    ax: Any,
    where: str,
    curve: bool = False,
) -> Axes | np.ndarray:
    """A panel per ``layout.facet``; with ``curve``, ``layout.rows`` is numeric and goes across."""
    panels = split_panels(d, layout.facet)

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
    created = ax is None
    own_legends = own_levels(layout.group)
    legend = 0 if layout.group is None else 1.2
    grid = panel_grid(
        len(panels),
        created=created,
        beside=1.4 + (0 if own_legends else legend),
        each=legend if own_legends else 0,
    )
    with plt.rc_context(rc_params()) if created else nullcontext():
        if created:
            n_cols = grid.columns
            axes = make_panels(
                plt,
                len(panels),
                n_cols,
                width=(6.4 if n_cols == 1 else 1.4 + 2.8 * n_cols)
                + legend * (n_cols if own_legends else 1),
                height=3.6
                if curve
                else 0.9 + max(map(len, row_levels)) * max(0.36, 0.2 * n_groups),
                sharex=shared_rows if curve else axis.shared,
                sharey=axis.shared if curve else shared_rows,
            )
        else:
            axes = given_panels(ax, len(panels), where=where)

        for a, (level, at), rs, gs in zip(axes, panels, row_levels, group_levels):
            if curve:
                _draw_curves(a, d, layout, at, gs)
            else:
                _draw_panel(a, d, layout, at, rs, gs)
            if level is not None:
                a.set_title(panel_title(d, layout.facet, level, grid.title))
        _finish_axes(axes, d, layout, axis, created=created, curve=curve)
        add_legend(axes, d, layout, created=created, own=own_legends)
    return axes[0] if layout.facet is None else axes


def split_panels(d: PlotData, facet: str | None) -> list[tuple[Level | None, list[int]]]:
    """Each panel's level and its rows; one panel of every row without ``facet``."""
    everything = list(range(len(d.numbers["est"])))
    if facet is None:
        return [(None, everything)]
    column = d.columns[facet]
    return [(lev, [i for i in everything if column[i] == lev]) for lev in d.levels(facet)]


def panel_title(d: PlotData, facet: str | None, level: Level, length: int) -> str:
    prefix = "" if facet is None else d.title(facet)
    text = f"{prefix}: {level.text}" if prefix else level.text
    return wrapped(text, length)


def _draw_panel(
    ax: Axes,
    d: PlotData,
    layout: Layout,
    at: list[int],
    rows: list[Level | None],
    groups: list[Level | None],
) -> None:
    # A group alone in its panel has nothing to stand apart from.
    alone = layout.group is not None and len({d.columns[layout.group][i] for i in at}) == 1
    step = 0.0 if alone else min(0.22, 0.75 / len(groups))
    for k, level in enumerate(groups):
        mine = [i for i in at if layout.group is None or d.columns[layout.group][i] == level]
        place = [0 if layout.rows is None else rows.index(d.columns[layout.rows][i]) for i in mine]
        y = np.array(place, dtype=float) + (k - (len(groups) - 1) / 2) * step
        dot_whisker(
            ax,
            y,
            *(d.numbers[c][mine] for c in ("est", "lci", "uci")),
            color=palette()[k],
            marker=MARKERS[k],
            label=None if level is None else level.text,
        )
        for i, height in zip(mine, y):
            if i in d.notes:
                ax.text(
                    0.99,
                    height,
                    d.notes[i],
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    size="small",
                    color=REFERENCE,
                )
    ax.set_yticks(range(len(rows)), [wrapped(r.text) if r else "" for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)


def _draw_curves(
    ax: Axes, d: PlotData, layout: Layout, at: list[int], groups: list[Level | None]
) -> None:
    across = d.columns[str(layout.rows)]
    for k, level in enumerate(groups):
        mine = [i for i in at if layout.group is None or d.columns[layout.group][i] == level]
        mine.sort(key=lambda i: across[i].value)
        curve_band(
            ax,
            np.array([across[i].value for i in mine], dtype=float),  # type: ignore[union-attr]
            *(d.numbers[c][mine] for c in ("est", "lci", "uci")),
            color=palette()[k],
            marker=MARKERS[k],
            label=None if level is None else level.text,
        )


def _finish_axes(
    axes: np.ndarray,
    d: PlotData,
    layout: Layout,
    axis: ValueAxis,
    *,
    created: bool,
    curve: bool,
) -> None:
    from matplotlib.ticker import MaxNLocator

    from svy.viz._ticks import TICK_STEPS, FittingLocator

    across, up = axis.title, "" if layout.rows is None else d.title(layout.rows)
    if curve:
        across, up = up, textwrap.fill(across, 40)
    if created and len(axes) > 1:
        axes[0].figure.supxlabel(across, color=axes[0].xaxis.label.get_color(), size="medium")
        axes[0].figure.supylabel(up, color=axes[0].yaxis.label.get_color(), size="medium")
    else:
        for a in axes:
            a.set_xlabel(across)
            a.set_ylabel(up)

    for a in axes:
        values = a.yaxis if curve else a.xaxis
        if axis.reference is not None:
            line = a.axhline if curve else a.axvline
            line(axis.reference, color=REFERENCE, linestyle="--", linewidth=1.0, zorder=1)
        if axis.log:
            _log_scale(a, at_least=3 if len(axes) > 1 else 4)
        elif created:
            values.set_major_locator(
                MaxNLocator(6, steps=TICK_STEPS)
                if curve
                else FittingLocator(3 if len(axes) > 1 else 6)
            )
        values.set_major_formatter(as_percent if axis.percent else as_number)
        if curve and created:
            a.xaxis.set_major_locator(FittingLocator(4 if len(axes) > 1 else 8))
            a.grid(visible=False, axis="x")
            a.grid(visible=True, axis="y")
    if axis.percent and created:
        # Padding would otherwise run a proportion's axis past 0% or 100%.
        lowest = min(0, *np.nan_to_num(d.numbers["lci"], nan=0))
        highest = max(1, *np.nan_to_num(d.numbers["uci"], nan=1))
        for a in axes:
            get, put = (a.get_ylim, a.set_ylim) if curve else (a.get_xlim, a.set_xlim)
            low, high = get()
            put(max(low, lowest), min(high, highest))


# Tick marks within each power of ten, sparsest first.
_LOG_SUBS = ((1,), (1, 3), (1, 2, 5), (1, 1.5, 2, 3, 5, 7))


def _log_scale(ax: Axes, *, at_least: int) -> None:
    """A log axis with ticks at round values, however narrow the range of ratios."""
    from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator

    from svy.viz._ticks import TICK_STEPS

    ax.set_xscale("log")
    low, high = ax.get_xlim()
    options = (LogLocator(subs=subs, numticks=9) for subs in _LOG_SUBS)
    ticks = next(
        (
            o
            for o in options
            if sum(low <= v <= high for v in o.tick_values(low, high)) >= at_least
        ),
        MaxNLocator(at_least + 1, steps=TICK_STEPS),
    )
    ax.xaxis.set_major_locator(ticks)
    ax.xaxis.set_minor_locator(NullLocator())


def as_percent(value: float, _pos: float | None = None) -> str:
    return f"{100 * value:.10g}%"


def as_number(value: float, _pos: float | None = None) -> str:
    return f"{value:,.10g}"


def add_legend(axes: np.ndarray, d: PlotData, layout: Layout, *, created: bool, own: bool) -> None:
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


def with_level(text: str, d: PlotData) -> str:
    """``text`` with the confidence level the intervals share, if they share one."""
    alpha = d.only("alpha")
    return text if alpha is None else f"{text} ({100 * (1 - alpha):g}% CI)"


def wrapped(text: str, length: int = TITLE_LENGTH) -> str:
    return textwrap.fill(text, length, break_long_words=False)
