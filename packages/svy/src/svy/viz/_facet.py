# svy/viz/_facet.py
"""Which variable goes where on a chart, and the panels that hold it."""

from __future__ import annotations

import textwrap

from typing import Any, NamedTuple, Sequence

import numpy as np

from svy.core.enumerations import PopParam
from svy.errors import VizError
from svy.ui.theme import PALETTE
from svy.viz._across import CHARACTER
from svy.viz._normalize import OUTCOME, SETTINGS, PlotData
from svy.viz._options import figure_width, set_width


MAX_COLUMNS = 3
TITLE_LENGTH = 32
_NARROWEST_PANEL = 1.6  # inches


class Layout(NamedTuple):
    rows: str | None
    facet: str | None
    group: str | None


class Grid(NamedTuple):
    columns: int
    title: int  # characters a panel's title can hold before it reaches the next


class ChartLabels(NamedTuple):
    title: str | None = None
    xlabel: str | None = None
    ylabel: str | None = None


def check_labels(
    *,
    title: Any = None,
    xlabel: Any = None,
    ylabel: Any = None,
    where: str,
) -> ChartLabels:
    for param, value in (("title", title), ("xlabel", xlabel), ("ylabel", ylabel)):
        if value is not None and not isinstance(value, str):
            raise VizError.invalid_type(
                where=where, param=param, got=value, expected="a string or None"
            )
    return ChartLabels(title=title, xlabel=xlabel, ylabel=ylabel)


def set_axis_labels(
    axes: Sequence[Any] | np.ndarray,
    *,
    xlabel: str,
    ylabel: str,
    labels: ChartLabels,
    created: bool,
) -> None:
    """Apply axis labels: None keeps svy's default, '' removes it."""
    across = xlabel if labels.xlabel is None else labels.xlabel
    up = ylabel if labels.ylabel is None else labels.ylabel
    if created and len(axes) > 1:
        fig = axes[0].figure
        if across:
            fig.supxlabel(across, color=axes[0].xaxis.label.get_color(), size="medium")
        if up:
            fig.supylabel(up, color=axes[0].yaxis.label.get_color(), size="medium")
    else:
        for a in axes:
            a.set_xlabel(across)
            a.set_ylabel(up)


def set_chart_title(
    axes: Sequence[Any] | np.ndarray,
    labels: ChartLabels,
    *,
    created: bool,
) -> None:
    """Place a left-aligned chart title without clobbering panel names, facts, or shared figures."""
    title = labels.title
    if not title:
        return
    width = set_width() if created else None
    text = (
        textwrap.fill(title, max(10, int((width - 0.9) / CHARACTER)), break_long_words=False)
        if width is not None
        else title
    )
    color = PALETTE["neutral"]["900"]
    if len(axes) == 1:
        a = axes[0]
        existing = a.get_title(loc="left") or a.get_title()
        if not existing:
            a.set_title(text, loc="left", color=color, fontsize="medium")
            return
        if not created:
            a.set_title(f"{text}\n{existing}", loc="left", color=color, fontsize="medium")
            return
    axes[0].figure.suptitle(text, x=0.02, ha="left", color=color, fontsize="large")


def panel_grid(n: int, *, created: bool, beside: float, each: float = 0) -> Grid:
    """How ``n`` panels fit the width set, with ``beside`` inches of names and legend around them all.

    ``each`` is the legend next to every panel.
    """
    width = set_width() if created else None
    if width is None:
        return Grid(min(n, MAX_COLUMNS), TITLE_LENGTH)
    room = width - beside
    columns = min(n, MAX_COLUMNS, max(1, int(room / (_NARROWEST_PANEL + each))))
    return Grid(columns, min(TITLE_LENGTH, max(10, int(room / columns / CHARACTER))))


def fact_line(facts: Sequence[str], *, created: bool) -> str:
    """The facts under a title, broken where a figure of the width set would cut them off."""
    text, width = ", ".join(facts), set_width() if created else None
    if width is None:
        return text
    return textwrap.fill(text, int((width - 0.9) / CHARACTER), break_long_words=False)


def assign(
    data: PlotData,
    *,
    rows: str | None,
    facet: str | None,
    group: str | None,
    where: str,
    rows_name: str = "rows",
    mapping_hint: bool = False,
) -> Layout:
    """Fill the slots the caller left out; every dimension must end up in one."""
    given = {rows_name: rows, "facet": facet, "group": group}
    check_places(data, given, where=where)
    left = [d for d in data.dimensions if d not in given.values()]

    def take(*names: str | None) -> str | None:
        name = next((n for n in names if n in left), None)
        if name is not None:
            left.remove(name)
        return name

    pairs = data.only("param") == PopParam.CORR and not data.domains and data.category is None
    if facet is None and not pairs:
        facet = take(OUTCOME)
    if rows is None:
        rows = take(*data.domains, data.category, OUTCOME if pairs else None, data.named)
    if group is None:
        group = take(data.named, data.category, *data.domains)
    if facet is None:
        facet = take(*left)
    if left:
        used = {rows_name: rows, "facet": facet, "group": group}
        assigned = ", ".join(f"{k}={v!r}" for k, v in used.items() if v is not None)
        raise VizError.unassigned(
            where=where,
            columns=left,
            assigned=assigned,
            places=f"three variables: {rows_name}=, facet= and group=",
        )

    layout = Layout(rows, facet, group)
    reject_overlap(
        data, layout, where=where, places=(rows_name, "facet", "group"), mapping=mapping_hint
    )
    return layout


def check_places(data: PlotData, given: dict[str, str | None], *, where: str) -> None:
    """Every variable the caller placed exists, and is placed once."""
    for param, name in given.items():
        if name is None:
            continue
        if name not in data.columns:
            raise VizError.invalid_choice(
                where=where, param=param, got=name, allowed=list(data.columns)
            )
        twin = next(p for p, other in given.items() if other == name)
        if twin != param:
            raise VizError.invalid_value(
                where=where,
                param=param,
                got=name,
                detail=f"{twin}= and {param}= both name '{name}'; a variable goes in one place.",
            )


def reject_overlap(
    data: PlotData,
    layout: Layout,
    *,
    where: str,
    places: Sequence[str] = ("rows", "facet", "group"),
    mapping: bool = False,
) -> None:
    seen: dict[tuple, int] = {}
    for i in range(len(data.numbers["est"])):
        place = tuple(data.columns[c][i] for c in layout if c is not None)
        j = seen.setdefault(place, i)
        if j != i:
            differ = [c for c in SETTINGS if c in data.columns]
            differ = [c for c in differ if data.columns[c][i] != data.columns[c][j]]
            raise VizError.overlapping(where=where, differ=differ, places=places, mapping=mapping)


def make_panels(
    plt: Any, n: int, ncols: int, *, width: float, height: float, sharex: bool, sharey: bool
) -> np.ndarray:
    """``n`` axes, ``ncols`` side by side; only the outer ones carry shared tick labels."""
    nrows = -(-n // ncols)
    fig, grid = plt.subplots(
        nrows,
        ncols,
        figsize=(figure_width(width), height * nrows),
        sharex=sharex,
        sharey=sharey,
        squeeze=False,
        layout="constrained",
    )
    axes = grid.ravel()
    for i, spare in enumerate(axes[n:], start=n):
        spare.remove()
        axes[i - ncols].tick_params(labelbottom=True)
    return axes[:n]


def given_panels(ax: Any, n: int, *, where: str) -> np.ndarray:
    """The caller's axes, one per panel."""
    from matplotlib.axes import Axes

    axes = np.array([ax], dtype=object) if isinstance(ax, Axes) else np.asarray(ax, dtype=object)
    axes = axes.ravel()
    if not all(isinstance(a, Axes) for a in axes):
        raise VizError.invalid_type(
            where=where, param="ax", got=ax, expected="a matplotlib Axes, or a sequence of them"
        )
    if len(axes) != n:
        raise VizError.invalid_value(
            where=where,
            param="ax",
            got=len(axes),
            detail=f"The chart has {n} panel(s) and ax= holds {len(axes)} Axes.",
            hint="Pass one Axes per panel, e.g. from plt.subplots(1, n), or leave ax= out.",
        )
    return axes
