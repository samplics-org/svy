# svy/viz/_facet.py
"""Which variable goes where on a chart, and the panels that hold it."""

from __future__ import annotations

from typing import Any, NamedTuple, Sequence

import numpy as np

from svy.core.enumerations import PopParam
from svy.errors import VizError
from svy.viz._normalize import OUTCOME, SETTINGS, PlotData


MAX_COLUMNS = 3


class Layout(NamedTuple):
    rows: str | None
    facet: str | None
    group: str | None


def assign(
    data: PlotData,
    *,
    rows: str | None,
    facet: str | None,
    group: str | None,
    where: str,
    rows_name: str = "rows",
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

    pairs = data.only("param") == PopParam.CORR and data.dimensions == [OUTCOME]
    if facet is None and not pairs:
        facet = take(OUTCOME)
    if rows is None:
        rows = take(*data.domains, data.category, OUTCOME if pairs else None)
    if group is None:
        group = take(data.category, *data.domains)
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
    reject_overlap(data, layout, where=where, places=(rows_name, "facet", "group"))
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
) -> None:
    seen: dict[tuple, int] = {}
    for i in range(len(data.numbers["est"])):
        place = tuple(data.columns[c][i] for c in layout if c is not None)
        j = seen.setdefault(place, i)
        if j != i:
            differ = [c for c in SETTINGS if c in data.columns]
            differ = [c for c in differ if data.columns[c][i] != data.columns[c][j]]
            raise VizError.overlapping(where=where, differ=differ, places=places)


def make_panels(
    plt: Any, n: int, *, width: float, height: float, sharex: bool, sharey: bool
) -> np.ndarray:
    """``n`` axes in a grid; only the outer ones carry shared tick labels."""
    ncols = min(n, MAX_COLUMNS)
    nrows = -(-n // ncols)
    fig, grid = plt.subplots(
        nrows,
        ncols,
        figsize=(width, height * nrows),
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
