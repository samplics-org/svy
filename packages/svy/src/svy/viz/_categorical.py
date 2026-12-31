# svy/viz/_categorical.py
"""The charts behind ``Table.plot()`` and ``TTest.plot()``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence, cast

import numpy as np
import polars as pl

from svy.errors import VizError
from svy.viz._facet import ChartLabels, Layout, assign, check_labels
from svy.viz._intervals import ValueAxis, draw_intervals, with_level
from svy.viz._normalize import OUTCOME, Level, PlotData, read_levels
from svy.viz._style import REFERENCE, load_pyplot


if TYPE_CHECKING:
    from svy.categorical.table import Table
    from svy.categorical.ttest import TTest


_INTERVAL = ("est", "lci", "uci")
_MEANS, _DIFFERENCE = Level("mean", "Mean"), Level("difference", "Difference")
_GROUP, _DOMAIN = "group", "domain"


def draw_table(
    table: Table,
    *,
    rows: str | None,
    facet: str | None,
    group: str | None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> Any:
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    df = table.to_polars()
    if df.is_empty():
        raise VizError.empty_estimates(where=where, param="table")
    variables = [v for v in (table.row, table.col) if v is not None]
    # The shares of one column are compared with each other, so they stay on one row.
    order = variables[::-1] if table.share_of == "col" else variables
    percent = table.units != "count"
    d = PlotData(
        numbers={
            c: df[c].to_numpy() / (100 if table.units == "percent" else 1) for c in _INTERVAL
        },
        columns={c: read_levels(df, c) for c in (*variables, "alpha")},
        domains=order,
        category=None,
        several_outcomes=False,
        nested=False,
        titles={v: table._get_var_label(v) for v in variables},
    )
    layout = assign(d, rows=rows, facet=facet, group=group, where=where)
    axis = ValueAxis(title=with_level(_cell_title(table, d), d), percent=percent)
    return draw_intervals(plt, d, layout, axis, ax=ax, where=where, labels=labels)


def _cell_title(table: Table, d: PlotData) -> str:
    if table.units == "count":
        return "Estimated count"
    if table.col is None:
        return "Proportion"
    if table.share_of == "total":
        return "Share of the total"
    return f"Share within {d.title(table.row if table.share_of == 'row' else table.col)}"


def draw_ttest(
    test: TTest,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any,
    where: str,
) -> Any:
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    if not test.tests:
        raise VizError.empty_estimates(where=where, param="test")
    if test.groups is None:
        return _draw_one_mean(plt, test, ax=ax, where=where, labels=labels)
    return _draw_groups(plt, test, ax=ax, where=where, labels=labels)


def _draw_one_mean(plt: Any, test: TTest, *, ax: Any, where: str, labels: ChartLabels) -> Any:
    """The mean, or mean difference of a pair, against the value the test compares it with."""
    df = test.to_polars("estimates")
    y = test.y if test.pair is None else " - ".join(test.pair)
    d = _plot_data(test, df, {})
    layout = Layout(_DOMAIN if test.by else None, None, None)
    axis = ValueAxis(title=with_level(f"Mean of {y}", d), reference=float(test.mean_h0))
    return draw_intervals(plt, d, layout, axis, ax=ax, where=where, labels=labels)


def _draw_groups(plt: Any, test: TTest, *, ax: Any, where: str, labels: ChartLabels) -> Any:
    """The group means in one panel and their difference in the other, each on its scale."""
    assert test.groups is not None
    means, tests = test.to_polars("estimates"), test.to_polars()
    first, second = (test._group_text(level) for level in test.groups.levels)
    groups = [Level(lev, test._group_text(lev)) for lev in means[test.groups.var].to_list()]
    df = pl.concat([means, tests], how="diagonal_relaxed")
    d = _plot_data(
        test,
        df,
        {
            OUTCOME: [_MEANS] * means.height + [_DIFFERENCE] * tests.height,
            _GROUP: [*groups, *[Level(OUTCOME, f"{second} - {first}")] * tests.height],
        },
    )
    if test.by:
        layout = Layout(_DOMAIN, OUTCOME, _GROUP)
    else:
        layout = Layout(_GROUP, OUTCOME, None)
        d.nested = True  # each panel lists its own rows
    axis = ValueAxis(title=with_level(test.y, d), shared=False)
    axes = cast(
        np.ndarray, draw_intervals(plt, d, layout, axis, ax=ax, where=where, labels=labels)
    )
    axes[1].axvline(0, color=REFERENCE, linestyle="--", linewidth=1.0, zorder=1)
    return axes


def _plot_data(
    test: TTest, df: pl.DataFrame, columns: dict[str, Sequence[Level | None]]
) -> PlotData:
    by: Sequence[str] = test.by or ()
    levels = [read_levels(df, c) for c in by]
    domain: list[Level | None] = [
        Level(tuple(lev and lev.value for lev in row), ", ".join(lev.text for lev in row if lev))
        for row in zip(*levels)
    ]
    titles = {c: labels.var_label or c for c, labels in test._labels().items()}
    return PlotData(
        numbers={c: df[c].cast(pl.Float64).to_numpy().astype(np.float64) for c in _INTERVAL},
        columns={
            **{c: list(v) for c, v in columns.items()},
            "alpha": read_levels(df, "alpha"),
            **({_DOMAIN: list(domain)} if by else {}),
        },
        domains=[_DOMAIN] if by else [],
        category=_GROUP if _GROUP in columns else None,
        several_outcomes=OUTCOME in columns,
        nested=False,
        titles={
            _DOMAIN: ", ".join(titles.get(c, c) for c in by),
            _GROUP: test.groups.var if test.groups is not None else "",
        },
    )
