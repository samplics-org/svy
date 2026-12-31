# svy/viz/_coefs.py
"""The coefficient chart behind the ``plot()`` of the ``glm`` fits."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from svy.errors import VizError
from svy.viz._facet import assign, check_labels
from svy.viz._intervals import ValueAxis, draw_intervals, with_level
from svy.viz._normalize import PlotData, read_levels
from svy.viz._style import load_pyplot


def draw_coefs(
    fit: Any,
    *,
    value_title: str,
    exponentiate: bool,
    intercept: bool,
    ax: Any,
    where: str,
    rows: str | None = None,
    facet: str | None = None,
    group: str | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> Any:
    plt = load_pyplot(where=where)
    labels = check_labels(title=title, xlabel=xlabel, ylabel=ylabel, where=where)
    df = fit.to_polars(exponentiate=exponentiate)
    if not intercept:
        df = df.filter(pl.col("term") != "_intercept_")
    if df.is_empty():
        raise VizError.empty_estimates(
            where=where, param="fit", hint="The model has no predictors to draw."
        )
    d = _plot_data(df, fit.y)
    layout = assign(d, rows=rows, facet=facet, group=group, where=where)
    axis = ValueAxis(
        title=with_level(value_title, d),
        log=exponentiate,
        reference=1.0 if exponentiate else 0.0,
    )
    return draw_intervals(plt, d, layout, axis, ax=ax, where=where, labels=labels)


def _plot_data(df: pl.DataFrame, y: str) -> PlotData:
    est = df.columns[df.columns.index("se") - 1]  # named for the ratio when exponentiated
    numbers = {
        k: df[c].to_numpy().copy() for k, c in (("est", est), ("lci", "lci"), ("uci", "uci"))
    }
    columns = {c: read_levels(df, c) for c in ("term", "outcome", "alpha") if c in df.columns}

    # A separated coefficient has diverged: its value is where the fit stopped.
    diverged = np.isnan(numbers["lci"]) | np.isnan(numbers["uci"])
    numbers["est"][diverged] = np.nan
    return PlotData(
        numbers=numbers,
        columns=columns,
        domains=["term"],
        category="outcome" if "outcome" in columns else None,
        several_outcomes=False,
        nested=False,
        titles={"term": "", "outcome": y},
        notes={int(i): "no interval" for i in np.flatnonzero(diverged)},
    )
