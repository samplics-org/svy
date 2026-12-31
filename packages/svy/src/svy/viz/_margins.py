# svy/viz/_margins.py
"""The chart behind ``GLMMargins.plot()`` and ``plot()`` on a list of margins."""

from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import polars as pl

from svy.errors import VizError
from svy.viz._facet import assign, check_labels
from svy.viz._intervals import ValueAxis, draw_intervals, with_level
from svy.viz._normalize import Level, PlotData, read_levels
from svy.viz._style import load_pyplot


if TYPE_CHECKING:
    from svy.glm.margins import GLMMargins


def draw_margins(
    members: Sequence[GLMMargins],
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
    _reject_mixed(members, where=where)
    d = _plot_data(members, where=where)
    across = None if rows else _across(members, d, placed=(facet, group))
    layout = assign(d, rows=rows or across, facet=facet, group=group, where=where)

    effect = members[0].margin_type == "ame"
    probability = members[0]._probability and not effect
    axis = ValueAxis(
        title=with_level(_value_title(members[0], d, effect=effect), d),
        percent=probability,
        reference=0.0 if effect else None,
    )
    return draw_intervals(
        plt, d, layout, axis, ax=ax, where=where, curve=across is not None, labels=labels
    )


def _reject_mixed(members: Sequence[Any], *, where: str) -> None:
    """Members of one ``margins()`` call always agree; a list built by hand may not."""
    first = members[0]
    for m in members:
        if type(m) is not type(first):
            raise VizError.invalid_type(
                where=where, param="results", got=m, expected="margins only"
            )
        for name, what in (("y", "response"), ("margin_type", "kind of margin")):
            if getattr(m, name) != getattr(first, name):
                raise VizError.invalid_value(
                    where=where,
                    param="results",
                    got=[getattr(first, name), getattr(m, name)],
                    detail=f"The margins differ in their {what}, so they share no axis.",
                )


def _plot_data(members: Sequence[GLMMargins], *, where: str) -> PlotData:
    first = members[0]
    at = list(first.at or {})
    for m in members:
        apart = set(m.at or {}) ^ set(at)
        if apart:
            raise VizError.level_missing(where=where, column=sorted(apart)[0])

    df = pl.concat([m.to_polars() for m in members], how="diagonal_relaxed")
    columns = {c: read_levels(df, c) for c in (*at, "outcome", "alpha") if c in df.columns}
    terms = df["term"].to_list()
    contrasts = df["contrast"].to_list() if "contrast" in df.columns else [None] * len(terms)
    effects = list(zip(terms, contrasts))
    one_term = len(set(terms)) == 1
    columns["term"] = [Level(e, _effect_text(*e, short=one_term)) for e in effects]

    category = "outcome" if "outcome" in columns else None
    several = len(set(effects)) > 1
    return PlotData(
        numbers={c: df[c].to_numpy() for c in ("est", "lci", "uci")},
        columns=columns,
        domains=[*(["term"] if several or not (at or category) else []), *at],
        category=category,
        several_outcomes=False,
        nested=False,
        titles={"outcome": first.y, "term": terms[0] if one_term and several else ""},
    )


def _effect_text(term: str, contrast: str | None, *, short: bool) -> str:
    if contrast is None:
        return term
    return contrast if short else f"{term}: {contrast}"


def _across(
    members: Sequence[GLMMargins], d: PlotData, *, placed: tuple[str | None, ...]
) -> str | None:
    """The first numeric ``at`` variable with several values, unless the caller placed it."""
    categorical = members[0]._at_labels or {}
    for name in members[0].at or {}:
        if name in categorical or name in placed:
            continue
        values = {lev.value for lev in d.columns[name] if lev is not None}
        if len(values) > 1 and all(
            isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(v) for v in values
        ):
            return name
    return None


def _value_title(m: GLMMargins, d: PlotData, *, effect: bool) -> str:
    if not effect:
        return f"Predicted {'probability' if m._probability else 'mean'} of {m.y}"
    term, contrast = d.only("term") or (None, None)
    if term is None or "term" in d.dimensions:
        return f"Average marginal effect on {m.y}"
    of = term if contrast is None else f"{term} ({contrast})"
    return f"Average marginal effect of {of} on {m.y}"
