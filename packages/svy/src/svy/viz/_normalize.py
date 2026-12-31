# svy/viz/_normalize.py
"""One estimate, several, or a frame of them, read into what a chart needs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

import numpy as np
import polars as pl

from svy.core.enumerations import PopParam
from svy.errors import Code, VizError
from svy.estimation.estimate import (
    _IDENTITY_COLS,
    _TAIL_COLS,
    Estimate,
    _display_level,
    stack_estimate_frames,
)


OUTCOME, PAIR = _IDENTITY_COLS
PROB = "p"
RESULT = "result"
SETTINGS = ("param", "variance", "alpha")
_INTERVAL = ("est", "lci", "uci")


class Level(NamedTuple):
    value: Any
    text: str


@dataclass
class PlotData:
    """Estimates to draw. ``columns`` holds each variable's level on every row."""

    numbers: dict[str, np.ndarray]
    columns: dict[str, list[Level | None]]
    domains: list[str]
    #: The outcome's categories, or the probabilities of several quantiles.
    category: str | None
    several_outcomes: bool
    #: Categories of several outcomes, so each outcome has its own.
    nested: bool
    named: str | None = None  # column holding mapping keys, e.g. "result"
    titles: dict[str, str] = field(default_factory=dict)
    #: Row position -> text shown where an estimate cannot be drawn.
    notes: dict[int, str] = field(default_factory=dict)

    @property
    def dimensions(self) -> list[str]:
        """The variables a chart must show, or two estimates would look the same."""
        outcome = [OUTCOME] if self.several_outcomes else []
        named = [self.named] if self.named else []
        return [*outcome, *self.domains, *([self.category] if self.category else []), *named]

    def only(self, name: str) -> Any:
        """The value every row shares in ``name``, else None."""
        values = {lev.value if lev else None for lev in self.columns.get(name, ())}
        return values.pop() if len(values) == 1 else None

    def title(self, name: str) -> str:
        """What to call a variable; outcomes, pooled categories and result names name themselves."""
        if name in (OUTCOME, self.named) or (self.nested and name == self.category):
            return ""
        return self.titles.get(name, name)

    def levels(self, name: str, at: Iterable[int] | None = None) -> list[Level]:
        """The levels of ``name`` on the rows ``at``, in the order the frame lists them."""
        others = [c for c in self.dimensions if c != name]
        runs: dict[tuple, list[Level]] = {}
        for i in range(len(self.numbers["est"])) if at is None else at:
            level = self.columns[name][i]
            if level is not None:
                runs.setdefault(tuple(self.columns[c][i] for c in others), []).append(level)
        return _merged_order(list(runs.values()))


def _merged_order(runs: Sequence[Sequence[Level]]) -> list[Level]:
    """The levels of all ``runs``; one absent from the first run still lands in its place."""
    order: list[Level] = []
    for repeated in runs:
        run = list(dict.fromkeys(repeated))
        for i, level in enumerate(run):
            if level in order:
                continue
            after = next((r for r in run[i + 1 :] if r in order), None)
            order.insert(len(order) if after is None else order.index(after), level)
    return order


def normalize(
    data: Any,
    *,
    where: str,
    numbers: tuple[str, ...] = _INTERVAL,
    allow_mapping: bool = False,
) -> PlotData:
    """``data`` with the columns ``numbers`` read as the values to draw."""
    if isinstance(data, Estimate):
        return _from_estimates([data], where=where, numbers=numbers)
    if isinstance(data, pl.DataFrame):
        return _from_frame(data, domains=None, titles={}, where=where, numbers=numbers)
    if isinstance(data, (list, tuple)) and all(isinstance(e, Estimate) for e in data):
        return _from_estimates(data, where=where, numbers=numbers)
    if allow_mapping and isinstance(data, Mapping):
        if not all(isinstance(k, str) and isinstance(e, Estimate) for k, e in data.items()):
            raise VizError.invalid_type(
                where=where,
                param="data",
                got=data,
                expected="an Estimate, a sequence or mapping of names to Estimates, or a polars DataFrame",
            )
        if not data:
            raise VizError.empty_estimates(where=where, param="data")
        for name, e in data.items():
            if not name:
                raise VizError.invalid_value(
                    where=where,
                    param="data",
                    got=name,
                    detail="Each result in the mapping needs a non-empty name.",
                )
            if not e.estimates:
                raise VizError.invalid_value(
                    where=where,
                    param="data",
                    got=name,
                    detail=f"{name!r} holds no estimates.",
                )
        return _from_estimates(
            list(data.values()), where=where, numbers=numbers, names=list(data.keys())
        )
    expected = (
        "an Estimate, a sequence or mapping of names to Estimates, or a polars DataFrame"
        if allow_mapping
        else "an Estimate, a sequence of them, or a polars DataFrame"
    )
    raise VizError.invalid_type(where=where, param="data", got=data, expected=expected)


def _from_estimates(
    members: Sequence[Estimate],
    *,
    where: str,
    numbers: tuple[str, ...],
    names: Sequence[str] | None = None,
) -> PlotData:
    if names is None:
        members = [e for e in members if e.estimates]
    if not members:
        raise VizError.empty_estimates(where=where, param="data")
    domains = [list(e.estimates[0].by or ()) for e in members]
    for own in domains:
        if set(own) != set(domains[0]):
            raise VizError.level_missing(where=where, column=sorted(set(own) ^ set(domains[0]))[0])
    titles = {}
    for e in members:
        first = e.estimates[0]
        for var in (*(first.by or ()), *(v for p in e.estimates for v in (p.y, p.x) if v)):
            titles.setdefault(var, e._get_var_label(var))
    frames = [m.to_polars() for m in members]
    frame = frames[0] if len(frames) == 1 else stack_estimate_frames(frames)
    named_levels: list[Level | None] | None = None
    if names is not None:
        if RESULT in frame.columns:
            raise VizError.ValueError(
                title="Variable clashes with 'result'",
                detail="A mapping names its results in 'result', which is also a variable here.",
                code=Code.RESULT_COLUMN_CLASH,
                where=where,
                hint="Rename the variable before estimating, or pass a DataFrame with another column name.",
            )
        named_levels = [
            Level(name, name) for name, f in zip(names, frames) for _ in range(f.height)
        ]
    return _from_frame(
        frame, domains=domains[0], titles=titles, where=where, numbers=numbers, named=named_levels
    )


def _from_frame(
    df: pl.DataFrame,
    *,
    domains: list[str] | None,
    titles: dict[str, str],
    where: str,
    numbers: tuple[str, ...],
    named: list[Level | None] | None = None,
) -> PlotData:
    missing = [c for c in numbers if c not in df.columns]
    if missing:
        raise VizError.missing_columns(
            where=where, param="data", missing=missing, available=df.columns
        )
    if df.is_empty():
        raise VizError.empty_estimates(where=where, param="data")

    values = {}
    for c in numbers:
        if not df[c].dtype.is_numeric():
            raise VizError.invalid_type(
                where=where, param=c, got=df[c], expected="a numeric column"
            )
        values[c] = df[c].cast(pl.Float64).fill_null(float("nan")).to_numpy()

    columns: dict[str, list[Level | None]] = {
        c: read_levels(df, c) for c in (*SETTINGS, PROB) if c in df.columns
    }
    ys = df[OUTCOME].to_list() if OUTCOME in df.columns else []
    categorical = [y for y in dict.fromkeys(ys) if y in df.columns]
    params = set(df["param"].to_list()) if "param" in df.columns else {PopParam.QUANTILE}
    probability = PROB in df.columns and params == {PopParam.QUANTILE}
    if domains is None:
        domains = _level_columns(df, skip={*categorical, *([PROB] if probability else [])})
    for c in domains:
        columns[c] = read_levels(df, c)

    outcomes: list[Any] = []
    if ys:
        columns[OUTCOME] = _outcomes(df, titles)
        outcomes = list(dict.fromkeys(columns[OUTCOME]))

    category = None
    if len(categorical) == 1:
        category = categorical[0]
        columns[category] = read_levels(df, category)
    elif categorical:
        category = next(n for n in ("level", "y_level", "category") if n not in columns)
        own = {y: read_levels(df, y) for y in categorical}
        columns[category] = [own[y][i] if y in own else None for i, y in enumerate(ys)]
    elif probability and len(set(columns[PROB])) > 1:
        category = PROB
        titles = {PROB: "Quantile", **titles}

    if named is not None:
        columns[RESULT] = named

    data = PlotData(
        numbers=values,
        columns=columns,
        domains=domains,
        category=category,
        several_outcomes=len(outcomes) > 1,
        nested=len(categorical) > 1,
        named=RESULT if named is not None else None,
        titles=titles,
    )
    for name in data.dimensions:
        if None in columns[name]:
            raise VizError.level_missing(where=where, column=name)
    return data


def _level_columns(df: pl.DataFrame, *, skip: set[str]) -> list[str]:
    known = {*_IDENTITY_COLS, *(f"{c}_label" for c in _IDENTITY_COLS), *_TAIL_COLS, *skip}
    labels = {f"{c}_label" for c in df.columns}
    return [c for c in df.columns if c not in known and c not in labels]


def read_levels(df: pl.DataFrame, name: str) -> list[Level | None]:
    values = df[name].to_list()
    label = f"{name}_label"
    texts = df[label].to_list() if label in df.columns else [None] * len(values)
    return [
        None if v is None else Level(v, _display_level(v) if t is None else str(t))
        for v, t in zip(values, texts)
    ]


def _outcomes(df: pl.DataFrame, titles: dict[str, str]) -> list[Level | None]:
    """Each row's outcome; a ratio or a correlation names both of its variables."""
    out: list[Level | None] = []
    ys = df[OUTCOME].to_list()
    xs = df[PAIR].to_list() if PAIR in df.columns else [None] * len(ys)
    params = df["param"].to_list() if "param" in df.columns else [None] * len(ys)
    for y, x, param in zip(ys, xs, params):
        text = titles.get(y, str(y))
        if x is not None:
            text += (" / " if param == PopParam.RATIO else " × ") + titles.get(x, str(x))
        out.append(None if y is None else Level((y, x), text))
    return out
