# src/svy/core/imputed.py
"""The record of a variable's imputations, and how it follows the sample's data."""

from __future__ import annotations

import dataclasses
import re

from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping, Sequence, get_args

import msgspec
import polars as pl

from svy.core.terms import Cat, Cross, Ord
from svy.errors import Code, DataError, DataWarning


if TYPE_CHECKING:
    from svy.core.sample import Sample

DeclaredMethod = Literal[
    "plausible_values", "regression", "hotdeck", "knn", "pmm", "chained_equations", "other"
]
#: What impute() can do itself.
ImputationMethod = Literal["mean", "ratio", "regression", "hotdeck", "knn", "pmm"]
#: Those that give a row the value of a respondent.
DONOR_METHODS = ("hotdeck", "knn", "pmm")

DECLARE = "Sample.imputation.declare"
IMPUTE = "Sample.imputation.impute"
DETACH = "Sample.imputation.detach"
NUMBER = "{}"  # stands for the imputation number in a column pattern
_HINT = (
    'Give one column per imputation: a list, or a pattern such as "PV{}MATH" or "PVLIT{}", '
    "where {} stands for the imputation number."
)

_COMMON_METHOD_ALIASES: dict[str, str] = {
    "hot_deck": "hotdeck",
    "k_nn": "knn",
    "k_nearest_neighbor": "knn",
    "k_nearest_neighbors": "knn",
    "k_nearest_neighbour": "knn",
    "k_nearest_neighbours": "knn",
    "predictive_mean_matching": "pmm",
}

_DECLARED_METHOD_ALIASES: dict[str, str] = {
    **_COMMON_METHOD_ALIASES,
    "pv": "plausible_values",
    "pvs": "plausible_values",
    "mice": "chained_equations",
    "fcs": "chained_equations",
}


def _normalize_method_key(value: str) -> str:
    return re.sub(r"[\s\-]+", "_", value.strip().lower())


def normalize_imputation_method(method: Any) -> ImputationMethod:
    """Normalize an ``impute(method=...)`` string to its canonical spelling."""
    if not isinstance(method, str) or not method.strip():
        raise DataError.invalid_choice(
            where=IMPUTE, param="method", got=method, allowed=get_args(ImputationMethod)
        )
    key = _normalize_method_key(method)
    resolved = _COMMON_METHOD_ALIASES.get(key, key)
    if resolved not in get_args(ImputationMethod):
        raise DataError.invalid_choice(
            where=IMPUTE, param="method", got=method, allowed=get_args(ImputationMethod)
        )
    return resolved  # type: ignore[return-value]


def normalize_declared_method(method: Any) -> DeclaredMethod | None:
    """Normalize a ``declare(method=...)`` string to its canonical spelling."""
    if method is None:
        return None
    if not isinstance(method, str) or not method.strip():
        raise DataError.invalid_type(
            where=DECLARE, param="method", got=method, expected="text, or None when unknown"
        )
    key = _normalize_method_key(method)
    resolved = _DECLARED_METHOD_ALIASES.get(key, key)
    if resolved not in get_args(DeclaredMethod):
        raise DataError.invalid_choice(
            where=DECLARE,
            param="method",
            got=method,
            allowed=get_args(DeclaredMethod),
            hint='Use "other" for a method not listed, or leave it out when unknown.',
        )
    return resolved  # type: ignore[return-value]


class Imputed(msgspec.Struct, frozen=True, repr_omit_defaults=True):
    """How the variable ``y`` was imputed and where its imputations are."""

    y: str
    y_imputed: tuple[str, ...]  # one per imputation, in order
    # Not DeclaredMethod: a file saved by a later svy may name one this version lacks.
    method: str | None = None
    y_flag: str | None = None  # column true on the imputed rows
    by_svy: bool = False  # whether impute() wrote the columns
    x: tuple[Any, ...] = ()  # auxiliaries: names and terms
    cells: tuple[str, ...] = ()
    add_residual: bool = False
    n_donors: int | None = None  # respondents a value is drawn from, for "knn" and "pmm"
    # Column of each row's random draw, null outside where=. With it an analysis repeats the
    # imputation in each replicate; with several imputations it has no need to.
    draw: str | None = None

    @property
    def _repeatable(self) -> bool:
        return self.draw is not None

    @property
    def _stochastic(self) -> bool:
        return self.add_residual or self.method in DONOR_METHODS

    @property
    def _inputs(self) -> tuple[str, ...]:
        """The variables the values were imputed from."""
        return tuple(dict.fromkeys([*term_columns(self.x), *self.cells]))

    def _described(self) -> tuple[str, ...]:
        said = [f"{f}={v}" for f in ("method", "y_flag") if (v := getattr(self, f)) is not None]
        said += [f"{f}={list(v)!r}" for f in ("x", "cells") if (v := getattr(self, f))]
        return (*self.y_imputed, *said)


def term_columns(terms: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for t in terms:
        if isinstance(t, Cross):
            out += term_columns([t.left, t.right])
        else:
            out.append(t if isinstance(t, str) else t.name)
    return out


def _renamed_term(term: Any, renames: Mapping[str, str]) -> Any:
    if isinstance(term, str):
        return renames.get(term, term)
    if isinstance(term, Cross):
        return Cross(_renamed_term(term.left, renames), _renamed_term(term.right, renames))
    return dataclasses.replace(term, name=renames.get(term.name, term.name))


def restored(record: Imputed) -> Imputed:
    """A record read from JSON, its terms rebuilt."""

    def term(saved: Any) -> Any:
        if isinstance(saved, str):
            return saved
        if "left" in saved:
            return Cross(term(saved["left"]), term(saved["right"]))
        return Ord(**saved) if "levels" in saved else Cat(**saved)

    return msgspec.structs.replace(record, x=tuple(map(term, record.x)))


def _invalid(detail: str, got: Any, *, param: str = "y_imputed") -> DataError:
    return DataError.ValueError(
        title="Invalid imputation columns",
        detail=detail,
        code=Code.IMPUTATION_COLUMNS_INVALID,
        where=DECLARE,
        param=param,
        got=got,
        hint=_HINT,
    )


def _numbered(pattern: str, available: Sequence[str]) -> list[str]:
    """The columns ``pattern`` names, in the order of their numbers, which must run from 1."""
    if pattern.count(NUMBER) > 1:
        raise _invalid(f"{pattern!r} holds {{}} more than once.", pattern)
    before, after = map(re.escape, pattern.split(NUMBER))
    matches = (re.fullmatch(f"{before}([0-9]+){after}", c) for c in available)
    found = sorted((int(m[1]), m[0]) for m in matches if m)
    if not found:
        raise _invalid(f"No column is named {pattern!r} with a number in place of {{}}.", pattern)
    if [n for n, _ in found] != list(range(1, len(found) + 1)):
        shown = ", ".join(c for _, c in found[:12]) + (", ..." if len(found) > 12 else "")
        raise _invalid(
            f"The numbers of the columns named {pattern!r} must run from 1, each once and "
            f"without a gap; found {shown}.",
            pattern,
        )
    return [c for _, c in found]


def make_record(
    y: Any, y_imputed: Any, method: Any, y_flag: Any, *, available: Sequence[str]
) -> Imputed:
    method = normalize_declared_method(method)
    if y_flag is not None and (not isinstance(y_flag, str) or not y_flag):
        raise DataError.invalid_type(
            where=DECLARE, param="y_flag", got=y_flag, expected="text, or None when unknown"
        )
    if not isinstance(y, str):
        raise DataError.invalid_type(where=DECLARE, param="y", got=y, expected="a variable name")
    if not y:
        raise _invalid("The imputed variable needs a name.", y, param="y")
    if isinstance(y_imputed, str) and NUMBER in y_imputed:
        y_imputed = _numbered(y_imputed, available)
    listed = isinstance(y_imputed, Iterable) and not isinstance(y_imputed, (str, bytes))
    cols = list(y_imputed) if listed else []
    if not listed or not all(isinstance(c, str) for c in cols):
        raise DataError.invalid_type(
            where=DECLARE,
            param="y_imputed",
            got=y_imputed,
            expected="a list of column names, or a pattern with {}",
            hint=_HINT,
        )
    if len(cols) < 2:
        raise _invalid(
            f"{y!r} has {len(cols)} column(s); the variance due to imputation is measured "
            "between imputations, so it takes at least two.",
            cols,
        )
    if len(set(cols)) != len(cols):
        raise _invalid(f"{y!r} lists a column twice.", cols)
    if y in cols:
        raise _invalid(f"{y!r} names both the variable and one of its imputations.", cols)
    if y_flag is not None and y_flag in (y, *cols):
        raise _invalid(
            f"{y_flag!r} is both the flag and an imputation of {y!r}.", y_flag, param="y_flag"
        )
    return Imputed(y=y, y_imputed=tuple(cols), method=method, y_flag=y_flag)


def check_records(records: Sequence[Imputed], data: pl.DataFrame) -> None:
    """Raise unless ``data`` holds each record's columns, of one type, under a free name."""
    schema = data.schema
    for r in records:
        if r._repeatable:
            _check_repeatable(r, records, data)
            continue
        missing = [c for c in r.y_imputed if c not in schema]
        if missing:
            raise DataError.missing_columns(
                where=DECLARE, param="y_imputed", missing=missing, available=list(schema)
            )
        if r.by_svy:
            if not _follows(r, data):
                raise _outdated(r)
            continue
        if r.y_flag is not None:
            _check_flag(r, r.y_flag, data)
        kinds = {_kind(schema[c]) for c in r.y_imputed}
        if len(kinds) > 1:
            shown = ", ".join(f"{c} is {schema[c]}" for c in r.y_imputed)
            raise _invalid(f"The columns of {r.y!r} differ in type: {shown}.", list(r.y_imputed))
        if r.y in schema and not (_kind(schema[r.y]) in kinds and _completes(data, r)):
            raise DataError.ValueError(
                title="Imputed variable named like a column",
                detail=f"{r.y!r} is a column of the data, and {r.y_imputed[0]!r} to "
                f"{r.y_imputed[-1]!r} are not completed versions of it.",
                code=Code.IMPUTATION_NAME_TAKEN,
                where=DECLARE,
                param="y",
                got=r.y,
                hint="Use another name. Only the incomplete variable itself may share it: null "
                "where values were imputed, and equal to every imputation elsewhere.",
            )


def _follows(r: Imputed, data: pl.DataFrame) -> bool:
    """Whether the imputations still agree with the flag and with the observed values."""
    schema = data.schema
    flagged = pl.lit(False)
    if r.y_flag is not None:
        if schema[r.y_flag] != pl.Boolean or data.get_column(r.y_flag).null_count():
            return False
        flagged = pl.col(r.y_flag)
    if r.y not in schema:
        return True
    if {_kind(schema[c]) for c in r.y_imputed} != {_kind(schema[r.y])}:
        return False
    observed = ~missing_expr(r.y, schema[r.y])
    return _completes(data, r) and not data.select((flagged & observed).any()).item()


def _outdated(r: Imputed) -> DataError:
    return DataError.ValueError(
        title="Imputation out of date",
        detail=f"{', '.join(map(repr, r.y_imputed))}, {r.y_flag!r} or the observed values of "
        f"{r.y!r} changed after {r.y!r} was imputed.",
        code=Code.IMPUTATION_OUTDATED,
        where=IMPUTE,
        param="y",
        got=r.y,
        hint="Call sample.imputation.impute() again.",
    )


def _check_repeatable(r: Imputed, records: Sequence[Imputed], data: pl.DataFrame) -> None:
    schema = data.schema
    needed = [*r.y_imputed, *_own_columns(r, records)]
    missing = [c for c in needed if c not in schema]
    if missing:
        raise DataError.missing_columns(
            where=IMPUTE,
            param="y",
            missing=missing,
            hint=f"The analyses repeat the imputation of {r.y!r} from these columns.",
        )
    flag, draw = str(r.y_flag), str(r.draw)
    intact = schema[flag] == pl.Boolean and not data.get_column(flag).null_count()
    if intact and r.y in schema:
        imputed = missing_expr(r.y, schema[r.y]) & pl.col(draw).is_not_null()
        flagged = bool(data.select((pl.col(flag) == imputed).all()).item())
        intact = flagged and _completes(data, r)
    if not intact:
        raise _outdated(r)


def _kind(dtype: pl.DataType) -> pl.DataType | str:
    return "numeric" if dtype.is_numeric() else dtype


def _check_flag(r: Imputed, flag: str, data: pl.DataFrame) -> None:
    if flag not in data.columns:
        raise DataError.missing_columns(
            where=DECLARE, param="y_flag", missing=[flag], available=data.columns
        )
    values = data.get_column(flag)
    binary = values.dtype == pl.Boolean or (
        values.dtype.is_numeric() and bool(((values == 0) | (values == 1)).all())
    )
    if not binary or values.null_count():
        raise _invalid(
            f"{flag!r} must be true or false (1 or 0) on every row.", flag, param="y_flag"
        )
    observed = data.filter(~pl.col(flag).cast(pl.Boolean))
    first = pl.col(r.y_imputed[0])
    differ = pl.any_horizontal(pl.col(c).ne_missing(first) for c in r.y_imputed[1:])
    n = observed.select(differ.sum()).item()
    if n:
        raise _invalid(
            f"{flag!r} says {n} row(s) were not imputed, but their imputations of {r.y!r} differ.",
            flag,
            param="y_flag",
        )


def missing_expr(name: str, dtype: pl.DataType) -> pl.Expr:
    c = pl.col(name)
    return c.is_null() | ~c.is_finite() if dtype.is_float() else c.is_null()


def _completes(data: pl.DataFrame, record: Imputed) -> bool:
    y, missing = pl.col(record.y), missing_expr(record.y, data.schema[record.y])
    same = (missing | pl.col(c).eq_missing(y) for c in record.y_imputed)
    return bool(data.select(pl.all_horizontal(*same).all()).item())


def renamed_records(
    records: Sequence[Imputed], renames: Mapping[str, str], data: pl.DataFrame
) -> tuple[Imputed, ...]:
    """The records after ``renames``, checked against the renamed ``data``."""
    out = tuple(
        msgspec.structs.replace(
            r,
            y=renames.get(r.y, r.y),
            y_imputed=tuple(renames.get(c, c) for c in r.y_imputed),
            y_flag=None if r.y_flag is None else renames.get(r.y_flag, r.y_flag),
            x=tuple(_renamed_term(t, renames) for t in r.x),
            cells=tuple(renames.get(c, c) for c in r.cells),
            draw=None if r.draw is None else renames.get(r.draw, r.draw),
        )
        for r in records
    )
    check_records(out, data)
    return out


def imputation_columns(records: Sequence[Imputed]) -> dict[str, str]:
    """Each column the records read, with what it is."""
    held = {
        c: f"used to impute {r.y!r}"
        for r in records
        if r._repeatable
        for c in _own_columns(r, records)
    }
    held |= {c: f"imputation of {r.y!r}" for r in records for c in r.y_imputed}
    return held | {r.y_flag: f"flag of {r.y!r}" for r in records if r.y_flag is not None}


def _own_columns(r: Imputed, records: Sequence[Imputed]) -> list[str]:
    """What repeating the imputation of ``r`` reads besides its values.

    An auxiliary that is itself imputed is read through its own record.
    """
    imputed = {other.y for other in records}
    named = [r.y_flag, r.draw, *(c for c in r._inputs if c not in imputed)]
    return [c for c in named if c is not None]


def forget_dependents(sample: Sample, y: str) -> None:
    """Drop the records imputed from the imputations of ``y``, which are being replaced.

    An analysis that repeats an imputation sees by itself that it no longer holds.
    """
    gone = {y}
    for r in sample._imputation:
        if r.by_svy and not r._repeatable and gone & {*r._inputs}:
            gone.add(r.y)
    names = [r.y for r in sample._imputation if r.y in gone and r.y != y]
    if not names:
        return
    sample._imputation = tuple(r for r in sample._imputation if r.y not in names)
    sample.warn(
        DataWarning(
            code=Code.IMPUTATION_FORGOTTEN,
            title="Imputed variable forgotten",
            detail=f"{', '.join(map(repr, names))} {'was' if len(names) == 1 else 'were'} imputed "
            "from the earlier imputations of "
            f"{y!r}, which are replaced.",
            where="Sample.imputation",
            got=names,
            hint=f"Impute {names[0]!r} again.",
        )
    )


def forget_incomplete(sample: Sample) -> None:
    """Drop the records missing an imputation, with one warning, and the flags that are gone."""
    present = set(sample._data.columns)
    kept = [
        r
        for r in sample._imputation
        if present.issuperset(r.y_imputed)
        and not (r._repeatable and set(_own_columns(r, sample._imputation)) - present)
    ]
    gone = [r.y for r in sample._imputation if r not in kept]
    sample._imputation = tuple(
        r if r.y_flag in present else msgspec.structs.replace(r, y_flag=None) for r in kept
    )
    if not gone:
        return
    sample.warn(
        DataWarning(
            code=Code.IMPUTATION_FORGOTTEN,
            title="Imputed variable forgotten",
            detail=f"The columns removed held imputations of {', '.join(map(repr, gone))} or what "
            "they were imputed from, so the imputation can no longer be accounted for.",
            where="wrangling",
            got=gone,
        )
    )


def refuse_imputed(sample: Sample, names: Iterable[str | None], *, where: str) -> None:
    """Raise when an analysis that ignores the imputation variance uses an imputed variable."""
    names = set(names)
    used = [r for r in sample._imputation if r.y in names]
    if own := [r for r in used if r._repeatable]:
        columns = ", ".join(repr(r.y_imputed[0]) for r in own)
        raise DataError.ValueError(
            title="Analysis not available for imputed variables",
            detail=f"{', '.join(repr(r.y) for r in own)} was imputed by svy, and this analysis "
            "does not account for that yet.",
            code=Code.IMPUTATION_NOT_COMBINED,
            where=where,
            got=[r.y for r in own],
            hint="sample.estimation does, and with replicate weights sample.glm and "
            "sample.categorical do. "
            f"To take the imputed values as observed, name the completed column, {columns}: the "
            "standard errors are then too small.",
        )
    if used:
        raise DataError.ValueError(
            title="Analysis not available for imputed variables",
            detail=f"{', '.join(sorted(repr(r.y) for r in used))} has several imputations, and "
            "this analysis does not combine them yet.",
            code=Code.IMPUTATION_NOT_COMBINED,
            where=where,
            got=sorted(r.y for r in used),
            hint="sample.estimation, sample.glm and sample.categorical combine them. Elsewhere, run "
            "the analysis on each imputation's column and combine the results yourself.",
        )
