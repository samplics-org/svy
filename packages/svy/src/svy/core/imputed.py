# src/svy/core/imputed.py
"""The record of a variable's imputations, and how it follows the sample's data."""

from __future__ import annotations

import re

from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping, Sequence, get_args

import msgspec
import polars as pl

from svy.errors import Code, DataError, DataWarning


if TYPE_CHECKING:
    from svy.core.sample import Sample

ImputationMethod = Literal[
    "plausible_values", "regression", "hotdeck", "pmm", "chained_equations", "other"
]

_DECLARE = "Sample.imputation.declare"
_NUMBER = "{}"  # stands for the imputation number in a column pattern
_HINT = (
    'Give one column per imputation: a list, or a pattern such as "PV{}MATH", '
    "where {} stands for the imputation number."
)


class Imputed(msgspec.Struct, frozen=True):
    """How the variable ``y`` was imputed and where its imputations are."""

    y: str
    y_imputed: tuple[str, ...]  # one per imputation, in order
    # Not ImputationMethod: a file saved by a later svy may name one this version lacks.
    method: str | None = None
    y_flag: str | None = None  # column true on the imputed rows

    def _described(self) -> tuple[str, ...]:
        said = [f"{f}={v}" for f in ("method", "y_flag") if (v := getattr(self, f)) is not None]
        return (*self.y_imputed, *said)


def _invalid(detail: str, got: Any, *, param: str = "y_imputed") -> DataError:
    return DataError.ValueError(
        title="Invalid imputation columns",
        detail=detail,
        code=Code.IMPUTATION_COLUMNS_INVALID,
        where=_DECLARE,
        param=param,
        got=got,
        hint=_HINT,
    )


def _numbered(pattern: str, available: Sequence[str]) -> list[str]:
    """The columns ``pattern`` names, in the order of their numbers, which must run from 1."""
    if pattern.count(_NUMBER) > 1:
        raise _invalid(f"{pattern!r} holds {{}} more than once.", pattern)
    before, after = map(re.escape, pattern.split(_NUMBER))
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
    for param, value in (("method", method), ("y_flag", y_flag)):
        if value is not None and (not isinstance(value, str) or not value):
            raise DataError.invalid_type(
                where=_DECLARE, param=param, got=value, expected="text, or None when unknown"
            )
    if method is not None and method not in get_args(ImputationMethod):
        raise DataError.invalid_choice(
            where=_DECLARE,
            param="method",
            got=method,
            allowed=get_args(ImputationMethod),
            hint='Use "other" for a method not listed, or leave it out when unknown.',
        )
    if not isinstance(y, str):
        raise DataError.invalid_type(where=_DECLARE, param="y", got=y, expected="a variable name")
    if not y:
        raise _invalid("The imputed variable needs a name.", y, param="y")
    if isinstance(y_imputed, str) and _NUMBER in y_imputed:
        y_imputed = _numbered(y_imputed, available)
    listed = isinstance(y_imputed, Iterable) and not isinstance(y_imputed, (str, bytes))
    cols = list(y_imputed) if listed else []
    if not listed or not all(isinstance(c, str) for c in cols):
        raise DataError.invalid_type(
            where=_DECLARE,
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
        missing = [c for c in r.y_imputed if c not in schema]
        if missing:
            raise DataError.missing_columns(
                where=_DECLARE, param="y_imputed", missing=missing, available=list(schema)
            )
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
                where=_DECLARE,
                param="y",
                got=r.y,
                hint="Use another name. Only the incomplete variable itself may share it: null "
                "where values were imputed, and equal to every imputation elsewhere.",
            )


def _kind(dtype: pl.DataType) -> pl.DataType | str:
    return "numeric" if dtype.is_numeric() else dtype


def _check_flag(r: Imputed, flag: str, data: pl.DataFrame) -> None:
    if flag not in data.columns:
        raise DataError.missing_columns(
            where=_DECLARE, param="y_flag", missing=[flag], available=data.columns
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


def _completes(data: pl.DataFrame, record: Imputed) -> bool:
    y = pl.col(record.y)
    same = (y.is_null() | pl.col(c).eq_missing(y) for c in record.y_imputed)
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
        )
        for r in records
    )
    check_records(out, data)
    return out


def imputation_columns(records: Sequence[Imputed]) -> dict[str, str]:
    """Each column the records read, with what it is."""
    held = {c: f"imputation of {r.y!r}" for r in records for c in r.y_imputed}
    return held | {r.y_flag: f"flag of {r.y!r}" for r in records if r.y_flag is not None}


def forget_incomplete(sample: Sample) -> None:
    """Drop the records missing an imputation, with one warning, and the flags that are gone."""
    present = set(sample._data.columns)
    kept = [r for r in sample._imputation if present.issuperset(r.y_imputed)]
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
            detail=f"The columns removed held imputations of {', '.join(map(repr, gone))}, "
            "which can no longer be analyzed.",
            where="wrangling",
            got=gone,
        )
    )


def refuse_imputed(sample: Sample, names: Iterable[str | None], *, where: str) -> None:
    """Raise when an analysis that ignores the imputation variance uses an imputed variable."""
    declared = {r.y for r in sample._imputation}
    used = sorted(declared.intersection(n for n in names if n))
    if used:
        raise DataError.ValueError(
            title="Analysis not available for imputed variables",
            detail=f"{', '.join(map(repr, used))} has several imputations, and this analysis "
            "does not combine them yet.",
            code=Code.IMPUTATION_NOT_COMBINED,
            where=where,
            got=used,
            hint="sample.estimation, sample.glm and sample.categorical combine them. Elsewhere, run "
            "the analysis on each imputation's column and combine the results yourself.",
        )
