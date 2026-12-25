# src/svy/imputation/_runs.py
"""Running an analysis once per imputation."""

from __future__ import annotations

import copy

from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import polars as pl

from svy.core.imputed import Imputed, check_records
from svy.errors import Code, DataError, EstimationError
from svy.errors._findings import SvyWarning, WarningStore


if TYPE_CHECKING:
    from svy.core.sample import Sample


def check_counts(used: Sequence[Imputed], *, where: str) -> None:
    if len({r._repeatable for r in used}) > 1:
        once, several = (next(r for r in used if r._repeatable is k) for k in (True, False))
        n = len(several.y_imputed)
        raise DataError.ValueError(
            title="Different kinds of imputation",
            detail=f"{once.y!r} was imputed by svy and {several.y!r} was "
            f"{'imputed' if several.by_svy else 'declared'} with {n} imputations; no analysis "
            "accounts for both.",
            code=Code.IMPUTATION_COUNT_MISMATCH,
            where=where,
            hint=f"Impute {once.y!r} with n_imputations={n}. Or name one completed column instead, "
            f"e.g. {once.y_imputed[0]!r}; the standard errors then leave out the uncertainty of "
            "that variable.",
        )
    if len({len(r.y_imputed) for r in used}) > 1:
        shown = ", ".join(f"{r.y!r} has {len(r.y_imputed)}" for r in used)
        raise DataError.ValueError(
            title="Different numbers of imputations",
            detail=f"Variables used together are matched imputation by imputation, but {shown}.",
            code=Code.IMPUTATION_COUNT_MISMATCH,
            where=where,
            hint="Give each as many imputations.",
        )


def listed(value: Any) -> Any:
    # The names are read here and again by the analysis, so an iterator is kept.
    return list(value) if isinstance(value, Iterator) else value


def names_in(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, Iterable):
        return set().union(*map(names_in, value))
    return set()


def absent_domain(domain: str, i: int, *, where: str) -> EstimationError:
    detail = f"No record is in {domain} in imputation {i + 1}, so there is nothing to combine."
    return _absent(detail, where=where)


def differs(i: int, reason: str, *, where: str) -> EstimationError:
    """Imputation ``i`` leaves empty what the others analyze."""
    detail = f"Imputation {i + 1} cannot be analyzed as the others are: {reason}"
    return _absent(detail, where=where)


def _absent(detail: str, *, where: str) -> EstimationError:
    return EstimationError.ValueError(
        title="Domain absent from an imputation",
        detail=detail,
        code=Code.IMPUTATION_DOMAIN_ABSENT,
        where=where,
        hint="Group the levels of the imputed variable, so that each domain has records in "
        "every imputation.",
    )


class Held(WarningStore):
    """Holds back what the runs find, to report it once instead of once per imputation."""

    __slots__ = ()

    def add(self, w: SvyWarning) -> bool:
        super().add(w)
        return False


def views(sample: Sample, used: Sequence[Imputed], held: Held) -> Iterator[Sample]:
    """The sample once per imputation, each used variable's name holding that imputation."""
    sample._sync_parts()
    base = sample._fork()
    base._imputation = ()
    base._warnings = held
    data = base._contiguous_data()
    check_records([r for r in used if r.y in data.columns], data)
    for r in used:
        meta = base._metadata.get(r.y_imputed[0])
        if meta is not None and base._metadata.get(r.y) is None:
            base._metadata.set(r.y, meta._clone(name=r.y, label=None))
    for i in range(len(used[0].y_imputed)):
        view = copy.copy(base)
        view._internal_design = dict(base._internal_design)
        view._data = data.with_columns(pl.col(r.y_imputed[i]).alias(r.y) for r in used)
        yield view


def under_version(findings: Iterable[SvyWarning], version: int) -> list[SvyWarning]:
    """The runs' findings, as made on the sample's data: a repeat is then one finding."""
    out = list(findings)
    for f in out:
        f.state = version
    return out
