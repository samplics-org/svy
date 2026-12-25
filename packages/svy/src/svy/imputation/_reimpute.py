# src/svy/imputation/_reimpute.py
"""Repeating what ``impute()`` did, under other weights."""

from __future__ import annotations

import copy

from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl

from svy.core.design import Design
from svy.core.imputed import Imputed
from svy.core.repwgts import RepWgts
from svy.errors import Code, DataError, EstimationWarning
from svy.errors._base import SvyError
from svy.imputation._impute import Imputer
from svy.imputation._runs import Held


if TYPE_CHECKING:
    from svy.core.sample import Sample


def with_dependencies(used: Iterable[Imputed], records: Sequence[Imputed]) -> list[Imputed]:
    """``used`` and the records they were imputed from, each after those it needs."""
    by_name = {r.y: r for r in records}
    found: dict[str, Imputed] = {}

    def add(record: Imputed) -> None:
        if record.y in found:
            return
        for name in record._inputs:
            if name in by_name:
                add(by_name[name])
        found[record.y] = record

    for r in used:
        add(r)
    return list(found.values())


def completed(data: pl.DataFrame, records: Iterable[Imputed], i: int = 0) -> pl.DataFrame:
    """``data`` with the name of each imputed variable holding its imputation ``i``."""
    return data.with_columns(pl.col(r.y_imputed[i]).alias(r.y) for r in records)


def weights(data: pl.DataFrame, column: str | None) -> np.ndarray:
    if column is None:
        return np.ones(data.height)
    return data.get_column(column).cast(pl.Float64).to_numpy()


class Reimputation:
    """The imputed variables an analysis uses, ready to be imputed under each replicate."""

    def __init__(self, sample: Sample, used: Sequence[Imputed], *, where: str) -> None:
        repeatable = [r for r in sample._imputation if r._repeatable]
        self.records = with_dependencies(used, repeatable)
        data = completed(sample._contiguous_data(), self.records)
        own = (c for r in self.records for c in (r.y, r.y_flag, r.draw, *r._inputs))
        read = dict.fromkeys([*own, sample._design.wgt, *sample.rep_columns])
        # A fit keeps this, and a saved fit leaves the other columns behind.
        self._data = data.select(c for c in read if c is not None)
        weight = weights(self._data, sample._design.wgt)
        self.imputers = [
            Imputer(r, self._data, self._data.get_column(r.y), weight) for r in self.records
        ]
        for imputer in self.imputers:
            if not _same(imputer.column, self._data.get_column(imputer.record.y)):
                raise _outdated(imputer.record, where)

    def under(self, column: str, *, redraw: bool) -> tuple[list[pl.Series], list[str]]:
        """Each variable imputed with the weights in ``column``, and those that lost donors."""
        weight = weights(self._data, column)
        values: dict[str, pl.Series] = {}
        short = []
        for imputer in self.imputers:
            y = imputer.record.y
            moved = any(name in values for name in imputer.record._inputs)
            data = self._data.with_columns(values.values()) if moved else None
            values[y], lost = imputer.replicate(weight, data, redraw=redraw)
            if lost:
                short.append(y)
        return list(values.values()), short

    def under_all(
        self, columns: Sequence[str], *, redraw: bool
    ) -> Iterator[tuple[list[pl.Series], list[str]]]:
        """Yield each replicate's completed variables and lost names, batching unchained ones."""
        if not columns:
            return
        rep_w = np.ascontiguousarray(
            self._data.select(columns).cast(pl.Float64).to_numpy().T, dtype=np.float64
        )
        seen: set[str] = set()
        batched: dict[str, tuple[list[pl.Series], list[bool]]] = {}
        for imputer in self.imputers:
            y = imputer.record.y
            if not any(name in seen for name in imputer.record._inputs):
                batched[y] = imputer.replicate_batch(rep_w, redraw=redraw)
            seen.add(y)

        for r in range(len(columns)):
            values: dict[str, pl.Series] = {}
            short: list[str] = []
            for imputer in self.imputers:
                y = imputer.record.y
                if y in batched:
                    cols, lost_flags = batched[y]
                    values[y] = cols[r]
                    if lost_flags[r]:
                        short.append(y)
                else:
                    data = self._data.with_columns(values.values())
                    values[y], lost = imputer.replicate(rep_w[r], data, redraw=redraw)
                    if lost:
                        short.append(y)
            yield list(values.values()), short

    def weight(self, column: str) -> pl.Series:
        return self._data.get_column(column)


class Replicates:
    """The sample under each replicate weight, its imputed variables imputed again under it.

    ``view`` is the completed sample; ``linear`` names the variables in which the
    estimate is linear, the only ones a jackknife can follow when imputed at random.
    """

    def __init__(
        self,
        sample: Sample,
        view: Sample,
        used: Sequence[Imputed],
        *,
        linear: Iterable[str],
        where: str,
        error: type[SvyError],
    ) -> None:
        self.rep = cast(RepWgts, sample._design.rep_wgts)
        self._columns = sample.rep_columns
        self._view = view
        self._names = {r.y for r in used}
        self._reimputation = Reimputation(sample, used, where=where)
        self._lost: dict[str, int] = {}
        self._where = where
        if not self.rep._redraws:
            _check_moves(self._reimputation.records, set(linear), where=where, error=error)

    def __iter__(self) -> Iterator[Sample]:
        self._lost = {}
        for column, (values, lost) in zip(
            self._columns,
            self._reimputation.under_all(self._columns, redraw=self.rep._redraws),
            strict=True,
        ):
            for y in lost:
                self._lost[y] = self._lost.get(y, 0) + 1
            run = copy.copy(self._view)
            run._warnings = Held()
            run._design = Design(wgt=column)
            run._internal_design = dict.fromkeys(self._view._internal_design)
            run._data = self._view._data.with_columns(
                self._reimputation.weight(column), *(v for v in values if v.name in self._names)
            )
            yield run

    def covariance(self, full: np.ndarray, each: np.ndarray) -> np.ndarray:
        """The covariance of the estimates ``full`` from those of ``each`` replicate, by row."""
        center = full if self.rep.variance_center == "estimate" else each.mean(axis=0)
        coefs = np.array(self.rep.coefficients())
        return (each - center).T @ (coefs[:, None] * (each - center))

    def report(self, sample: Sample) -> None:
        """Warn of the replicates that left missing values without respondents."""
        for y, count in self._lost.items():
            sample.warn(_donors_lost(y, count, self.rep.n_reps, self._where))


def needs_replication(
    used: Sequence[Imputed],
    *,
    where: str,
    error: type[SvyError] = DataError,
    reason: str = "",
) -> SvyError:
    return error._imputed_needs_replication(
        where=where, names=[r.y for r in used], y_imputed=used[0].y_imputed[0], reason=reason
    )


def _check_moves(
    records: Sequence[Imputed], linear: set[str], *, where: str, error: type[SvyError]
) -> None:
    """With a jackknife, a random imputation can only move with its expected value."""
    knn = [r.y for r in records if r.method == "knn"]
    if knn:
        raise error.not_applicable(
            where=where,
            method=where.rpartition(".")[2],
            reason=f"{', '.join(map(repr, knn))} was imputed by k-nearest-neighbour matching; "
            "jackknife weights are not valid for k-nearest-neighbour imputation",
            hint="Use bootstrap weights: sample.weighting.create_bs_wgts().",
        )
    behind = {c for r in records for c in r._inputs}
    bad = [r.y for r in records if r._stochastic and (r.y not in linear or r.y in behind)]
    if bad:
        raise error.not_applicable(
            where=where,
            method=where.rpartition(".")[2],
            reason=f"{', '.join(map(repr, bad))} was imputed at random; with jackknife weights "
            "its imputation is only accounted for in a mean, a total, a ratio or a t test of it, "
            "or as the outcome of a Gaussian model",
            hint="Use bootstrap weights: sample.weighting.create_bs_wgts().",
        )


def _donors_lost(y: str, count: int, n_reps: int, where: str) -> EstimationWarning:
    return EstimationWarning(
        code=Code.IMPUTATION_DONORS_LOST,
        title="Replicates without respondents to impute from",
        detail=f"In {count} of the {n_reps} replicates, some missing values of {y!r} had no "
        "respondent left with a positive weight in their cell, or for a level of x. They kept "
        "their full-sample value, so the variance may be too small.",
        where=where,
        var=y,
        got=count,
        hint="Impute with fewer or larger cells.",
    )


def _same(new: pl.Series, stored: pl.Series) -> bool:
    if not stored.dtype.is_float():
        return new.equals(stored)
    if not (new.is_null() == stored.is_null()).all():
        return False
    a, b = new.drop_nulls().to_numpy(), stored.drop_nulls().to_numpy()
    # Another order of the rows changes the sums by their rounding.
    return a.size == 0 or bool(np.abs(a - b).max() <= 1e-8 * np.abs(b).max())


def _outdated(record: Imputed, where: str) -> DataError:
    return DataError.ValueError(
        title="Imputation out of date",
        detail=f"Imputing {record.y!r} again, from the data and weights as they are now, does not "
        f"give the values in {record.y_imputed[0]!r}, so the uncertainty of these values cannot "
        "be estimated. Rows, weights, or a variable used to impute have changed since.",
        code=Code.IMPUTATION_OUTDATED,
        where=where,
        param=record.y,
        hint="Call sample.imputation.impute() again. To analyze part of the sample, use where= "
        "instead of filtering the rows.",
    )
