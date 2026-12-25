# src/svy/imputation/_reimpute.py
"""Repeating what ``impute()`` did, under other weights."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from svy.core.imputed import Imputed
from svy.errors import Code, DataError
from svy.imputation._impute import Imputer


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
        self._data = completed(sample._contiguous_data(), self.records)
        weight = weights(self._data, sample._design.wgt)
        self._imputers = [
            Imputer(r, self._data, self._data.get_column(r.y), weight) for r in self.records
        ]
        for imputer in self._imputers:
            if not _same(imputer.column, self._data.get_column(imputer.record.y)):
                raise _outdated(imputer.record, where)

    def under(self, column: str, *, redraw: bool) -> tuple[list[pl.Series], list[str]]:
        """Each variable imputed with the weights in ``column``, and those that lost donors."""
        weight = weights(self._data, column)
        values: dict[str, pl.Series] = {}
        short = []
        for imputer in self._imputers:
            y = imputer.record.y
            moved = any(name in values for name in imputer.record._inputs)
            data = self._data.with_columns(values.values()) if moved else None
            values[y], lost = imputer.replicate(weight, data, redraw=redraw)
            if lost:
                short.append(y)
        return list(values.values()), short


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
