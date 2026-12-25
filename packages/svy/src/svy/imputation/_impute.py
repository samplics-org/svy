# src/svy/imputation/_impute.py
"""The imputed values of one variable, under the sample's weights or a replicate's."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from itertools import pairwise
from typing import Any, NamedTuple

import numpy as np
import polars as pl

from svy.core.imputed import DONOR_METHODS, IMPUTE, Imputed
from svy.core.terms import Cat, Cross, Ord
from svy.errors import Code, DataError


_CODE = "__svy_code__"
#: Share of the full-sample information under which a replicate does not determine a coefficient.
_NO_INFORMATION = 1e-9


class _Rows(NamedTuple):
    """The donors and the takers with their cells, as positions among the rows in scope."""

    x: np.ndarray
    donors: np.ndarray  # sorted by cell, and by value within a cell
    donor_cell: np.ndarray
    takers: np.ndarray
    taker_cell: np.ndarray


class Imputer:
    """How ``record`` imputes ``data``, which has its flag, its draws and complete inputs.

    ``y`` holds the observed values; what it holds on the flagged rows does not matter.
    """

    def __init__(
        self, record: Imputed, data: pl.DataFrame, y: pl.Series, weight: np.ndarray
    ) -> None:
        self.record = record
        draw = data.get_column(str(record.draw))
        self._scope = np.flatnonzero(draw.is_not_null().to_numpy())
        self._draw = draw.gather(self._scope).to_numpy()
        self._taker = data.get_column(str(record.y_flag)).gather(self._scope).to_numpy()
        w = weight[self._scope]
        self._donor = ~self._taker & (w > 0)
        self._y = y

        self._from_donors = record.method in DONOR_METHODS
        # Categories have no mean to move, only donors to draw.
        self._numeric = y.dtype.is_numeric() or y.dtype == pl.Boolean
        observed = y.gather(self._scope)
        self._order = observed.rank("dense").fill_null(0).to_numpy()
        self._number = (
            observed.cast(pl.Float64).to_numpy() if self._numeric else np.zeros(len(observed))
        )

        inputs = data.select(record._inputs)[self._scope] if record._inputs else None
        self._levels: dict[str, pl.DataFrame] = {}
        self._cells: pl.DataFrame | None = None
        self._learn(inputs)
        self._rows = self._arranged(inputs)
        self._basis, self._rank, self._coef = self._model(w)
        self._fitted = self._applied(self._rows)
        self._source = np.arange(len(self._scope))
        self._value, self._noise = np.zeros((2, len(self._scope)))
        if record.method == "pmm":
            self._match(w)
        else:
            self._impute(w)
        self.column = self._completed(self._value, self._source, as_donors=self._from_donors)

    # ── The inputs as numbers ──────────────────────────────────────────────

    def _learn(self, inputs: pl.DataFrame | None) -> None:
        """The levels and cells of the donors; each taker needs one of them."""
        if inputs is None:
            if self._taker.any() and not self._donor.any():
                raise self._no_donors([])
            return
        for term in categorical_terms(self.record.x):
            table = _known(inputs.select(term.name).filter(self._donor))
            self._refuse_new(inputs.select(term.name), table)
            levels = table.get_column(term.name).to_list()
            if isinstance(term, Ord):
                levels = term._order(levels, where=IMPUTE)
            elif term.ref is not None and term.ref not in levels:
                raise DataError.invalid_choice(
                    where=IMPUTE, param=f"ref of {term.name!r}", got=term.ref, allowed=levels
                )
            elif term.ref is not None:
                levels = [term.ref, *(v for v in levels if v != term.ref)]
            code = {v: i for i, v in enumerate(levels)}
            order = [code[v] for v in table.get_column(term.name).to_list()]
            self._levels[term.name] = table.with_columns(pl.Series(_CODE, order, pl.Int64))
        if self.record.cells:
            self._cells = _known(inputs.select(self.record.cells).filter(self._donor))
            self._refuse_new(inputs.select(self.record.cells), self._cells)
        elif self._taker.any() and not self._donor.any():
            raise self._no_donors([])

    def _refuse_new(self, values: pl.DataFrame, table: pl.DataFrame) -> None:
        new = (
            values.filter(self._taker & (_codes(values, table) < 0)).unique().sort(values.columns)
        )
        if new.height:
            raise self._no_donors([_place(row) for row in new.iter_rows(named=True)])

    def _arranged(self, inputs: pl.DataFrame | None) -> _Rows:
        """The model's columns and the cells; rows of a level or cell without donors are left out."""
        n = len(self._scope)
        x, cell = [] if self.record.method == "ratio" else [np.ones(n)], np.zeros(n, np.int64)
        if inputs is not None:
            if self._cells is not None:
                cell = _codes(inputs.select(self.record.cells), self._cells)
            codes = {v: _codes(inputs.select(v), t) for v, t in self._levels.items()}
            for code in codes.values():
                cell = np.where(code < 0, -1, cell)
            x += [c for term in self.record.x for c in self._columns(term, inputs, codes)]
        donors = np.flatnonzero(self._donor & (cell >= 0))
        donors = donors[np.lexsort((self._order[donors], cell[donors]))]
        takers = np.flatnonzero(self._taker & (cell >= 0))
        return _Rows(np.column_stack(x), donors, cell[donors], takers, cell[takers])

    def _columns(
        self, term: Any, inputs: pl.DataFrame, codes: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        if isinstance(term, str):
            return [inputs.get_column(term).cast(pl.Float64).to_numpy()]
        if isinstance(term, Cross):
            left, right = (self._columns(t, inputs, codes) for t in (term.left, term.right))
            return [a * b for a in left for b in right]
        code = codes[term.name]
        return [(code == i).astype(float) for i in range(1, self._levels[term.name].height)]

    # ── The model of each cell ─────────────────────────────────────────────

    def _model(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each cell's weighted least squares, or ratio of weighted totals.

        The first array turns the columns of x into ones whose full-sample
        information is the identity, so a replicate's stays well conditioned;
        the second is how many of these each cell has.
        """
        n_cells = 1 if self._cells is None else self._cells.height
        k = self._rows.x.shape[1]
        basis, rank, coef = (
            np.zeros((n_cells, k, k)),
            np.zeros(n_cells, int),
            np.zeros((n_cells, k)),
        )
        if not self._numeric:
            return basis, rank, coef
        rows = self._rows
        ends = np.searchsorted(rows.donor_cell, np.arange(n_cells + 1))
        by_cell = np.argsort(rows.taker_cell, kind="stable")
        taker_ends = np.searchsorted(rows.taker_cell[by_cell], np.arange(n_cells + 1))
        for c in range(n_cells):
            donors = rows.donors[ends[c] : ends[c + 1]]
            takers = rows.takers[by_cell[taker_ends[c] : taker_ends[c + 1]]]
            if not donors.size:
                continue
            x, y, root = rows.x[donors], self._number[donors], np.sqrt(w[donors])
            if self.record.method == "ratio":
                total = root**2 @ x[:, 0]
                if total > 0:
                    basis[c], rank[c], coef[c] = 1 / total, 1, root**2 @ y / total
                elif takers.size:
                    raise self._undetermined(c, len(takers))
                continue
            scale = np.abs(x).max(axis=0)
            scale[scale == 0] = 1.0
            u, s, vt = np.linalg.svd(root[:, None] * x / scale, full_matrices=False)
            r = int((s > s[0] * max(x.shape) * np.finfo(float).eps).sum())
            wanted = rows.x[takers] / scale
            off = np.abs(wanted - wanted @ vt[:r].T @ vt[:r]).max(axis=1)
            unknown = int((off > 1e-7 * np.abs(wanted).max(axis=1)).sum())
            if unknown:
                raise self._undetermined(c, unknown)
            basis[c, :, :r] = vt[:r].T / s[:r] / scale[:, None]
            rank[c] = r
            coef[c] = basis[c, :, :r] @ (u[:, :r].T @ (root * y))
        return basis, rank, coef

    def _applied(self, rows: _Rows) -> tuple[np.ndarray, np.ndarray]:
        """The donors' x in the basis of their cell, and their residuals."""
        x = rows.x[rows.donors]
        axes = np.moveaxis(self._basis, 2, 0)
        z = np.column_stack([_predicted(x, axis, rows.donor_cell) for axis in axes])
        return z, self._number[rows.donors] - _predicted(x, self._coef, rows.donor_cell)

    def _refitted(self, rows: _Rows, w: np.ndarray, moved: bool) -> tuple[np.ndarray, np.ndarray]:
        """The coefficients under the donors' weights ``w``, and the cells these do not determine.

        What a cell's donors no longer determine stays as in the full sample.
        """
        z, residual = self._applied(rows) if moved else self._fitted
        score = np.ones_like(z) if self.record.method == "ratio" else z
        weighted = w[:, None] * np.column_stack([z, residual])
        ends = np.searchsorted(rows.donor_cell, np.arange(len(self._coef) + 1))
        sums = np.stack([score[a:b].T @ weighted[a:b] for a, b in pairwise(ends)])
        gram, right = sums[:, :, :-1], sums[:, :, -1]
        info, axes = np.linalg.eigh(gram)
        kept = info > _NO_INFORMATION
        along = np.einsum("cji,cj->ci", axes, right) / np.where(kept, info, np.inf)
        step = np.einsum("cij,cj->ci", axes, along)
        coef = self._coef + np.einsum("cij,cj->ci", self._basis, step)
        return coef, kept.sum(axis=1) < self._rank

    def _undetermined(self, cell: int, takers: int) -> DataError:
        place = "" if self._cells is None else f" with {_place(self._cells.row(cell, named=True))}"
        return DataError.ValueError(
            title="Imputed value not determined",
            detail=f"The respondents{place} do not determine {self.record.y!r} for {takers} "
            "row(s): a term of x is constant among them, or a combination of levels is absent.",
            code=Code.IMPUTATION_NO_DONORS,
            where=IMPUTE,
            param="x",
            hint="Use fewer terms, or group levels or cells.",
        )

    def _no_donors(self, places: Sequence[str]) -> DataError:
        shown = "; ".join(places[:5]) + (f"; and {len(places) - 5} more" if places[5:] else "")
        return DataError.ValueError(
            title="No respondent to impute from",
            detail=f"{self.record.y!r} is missing where nobody has it observed with a positive "
            f"weight{': ' + shown if shown else ''}.",
            code=Code.IMPUTATION_NO_DONORS,
            where=IMPUTE,
            param="cells" if self.record.cells else "x" if self.record.x else "y",
            got=list(places) or None,
            hint="Group levels, so that each has respondents, or leave these rows out with where=.",
        )

    # ── The values ─────────────────────────────────────────────────────────

    def _impute(self, w: np.ndarray) -> None:
        """The values the sample's weights give."""
        x, d, donor_cell, t, cell = self._rows
        expected = _predicted(x[t], self._coef, cell)
        if self._from_donors:
            self._source[t] = d[_drawn(w[d], donor_cell, self._draw[t], cell)]
            self._value[t] = self._number[self._source[t]]
            self._noise[t] = self._value[t] - expected
            return
        if self.record.add_residual:
            residual = self._fitted[1]
            order, at = _ranked_draw(residual, w[d], donor_cell, self._draw[t], cell)
            self._noise[t] = residual[order][at]
        self._value[t] = expected + self._noise[t]

    def _match(self, w: np.ndarray) -> None:
        """Give each taker the value of one of the donors whose predictions are closest to its own.

        Both predictions use the weights ``w``, redrawn for each imputation. Predicting the donors
        with the full sample's model instead counts its uncertainty twice, as the draw has it too.
        """
        x, d, donor_cell, t, cell = self._rows
        predicted = _predicted(x[d], self._coef, donor_cell)
        wanted = _predicted(x[t], self._coef, cell)
        order = np.lexsort((predicted, donor_cell))
        predicted, d = predicted[order], d[order]
        first, end = np.zeros((2, len(t)), int)
        for c in np.unique(cell):
            a, b = np.searchsorted(donor_cell, [c, c + 1])
            here = cell == c
            near = _nearest(predicted[a:b], wanted[here], int(self.record.n_donors or 1))
            first[here], end[here] = a + near[0], a + near[1]
        self._source[t] = d[_drawn_between(w[d], first, end, self._draw[t])]

    def replicate(
        self, weight: np.ndarray, data: pl.DataFrame | None = None, *, redraw: bool
    ) -> tuple[pl.Series, bool]:
        """The completed variable under ``weight``, and whether some rows lost their donors.

        ``data`` is given when an input is itself imputed, with its values in
        this replicate. With ``redraw``, a random imputation reads the donors'
        distribution under ``weight`` at each row's own random number; without,
        a numeric value moves as its expectation does (Rao 1996). Rows without
        donors keep their value.
        """
        w = weight[self._scope]
        moved = data is not None
        rows = self._rows
        if moved:
            rows = self._arranged(data.select(self.record._inputs)[self._scope])
        x, d, donor_cell, t, cell = rows
        source, value = self._source.copy(), self._value.copy()
        lost = np.ones(len(w), bool)

        if self._from_donors and redraw:
            at = _drawn(w[d], donor_cell, self._draw[t], cell)
            source[t] = np.where(at >= 0, d[at], source[t])
            lost[t] = at < 0
        else:
            coef, short = self._refitted(rows, w[d], moved)
            noise = self._noise[t]
            if self.record.add_residual and redraw:
                residual = self._number[d] - _predicted(x[d], coef, donor_cell)
                order, at = _ranked_draw(residual, w[d], donor_cell, self._draw[t], cell)
                noise = np.where(at >= 0, residual[order][at], noise)
            value[t] = _predicted(x[t], coef, cell) + noise
            lost[t] = short[cell]
        column = self._completed(value, source, as_donors=self._from_donors and redraw)
        return column, bool((lost & self._taker & (w > 0)).any())

    def _completed(self, value: np.ndarray, source: np.ndarray, *, as_donors: bool) -> pl.Series:
        """``y`` with the values, or the values of the source rows, on the flagged rows."""
        if as_donors:
            at = np.arange(len(self._y))
            at[self._scope[self._taker]] = self._scope[source[self._taker]]
            return self._y.gather(at)
        out = np.zeros(len(self._y))
        out[self._scope] = value
        taker = np.zeros(len(self._y), bool)
        taker[self._scope] = self._taker
        columns = {"y": self._y.cast(pl.Float64), "value": out, "taker": taker}
        chosen = pl.when("taker").then("value").otherwise("y").alias(self._y.name)
        return pl.DataFrame(columns).select(chosen).to_series()


def categorical_terms(terms: Iterable[Any]) -> Iterator[Cat | Ord]:
    for term in terms:
        if isinstance(term, Cross):
            yield from categorical_terms([term.left, term.right])
        elif not isinstance(term, str):
            yield term


def _known(values: pl.DataFrame) -> pl.DataFrame:
    """The distinct rows in order, numbered."""
    codes = values.unique().sort(values.columns).with_row_index(_CODE)
    return codes.with_columns(pl.col(_CODE).cast(pl.Int64))


def _codes(values: pl.DataFrame, table: pl.DataFrame) -> np.ndarray:
    """The number of each row in ``table``, -1 when it is not there."""
    found = values.join(table, on=values.columns, how="left", maintain_order="left")
    return found.get_column(_CODE).fill_null(-1).to_numpy()


def _place(row: dict[str, Any]) -> str:
    return ", ".join(f"{c}={v}" for c, v in row.items() if c != _CODE)


def _predicted(x: np.ndarray, coef: np.ndarray, cell: np.ndarray) -> np.ndarray:
    return (x * coef[cell]).sum(axis=1)


def _drawn(w: np.ndarray, cell: np.ndarray, u: np.ndarray, taker_cell: np.ndarray) -> np.ndarray:
    """The position of the donor at the share ``u`` of the weight of the cell; -1 if it has none."""
    first = np.searchsorted(cell, taker_cell)
    end = np.searchsorted(cell, taker_cell, side="right")
    return _drawn_between(w, first, end, u)


def _drawn_between(w: np.ndarray, first: np.ndarray, end: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The position at the share ``u`` of the weight from ``first`` to ``end``, -1 without any."""
    w = np.maximum(w, 0.0)
    total = np.concatenate([[0.0], np.cumsum(w)])
    at = np.searchsorted(total[1:], total[first] + u * (total[end] - total[first]), side="right")
    weighted = np.maximum.accumulate(np.where(w > 0, np.arange(len(w)), -1))
    last = np.concatenate([[-1], weighted])[end]
    return np.where(last >= first, np.minimum(at, last), -1)


def _nearest(value: np.ndarray, wanted: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Where the ``k`` values closest to each wanted one start and end among the sorted ``value``.

    Values as close as the last of them are in too, so ties do not depend on the row order.
    """
    k = min(k, len(value))
    first, last = np.zeros(len(wanted), int), np.full(len(wanted), len(value) - k)
    while (first < last).any():
        mid = (first + last) // 2
        after = value[np.minimum(mid + k, len(value) - 1)]
        higher = (first < last) & (wanted - value[mid] > after - wanted)
        first, last = np.where(higher, mid + 1, first), np.where(higher, last, mid)
    reach = np.maximum(wanted - value[first], value[first + k - 1] - wanted)
    reach += 1e-12 * np.maximum(np.abs(wanted), np.abs(value).max())  # rounding
    start = np.searchsorted(value, wanted - reach)
    return start, np.searchsorted(value, wanted + reach, side="right")


def _ranked_draw(
    value: np.ndarray, w: np.ndarray, cell: np.ndarray, u: np.ndarray, taker_cell: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """An order of the donors by value within their cell, and each taker's position in it."""
    order = np.lexsort((value, cell))
    return order, _drawn(w[order], cell[order], u, taker_cell)
