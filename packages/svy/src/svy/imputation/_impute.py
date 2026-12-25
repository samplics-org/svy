# src/svy/imputation/_impute.py
"""The imputed values of one variable, under the sample's weights or a replicate's."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np
import polars as pl
import svy_rs as rs

from svy.core.imputed import DONOR_METHODS, IMPUTE, Imputed
from svy.core.terms import Cat, Cross, Ord
from svy.errors import Code, DataError


_CODE = "__svy_code__"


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
        self,
        record: Imputed,
        data: pl.DataFrame,
        y: pl.Series,
        weight: np.ndarray,
        *,
        scope: pl.Series | None = None,
        seed: int | None = None,
        bayesian_bootstrap: bool = False,
    ) -> None:
        self.record = record
        if scope is None:
            draw_col = data.get_column(str(record.draw))
            self._scope = np.flatnonzero(draw_col.is_not_null().to_numpy())
            explicit_draw: np.ndarray | None = (
                draw_col.gather(self._scope).cast(pl.Float64).to_numpy()
            )
        else:
            self._scope = np.flatnonzero(scope.to_numpy())
            explicit_draw = None

        self._taker = data.get_column(str(record.y_flag)).gather(self._scope).to_numpy()
        w = np.ascontiguousarray(weight[self._scope], dtype=np.float64)
        self._donor = ~self._taker & (w > 0)
        self._y = y

        self._from_donors = record.method in DONOR_METHODS
        # Categories have no mean to move, only donors to draw.
        self._numeric = y.dtype.is_numeric() or y.dtype == pl.Boolean
        observed = y.gather(self._scope)
        # Numeric non-donor methods sort directly by float value in Rust, skipping dense ranking.
        self._order = (
            np.zeros(len(observed), dtype=np.int64)
            if self._numeric and not self._from_donors
            else observed.rank("dense").fill_null(0).to_numpy().astype(np.int64, copy=False)
        )
        self._number = (
            observed.cast(pl.Float64).to_numpy() if self._numeric else np.zeros(len(observed))
        )

        inputs = data.select(record._inputs)[self._scope] if record._inputs else None
        self._levels: dict[str, pl.DataFrame] = {}
        self._cells: pl.DataFrame | None = None
        self._learn(inputs)
        x, cell = self._arranged_inputs(inputs)
        n_cells = 1 if self._cells is None else self._cells.height
        self._n_cells = n_cells
        self._w = w
        self._cell = cell
        self._init_kernel(
            x,
            cell,
            w,
            explicit_draw=explicit_draw,
            seed=seed,
            bayesian_bootstrap=bayesian_bootstrap,
        )

    def _init_kernel(
        self,
        x: np.ndarray,
        cell: np.ndarray,
        w: np.ndarray,
        *,
        explicit_draw: np.ndarray | None = None,
        seed: int | None = None,
        bayesian_bootstrap: bool = False,
    ) -> None:
        try:
            if seed is not None:
                kernel = rs.ImputerKernel.from_seed(
                    str(self.record.method),
                    bool(self.record.add_residual),
                    int(self.record.n_donors or 0),
                    self._numeric,
                    x,
                    self._number,
                    self._order,
                    cell,
                    self._n_cells,
                    self._taker,
                    w,
                    int(seed),
                    bayesian_bootstrap,
                )
            else:
                assert explicit_draw is not None
                kernel = rs.ImputerKernel(
                    str(self.record.method),
                    bool(self.record.add_residual),
                    int(self.record.n_donors or 0),
                    self._numeric,
                    x,
                    self._number,
                    self._order,
                    cell,
                    self._n_cells,
                    self._taker,
                    w,
                    explicit_draw,
                )
        except rs.KernelValueError as err:
            if getattr(err, "code", None) == "IMPUTATION_NO_DONORS" and hasattr(err, "cell"):
                raise self._undetermined(int(err.cell), int(err.takers)) from None
            raise

        self._kernel = kernel
        self._draw = kernel.draw
        self._rows = _Rows(x, kernel.donors, kernel.donor_cell, kernel.takers, kernel.taker_cell)
        self._basis, self._rank, self._coef = kernel.basis, kernel.rank, kernel.coef
        self._fitted = (kernel.z, kernel.residual)
        self._source, self._value, self._noise = kernel.source, kernel.value, kernel.noise
        self.column = self._completed(self._value, self._source, as_donors=self._from_donors)

    def __getstate__(self) -> dict[str, Any]:
        # Rebuild the Rust kernel from the raw inputs on unpickle instead of serializing it.
        state = {
            k: v
            for k, v in self.__dict__.items()
            if k
            not in (
                "_kernel",
                "_rows",
                "_basis",
                "_rank",
                "_coef",
                "_fitted",
                "_source",
                "_value",
                "_noise",
                "column",
            )
        }
        state["_x"] = self._rows.x
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        x = state.pop("_x")
        self.__dict__.update(state)
        self._init_kernel(x, self._cell, self._w, explicit_draw=self._draw)

    @classmethod
    def batch(
        cls,
        record: Imputed,
        data: pl.DataFrame,
        y: pl.Series,
        weight: np.ndarray,
        *,
        scope: pl.Series,
        n_imputations: int,
        seed: int,
    ) -> list[pl.Series]:
        """Run ``n_imputations`` Bayesian-bootstrap imputations in parallel on shared inputs."""
        inst = cls.__new__(cls)
        inst.record = record
        inst._scope = np.flatnonzero(scope.to_numpy())
        inst._taker = data.get_column(str(record.y_flag)).gather(inst._scope).to_numpy()
        w = np.ascontiguousarray(weight[inst._scope], dtype=np.float64)
        inst._donor = ~inst._taker & (w > 0)
        inst._y = y
        inst._from_donors = record.method in DONOR_METHODS
        inst._numeric = y.dtype.is_numeric() or y.dtype == pl.Boolean
        observed = y.gather(inst._scope)
        inst._order = (
            np.zeros(len(observed), dtype=np.int64)
            if inst._numeric and not inst._from_donors
            else observed.rank("dense").fill_null(0).to_numpy().astype(np.int64, copy=False)
        )
        inst._number = (
            observed.cast(pl.Float64).to_numpy() if inst._numeric else np.zeros(len(observed))
        )
        inputs = data.select(record._inputs)[inst._scope] if record._inputs else None
        inst._levels = {}
        inst._cells = None
        inst._learn(inputs)
        x, cell = inst._arranged_inputs(inputs)
        n_cells = 1 if inst._cells is None else inst._cells.height
        try:
            vals, src, as_donors = rs.impute_batch_rs(
                str(record.method),
                bool(record.add_residual),
                int(record.n_donors or 0),
                inst._numeric,
                x,
                inst._number,
                inst._order,
                cell,
                n_cells,
                inst._taker,
                w,
                n_imputations,
                int(seed),
            )
        except rs.KernelValueError as err:
            if getattr(err, "code", None) == "IMPUTATION_NO_DONORS" and hasattr(err, "cell"):
                raise inst._undetermined(int(err.cell), int(err.takers)) from None
            raise
        takers = np.flatnonzero(inst._taker & (cell >= 0))
        return inst._completed_batch(vals, src, takers, as_donors=as_donors)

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

    def _arranged_inputs(self, inputs: pl.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
        """The model's design matrix and integer cell codes (-1 for unseen cells or levels)."""
        n = len(self._scope)
        x, cell = (
            [] if self.record.method in ("ratio", "knn") else [np.ones(n)],
            np.zeros(n, np.int64),
        )
        if inputs is not None:
            if self._cells is not None:
                cell = _codes(inputs.select(self.record.cells), self._cells)
            codes = {v: _codes(inputs.select(v), t) for v, t in self._levels.items()}
            for code in codes.values():
                cell = np.where(code < 0, -1, cell)
            x += [c for term in self.record.x for c in self._columns(term, inputs, codes)]
        if not x:
            x = [np.zeros(n)]
        return np.ascontiguousarray(np.column_stack(x), dtype=np.float64), cell.astype(
            np.int64, copy=False
        )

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

    # ── Replicates and output columns ──────────────────────────────────────

    def draw_column(self, name: str) -> pl.Series:
        """Full-length draw column, null outside the rows in scope."""
        out = np.zeros(len(self._y), dtype=np.float64)
        out[self._scope] = self._draw
        in_scope = np.zeros(len(self._y), dtype=bool)
        in_scope[self._scope] = True
        return (
            pl.DataFrame({"draw": out, "keep": in_scope})
            .select(pl.when("keep").then("draw").alias(name))
            .to_series()
        )

    def replicate(
        self, weight: np.ndarray, data: pl.DataFrame | None = None, *, redraw: bool
    ) -> tuple[pl.Series, bool]:
        """The completed variable under ``weight``, and whether some rows lost their donors."""
        w = np.ascontiguousarray(weight[self._scope], dtype=np.float64)
        if data is not None:
            moved_x, moved_cell = self._arranged_inputs(
                data.select(self.record._inputs)[self._scope]
            )
            value, source, as_donors, lost = self._kernel.reimpute_one(
                w, redraw, moved_x, moved_cell
            )
        else:
            value, source, as_donors, lost = self._kernel.reimpute_one(w, redraw)
        return self._completed(value, source, as_donors=as_donors), lost

    def replicate_batch(
        self, weights_2d: np.ndarray, *, redraw: bool
    ) -> tuple[list[pl.Series], list[bool]]:
        """Completed variable under each row of ``weights_2d`` ``(n_reps, n_rows)`` in parallel."""
        w_scope = np.ascontiguousarray(weights_2d[:, self._scope], dtype=np.float64)
        vals, src, as_donors, lost = self._kernel.reimpute_batch(w_scope, redraw)
        return self._completed_batch(vals, src, self._rows.takers, as_donors=as_donors), lost

    def _completed_batch(
        self,
        vals: np.ndarray | None,
        src: np.ndarray | None,
        takers: np.ndarray,
        *,
        as_donors: bool,
    ) -> list[pl.Series]:
        """Materialize a batch of taker-only outputs into full-length Polars series."""
        taker_global = self._scope[takers]
        n_rows = len(self._y)
        if as_donors:
            assert src is not None
            base_idx = np.arange(n_rows, dtype=np.int64)
            out_cols: list[pl.Series] = []
            for r in range(src.shape[0]):
                at = base_idx.copy()
                at[taker_global] = self._scope[src[r]]
                out_cols.append(self._y.gather(at))
            return out_cols
        assert vals is not None
        y_f64 = self._y.cast(pl.Float64)
        taker_mask = np.zeros(n_rows, dtype=bool)
        taker_mask[taker_global] = True
        has_outer_nulls = bool((self._y.is_null().to_numpy() & ~taker_mask).any())
        if not has_outer_nulls:
            base = y_f64.to_numpy()
            out_cols = []
            for r in range(vals.shape[0]):
                arr = base.copy()
                arr[taker_global] = vals[r]
                out_cols.append(pl.Series(self._y.name, arr))
            return out_cols
        out_cols = []
        for r in range(vals.shape[0]):
            arr = np.zeros(n_rows, dtype=np.float64)
            arr[taker_global] = vals[r]
            out_cols.append(
                pl.DataFrame({"y": y_f64, "value": arr, "taker": taker_mask})
                .select(pl.when("taker").then("value").otherwise("y").alias(self._y.name))
                .to_series()
            )
        return out_cols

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
