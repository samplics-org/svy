# src/svy/estimation/_linearized.py
"""Taylor variance of estimates that use a variable svy imputed once."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np
import polars as pl
import svy_rs as rs

from svy.core.constants import key_col
from svy.core.data_prep import NULL_LEVEL, PreparedData, calib_kwargs, extract_where_cols
from svy.core.enumerations import PopParam
from svy.core.imputed import Imputed
from svy.core.types import WhereArg
from svy.errors import EstimationError
from svy.imputation._impute import Imputer
from svy.imputation._linearize import AT_ONCE, Members, Statistic
from svy.imputation._reimpute import Reimputation, needs_replication, weights
from svy.imputation._runs import names_in


if TYPE_CHECKING:
    from svy.core.sample import Sample
    from svy.estimation.base import Estimation


_READY, _KIND = "__svy_ready__", "__svy_kind__"


class Call(NamedTuple):
    """What the Taylor kernel was given for one variable or list of pairs."""

    prep: PreparedData
    df: pl.DataFrame
    fpc_col: str | None
    fpc_ssu_col: str | None
    singleton_method: str | None
    param: PopParam
    y: str
    x: str | None = None


def with_imputation(
    est: Estimation, result: pl.DataFrame, cov_flat: list[float] | None, *call
) -> tuple[pl.DataFrame, list[float] | None]:
    """The kernel's result, its variance including that of the values svy imputed."""
    if est._linearized is None:
        return result, cov_flat
    return est._linearized.variance(est, result, cov_flat, Call(*call))


class Linearized:
    """Adds to each score what the row moves in the values imputed from it."""

    def __init__(
        self, sample: Sample, view: Sample, used: Sequence[Imputed], *, by, where, caller: str
    ) -> None:
        self._caller = caller
        knn = [r for r in used if r.method == "knn"]
        if knn:
            raise self._refusal(knn, " by k-nearest-neighbour matching")
        imputed = {r.y for r in sample._imputation}
        chained = [r for r in used if imputed.intersection(r._inputs)]
        if chained:
            raise self._refusal(chained, " from another imputed variable")
        self._by: list[str] = [by] if isinstance(by, str) else list(by or ())
        self._where: WhereArg = where
        self._where_cols = extract_where_cols(where)
        self._domains = names_in(self._by) | set(self._where_cols)
        self._data = cast(pl.DataFrame, view._data)
        self._sample = view
        self._weight = weights(self._data, sample._design.wgt)
        again = Reimputation(sample, used, where=caller)
        self._imputers: dict[str, Imputer] = {i.record.y: i for i in again.imputers}
        for y in self._domains & self._imputers.keys():
            if not self._imputers[y]._from_donors:
                raise self._refusal(
                    [self._imputers[y].record], " from a model and defines a domain"
                )
            if y in self._where_cols:
                self._refuse_relative(self._imputers[y].record)

    def _refusal(self, records: Sequence[Imputed], reason: str) -> Exception:
        return needs_replication(records, where=self._caller, error=EstimationError, reason=reason)

    def variance(
        self, est: Estimation, result: pl.DataFrame, cov_flat: list[float] | None, call: Call
    ) -> tuple[pl.DataFrame, list[float] | None]:
        """``result`` and its covariance with the variance of the imputed values."""
        analyzed = {call.y, call.x, *_column(result, "y"), *_column(result, "x")}
        used = {y: imp for y, imp in self._imputers.items() if y in analyzed | self._domains}
        if not used or not result.height:
            return result, cov_flat
        prep, df = call.prep, call.df
        inside = np.ones(df.height, bool)
        if prep.domain_col is not None:
            inside = (df.get_column(prep.domain_col) == prep.domain_val).to_numpy()
        levels = list(dict.fromkeys(_column(result, prep.by_col))) if prep.by_col else [None]
        key = np.zeros(df.height, np.int64)
        if prep.by_col:
            key = _codes(df.get_column(prep.by_col), levels)
        group = np.where(inside, key, -1).astype(np.int64, copy=False)
        members = {
            y: self._members(y, analyzed, levels, group) for y in used.keys() & self._domains
        }

        what = "quantile" if call.param in (PopParam.QUANTILE, PopParam.MEDIAN) else "share"
        k = result.height
        fraction = _fraction(call)
        acc = rs.LinearizedVariance(
            df.height,
            k,
            np.ascontiguousarray(self._weight, dtype=np.float64),
            None if fraction is None else np.ascontiguousarray(fraction, dtype=np.float64),
        )
        for rows, names, stat in self._statistics(result, call, levels, group):
            rows_i = np.ascontiguousarray(rows, dtype=np.int64)
            y_f64 = None if stat.levels else np.ascontiguousarray(stat.y, dtype=np.float64)
            y_codes = np.ascontiguousarray(stat.y, dtype=np.int64) if stat.levels else None
            x_f64 = None if stat.x is None else np.ascontiguousarray(stat.x, dtype=np.float64)
            coef = np.ascontiguousarray(stat.coef, dtype=np.float64)
            stat_group = np.ascontiguousarray(stat.group, dtype=np.int64)
            acc.add_base_scores(
                rows_i, y_f64, y_codes, x_f64, coef, stat_group, group, stat.levels, stat.origin
            )
            for y, imputer in used.items():
                role_y = names.get("y") == y
                role_x = names.get("x") == y
                if not role_y and not role_x and y not in members:
                    continue
                if stat.levels and not imputer._from_donors:
                    raise self._refusal([imputer.record], f" from a model, and this is a {what}")
                scope = np.ascontiguousarray(imputer._scope, dtype=np.int64)
                if y not in members:
                    acc.add_donor_contribution(
                        imputer._kernel,
                        scope,
                        rows_i,
                        y_f64,
                        y_codes,
                        x_f64,
                        coef,
                        stat_group,
                        group,
                        role_y,
                        role_x,
                        stat.levels,
                        stat.origin,
                    )
                else:
                    cell_pairs = acc.begin_members(imputer._kernel, scope, rows_i, self._weight)
                    member_fn = members[y]
                    for cell_idx, (takers_rows, first_donor_rows) in enumerate(cell_pairs):
                        for some, number, groups in member_fn(takers_rows, first_donor_rows):
                            acc.add_members_block(
                                cell_idx,
                                y_f64,
                                y_codes,
                                x_f64,
                                coef,
                                stat_group,
                                role_y,
                                role_x,
                                np.ascontiguousarray(some, dtype=np.int64),
                                np.ascontiguousarray(number, dtype=np.int64),
                                np.ascontiguousarray(groups, dtype=np.int64),
                                stat.levels,
                                stat.origin,
                            )
                        acc.finish_members_cell(cell_idx)

        est_groups = _codes(result.get_column(prep.by_col), levels) if prep.by_col else None
        var_list, cov_list = acc.finalize(
            call.df,
            prep.weight_col,
            group,
            strata_col=prep.strata_col,
            psu_col=prep.psu_col,
            ssu_col=prep.ssu_col,
            fpc_col=call.fpc_col,
            fpc_ssu_col=call.fpc_ssu_col,
            singleton_method=call.singleton_method,
            scale_singletons=est._scale_singletons_active(),
            est_groups=est_groups,
            **calib_kwargs(est._sample, call.df),
        )
        var = np.array(var_list, dtype=np.float64)
        cov = np.array(cov_list, dtype=np.float64).reshape(k, k)
        undefined = np.isnan(result.get_column("est").to_numpy())
        var[undefined] = cov[undefined] = cov[:, undefined] = np.nan
        out = result.with_columns(
            pl.Series("var", var), pl.Series("se", np.sqrt(np.maximum(var, 0.0)))
        )
        return out, None if cov_flat is None else cov.ravel().tolist()

    # ── The statistics as scores ───────────────────────────────────────────

    def _statistics(
        self, result: pl.DataFrame, call: Call, levels: Sequence[str | None], group: np.ndarray
    ) -> Iterator[tuple[np.ndarray, dict[str, str | None], Statistic]]:
        """The rows of ``result`` with the names behind their y and x, and their scores."""
        est = result.get_column("est").to_numpy()
        at = (
            _codes(result.get_column(call.prep.by_col), levels)
            if call.prep.by_col
            else np.zeros(result.height, int)
        )
        w = np.where(group >= 0, self._weight, 0.0)
        g = np.maximum(group, 0)

        def total(value: np.ndarray | float) -> np.ndarray:
            return np.bincount(g, w * value, len(levels))[at]

        with np.errstate(divide="ignore", invalid="ignore"):
            if call.param in (PopParam.QUANTILE, PopParam.MEDIAN):
                yield from self._quantiles(call, est, at, group)
                return
            size = 1.0 / total(1.0)
            if "level" in result.columns:
                level = result.get_column("level")
                known = level.unique(maintain_order=True).to_list()
                codes = _codes(call.df.get_column(call.y), known)
                coef = (_codes(level, known)[:, None] == np.arange(len(known))).astype(float)
                if call.param != PopParam.TOTAL:
                    coef = (coef - est[:, None]) * size[:, None]
                stat = Statistic(codes, None, _finite(coef), at, levels=len(known))
                yield np.arange(result.height), {"y": call.y}, stat
                return
            if call.param not in (PopParam.CORR, PopParam.COV):
                yield self._linear(call, est, at, size, total)
                return
            pairs = result.select("y", "x")
            for y, x in pairs.unique(maintain_order=True).iter_rows():
                rows = np.flatnonzero((pairs["y"] == y) & (pairs["x"] == x))
                a, b = (call.df.get_column(c).to_numpy() for c in (y, x))
                origin = (_center(a, w), _center(b, w))
                n = np.bincount(g, w != 0, len(levels))[at]
                moments = (a - origin[0], b - origin[1])
                coef = _association(call.param, est, moments, total, n)[rows]
                stat = Statistic(a, b, _finite(coef), at[rows], origin=origin)
                yield rows, {"y": y, "x": x}, stat

    def _linear(self, call, est, at, size, total):
        """A mean, a total or a ratio."""
        y = call.df.get_column(call.y).to_numpy()
        zero, one = np.zeros_like(est), np.ones_like(est)
        if call.param == PopParam.RATIO:
            x = call.df.get_column(str(call.x)).to_numpy()
            per = 1.0 / total(x)
            coef, origin = np.column_stack([zero, per, -est * per, zero, zero, zero]), (0.0, 0.0)
        elif call.param == PopParam.TOTAL:
            x, coef, origin = None, np.column_stack([zero, one]), (0.0, 0.0)
        else:
            # Around the mean, so that a large one costs no precision.
            x, origin = None, (float(np.nanmean(est)) if np.isfinite(est).any() else 0.0, 0.0)
            coef = np.column_stack([(origin[0] - est) * size, size])
        stat = Statistic(y, x, _finite(coef), at, origin=origin)
        return np.arange(len(est)), {"y": call.y, "x": call.x}, stat

    def _quantiles(self, call: Call, est, at, group):
        """The shares at or below each quantile, one group at a time: each has its own cuts."""
        y = call.df.get_column(call.y).to_numpy()
        for g in np.unique(at):
            rows = np.flatnonzero((at == g) & np.isfinite(est))
            if not rows.size:
                continue
            cuts = np.unique(est[rows])
            codes = np.searchsorted(cuts, y)
            inside = group == g
            share = np.bincount(codes[inside], self._weight[inside], len(cuts) + 1)
            below = np.arange(len(cuts) + 1) <= np.searchsorted(cuts, est[rows])[:, None]
            coef = (below - below @ share[:, None] / share.sum()) / share.sum()
            stat = Statistic(codes, None, _finite(coef), at[rows], levels=len(cuts) + 1)
            yield rows, {"y": call.y}, stat

    # ── An imputed variable in by= or where= ───────────────────────────────

    def _members(
        self,
        y: str,
        analyzed: set[str | None],
        levels: Sequence[str | None],
        group: np.ndarray,
    ) -> Members:
        """The groups the takers would be in with the value of each donor."""
        others = [c for c in dict.fromkeys([*self._by, *self._where_cols]) if c != y]
        filtered = y in self._where_cols
        ready = group >= 0
        if filtered:
            # Out of the domain for its value, or for another missing one whatever its value?
            ready = _present(self._data, [c for c in {*analyzed, *self._by} if c and c != y])
        column = self._data.get_column(y)

        def code(pairs: pl.DataFrame) -> np.ndarray:
            keep = pairs.get_column(_READY).to_numpy()
            if filtered:
                keep = keep & self._chosen(pairs)
            if not self._by:
                return np.where(keep, 0, -1)
            keyed, _ = self._sample._create_concatenated_cols_from_lists(
                data=pairs,
                design=self._sample._design,
                by=tuple(self._by),
                null_token=NULL_LEVEL,
                categorical=False,
                include_design=False,
            )
            keys = cast(pl.DataFrame, keyed).get_column(key_col("by"))
            return np.where(keep, _codes(keys, levels), -1)

        def members(takers: np.ndarray, rows: np.ndarray) -> Iterator[tuple[np.ndarray, ...]]:
            kinds = self._data[takers].select(*others, pl.Series(_READY, ready[takers]))
            kinds = kinds.with_columns((pl.struct(pl.all()).rank("dense") - 1).alias(_KIND))
            number = kinds.get_column(_KIND).to_numpy().astype(np.int64)
            kinds = kinds.unique(_KIND).sort(_KIND)
            values = column.gather(rows).to_frame()
            step = max(1, AT_ONCE // len(rows))
            for a in range(0, kinds.height, step):
                some = np.flatnonzero((number >= a) & (number < a + step))
                pairs = kinds[a : a + step].join(values, how="cross", maintain_order="left_right")
                yield some, number[some] - a, code(pairs).reshape(-1, len(rows))

        return members

    def _chosen(self, data: pl.DataFrame, *, alone: bool = False) -> np.ndarray:
        """The rows that where= keeps, or would keep if each were the only one."""
        chosen = self._sample.estimation._compile_where_expr(self._where).fill_null(False)
        if alone:
            chosen = chosen.over(pl.int_range(pl.len()))
        return data.with_columns(chosen.alias(_READY)).get_column(_READY).to_numpy()

    def _refuse_relative(self, record: Imputed) -> None:
        """A row's place in the domain must not depend on the other rows: they are absent when
        :meth:`_members` tries the donors' values."""
        together, alone = (self._chosen(self._data, alone=a) for a in (False, True))
        if (together != alone).any():
            raise self._refusal([record], ", and where= compares it with other rows")


def _column(result: pl.DataFrame, name: str | None) -> list[str]:
    return result.get_column(name).to_list() if name in result.columns else []


def _codes(values: pl.Series, known: Sequence[str | None]) -> np.ndarray:
    """The place of each value among ``known``, as the kernels spell them; -1 when not there."""
    place = {v: i for i, v in enumerate(known) if v is not None}
    text = values.cast(pl.String)
    return text.replace_strict(place, default=-1, return_dtype=pl.Int64).fill_null(-1).to_numpy()


def _center(value: np.ndarray, weight: np.ndarray) -> float:
    return float(np.average(value, weights=weight)) if weight.any() else 0.0


def _finite(coef: np.ndarray) -> np.ndarray:
    """An undefined estimate has no scores."""
    return np.where(np.isfinite(coef).all(axis=1, keepdims=True), coef, 0.0)


def _association(param, est, moments, total, n) -> np.ndarray:
    """The coefficients of a covariance or a correlation on 1, y, x, xy, y² and x²."""
    y, x = moments
    size = total(1.0)
    my, mx = total(y) / size, total(x) / size
    none = np.zeros_like(est)
    if param == PopParam.COV:
        product = np.column_stack([-total(x * y) / size + my * mx, -mx, -my, none + 1, none, none])
        return product * (n / (n - 1) / size)[:, None]
    vy, vx = total(y * y) / size - my**2, total(x * x) / size - mx**2
    a, b, c = 1 / np.sqrt(vy * vx), est / (2 * vy), est / (2 * vx)
    constant = a * my * mx - b * my**2 - c * mx**2
    coef = [constant, 2 * b * my - a * mx, 2 * c * mx - a * my, a, -b, -c]
    return np.column_stack(coef) / size[:, None]


def _present(data: pl.DataFrame, columns: Iterable[str]) -> np.ndarray:
    """The rows without a missing value in ``columns``."""
    out = np.ones(data.height, bool)
    for c in data.select(columns).iter_columns():
        out &= c.is_not_null().to_numpy()
        if c.dtype.is_float():
            out &= c.is_finite().fill_null(False).to_numpy()
    return out


def _fraction(call: Call) -> np.ndarray | None:
    """The share of the variance between rows that the finite population correction removes."""
    if call.fpc_col is None or (call.prep.ssu_col and call.fpc_ssu_col is None):
        return None
    out = 1.0 - call.df.get_column(call.fpc_col).to_numpy()
    if call.fpc_ssu_col is not None:
        out = out * (1.0 - call.df.get_column(call.fpc_ssu_col).to_numpy())
    return out if out.any() else None
