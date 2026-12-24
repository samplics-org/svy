# src/svy/estimation/_imputed.py
"""Estimates that use an imputed variable: run once per imputation, combined with Rubin's rules."""

from __future__ import annotations

import copy
import functools
import inspect

from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, Callable, TypeVar, cast

import msgspec
import numpy as np
import polars as pl

from svy.core.data_prep import extract_where_cols
from svy.core.enumerations import PopParam
from svy.core.imputed import Imputed, check_records
from svy.core.result_list import ResultList
from svy.errors import Code, EstimationError
from svy.errors._findings import SvyWarning, WarningStore, merge_findings
from svy.estimation.association import _fisher_ci
from svy.estimation.estimate import Estimate, ParamEst, as_df, row_order
from svy.imputation._rubin import pool, pooled_df


if TYPE_CHECKING:
    from svy.core.sample import Sample
    from svy.estimation.base import Estimation

_F = TypeVar("_F", bound=Callable[..., Any])


def accounts_for_imputation(fn: _F) -> _F:
    """Run the estimator on each imputation when its call names an imputed variable."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(self: Estimation, *args: Any, **kwargs: Any) -> Any:
        records = self._sample._imputation
        if not records:
            return fn(self, *args, **kwargs)
        given = signature.bind(self, *args, **kwargs).arguments
        given = {k: _listed(v) for k, v in given.items() if k != "self"}
        measured = _names_in([given.get(k) for k in ("y", "x", "cols")])
        domains = _names_in(given.get("by")) | set(extract_where_cols(given.get("where")))
        used = [r for r in records if r.y in measured | domains]
        if not used:
            return fn(self, **given)
        where = f"Sample.estimation.{fn.__name__}"
        if given.get("deff") is not None:
            raise _no_deff(used, where)
        _check_counts(used, where)
        return _estimate(self, fn, given, used, all_rows=any(r.y in domains for r in used))

    return wrapper  # type: ignore[return-value]


def _listed(value: Any) -> Any:
    # The names are read here and again by the estimator, so an iterator is kept.
    return list(value) if isinstance(value, Iterator) else value


def _names_in(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, Iterable):
        return set().union(*map(_names_in, value))
    return set()


def _no_deff(used: Sequence[Imputed], where: str) -> EstimationError:
    return EstimationError.ValueError(
        title="Design effect undefined for imputed variables",
        detail=f"{', '.join(repr(r.y) for r in used)} has several imputations; the variance then "
        "includes the imputation, which no simple random sample reference does.",
        code=Code.IMPUTATION_DEFF_UNDEFINED,
        where=where,
        param="deff",
        hint=f"Leave deff out, or ask for it on one imputation, e.g. {used[0].y_imputed[0]!r}.",
    )


def _check_counts(used: Sequence[Imputed], where: str) -> None:
    if len({len(r.y_imputed) for r in used}) > 1:
        shown = ", ".join(f"{r.y!r} has {len(r.y_imputed)}" for r in used)
        raise EstimationError.ValueError(
            title="Different numbers of imputations",
            detail=f"Variables used together are matched imputation by imputation, but {shown}.",
            code=Code.IMPUTATION_COUNT_MISMATCH,
            where=where,
            hint="Declare as many columns for each.",
        )


class _Held(WarningStore):
    """Holds back what the runs find, to report it once instead of once per imputation."""

    __slots__ = ()

    def add(self, w: SvyWarning) -> bool:
        super().add(w)
        return False


def _views(sample: Sample, used: Sequence[Imputed], held: _Held) -> Iterator[Sample]:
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


def _estimate(
    est: Estimation,
    fn: Callable[..., Any],
    given: dict[str, Any],
    used: Sequence[Imputed],
    *,
    all_rows: bool,
) -> Estimate | ResultList[Estimate]:
    sample = est._sample
    held = _Held()
    runs = [fn(view.estimation, **given) for view in _views(sample, used, held)]
    names = {r.y for r in used}
    for w in held:
        # A proportion at 0 or 1 in one imputation is not one in the combined estimate.
        if w.code != Code.PROP_CI_BOUNDARY or not (all_rows or w.var in names):
            sample.warn(w)

    def combined(members: Sequence[Estimate]) -> Estimate:
        first = members[0]
        for f in (f for m in members for f in m.findings):
            # The runs saw different data; under the sample's version, repeats are one finding.
            f.state = sample._data_version
        if all_rows or any(p.y in names or p.x in names for p in first.estimates):
            return _combine(est, members, where=f"Sample.estimation.{fn.__name__}")
        first.metadata = sample._metadata
        return first

    if isinstance(runs[0], ResultList):
        return ResultList(combined(members) for members in zip(*runs, strict=True))
    return combined(runs)


def _row_id(p: ParamEst) -> tuple[Any, ...]:
    return (p.by_level, p.y, p.x, p.p, p.y_level)


def _aligned(
    members: Sequence[Estimate], *, where: str
) -> tuple[list[ParamEst], np.ndarray, np.ndarray, np.ndarray, list[int | None]]:
    """The rows of every imputation, and their estimates, covariances, df and counts."""
    first = members[0]
    rows = {_row_id(p): p for m in members for p in m.estimates}
    ids = list(rows)
    m, k = len(members), len(ids)
    est, cov, df = np.zeros((m, k)), np.zeros((m, k, k)), np.zeros((m, k))
    counts: list[list[int]] = [[] for _ in ids]
    categorical = first.param == PopParam.PROP or first.as_factor
    is_total = first.param == PopParam.TOTAL
    for i, member in enumerate(members):
        at = {_row_id(p): j for j, p in enumerate(member.estimates)}
        domain = {p.by_level: p for p in member.estimates}
        for j, row_id in enumerate(ids):
            level = row_id[0]
            p = member.estimates[at[row_id]] if row_id in at else domain.get(level)
            empty = p is None or (p.n == 0 and any(_n_of(o, level) for o in members))
            # An empty domain has a total, zero, but no mean, share or quantile.
            if (empty and not is_total) or (p and row_id not in at and not categorical):
                raise _absent_domain(first, level, i, where)
            est[i, j] = p.est if p and row_id in at else 0.0
            df[i, j] = 0.0 if p is None else np.nan if p.df is None else p.df
            if p is None:
                counts[j].append(0)
            elif p.n is not None:
                counts[j].append(p.n)
        order = [ids.index(_row_id(p)) for p in member.estimates]
        block = np.array(member.covariance, dtype=float)
        np.fill_diagonal(block, [p.se**2 for p in member.estimates])
        cov[i][np.ix_(order, order)] = block
    n = [min(c) if c else None for c in counts]
    return list(rows.values()), est, cov, df.min(axis=0), n


def _n_of(member: Estimate, level: tuple[Any, ...] | None) -> int:
    return max((p.n or 0 for p in member.estimates if p.by_level == level), default=0)


def _absent_domain(
    first: Estimate, level: tuple[Any, ...] | None, i: int, where: str
) -> EstimationError:
    by = next((p.by for p in first.estimates if p.by), None) or ()
    domain = ", ".join(f"{c}={v}" for c, v in zip(by, level or ())) or "the where= domain"
    return EstimationError.ValueError(
        title="Domain absent from an imputation",
        detail=f"No record is in {domain} in imputation {i + 1}, so there is nothing to combine.",
        code=Code.IMPUTATION_DOMAIN_ABSENT,
        where=where,
        hint="Group the levels of the imputed variable, so that each domain has records in "
        "every imputation.",
    )


def _combine(est: Estimation, members: Sequence[Estimate], *, where: str) -> Estimate:
    first = members[0]
    out = copy.copy(first)
    out.variance = f"{first.variance} + MI"
    if first.ci_method == "woodruff":
        out.ci_method = "wald"
    # A finding on an interval of one imputation says nothing of the combined one.
    found = [f for m in members for f in m.findings if f.code != Code.PROP_CI_BOUNDARY]
    out.findings = list(merge_findings((), found))
    if not first.estimates:
        return out

    rows, theta, cov, complete_df, n = _aligned(members, where=where)
    order = row_order(
        rows, param=first.param, as_factor=first.as_factor, orders=first.level_orders
    )
    rows, n = [rows[j] for j in order], [n[j] for j in order]
    complete_df = complete_df[order]
    pooled = pool(theta[:, order], cov[:, order][:, :, order])
    total = pooled.total
    df, fmi = pooled_df(np.diag(pooled.within), np.diag(pooled.between), len(members), complete_df)
    se = np.sqrt(np.diag(total))
    lci, uci = _intervals(est, out, pooled.est, se, df, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(pooled.est != 0, se / pooled.est, np.inf)
    out.estimates = [
        msgspec.structs.replace(
            p,
            est=float(pooled.est[j]),
            se=float(se[j]),
            cv=float(cv[j]),
            lci=float(lci[j]),
            uci=float(uci[j]),
            df=None if np.isnan(df[j]) else as_df(df[j]),
            n=n[j],
            fmi=float(fmi[j]),
        )
        for j, p in enumerate(rows)
    ]
    # A quantile's covariance is on the scale of its distribution function, so
    # between rows only the variances combine.
    joint = first._cov_filled and first.param not in (PopParam.QUANTILE, PopParam.MEDIAN)
    out.covariance = total if joint else np.diag(np.diag(total))
    out._pooled = pooled
    dfs = [m.design_df for m in members if m.design_df is not None]
    out.design_df = min(dfs) if dfs else None
    out.domains = list(
        dict.fromkeys(
            p.by_level[0] if len(p.by_level) == 1 else p.by_level for p in rows if p.by_level
        )
    )
    if out.param == PopParam.PROP:
        out.findings += est._prop_ci_boundary_findings(out.estimates, cast(str, out.ci_method))
    return out


def _intervals(
    est: Estimation,
    result: Estimate,
    theta: np.ndarray,
    se: np.ndarray,
    df: np.ndarray,
    n: Sequence[int | None],
) -> tuple[np.ndarray, np.ndarray]:
    if result.param == PopParam.PROP:
        method = cast(str, result.ci_method)
        limits = [
            est._compute_prop_ci(p, s, result.alpha, d, k or 0, method)
            for p, s, d, k in zip(theta, se, df, n)
        ]
        lci, uci = np.array(limits).T
        return lci, uci
    t_crit = est._t_crit_arr(result.alpha, df)
    if result.ci_method == "fisher":
        return _fisher_ci(theta, se, t_crit)
    return theta - t_crit * se, theta + t_crit * se
