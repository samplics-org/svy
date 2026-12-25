# src/svy/estimation/_imputed.py
"""Estimates that use an imputed variable.

* Declared with several imputations: run once per imputation, combined with Rubin's rules.
* Imputed by svy: imputed again under each replicate weight.
"""

from __future__ import annotations

import copy
import functools
import inspect

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Callable, TypeVar, cast

import msgspec
import numpy as np

from svy.core.data_prep import extract_where_cols
from svy.core.design import Design
from svy.core.enumerations import PopParam
from svy.core.imputed import Imputed
from svy.core.repwgts import RepWgts
from svy.core.result_list import ResultList
from svy.core.variance_method import normalize_variance_method
from svy.errors import Code, EstimationError, EstimationWarning
from svy.errors._findings import merge_findings
from svy.estimation.association import _fisher_ci
from svy.estimation.estimate import Estimate, ParamEst, as_df, row_order
from svy.imputation._reimpute import Reimputation
from svy.imputation._rubin import pool, pooled_df
from svy.imputation._runs import (
    Held,
    absent_domain,
    check_counts,
    listed,
    names_in,
    under_version,
    views,
)


if TYPE_CHECKING:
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
        given = {k: listed(v) for k, v in given.items() if k != "self"}
        measured = names_in([given.get(k) for k in ("y", "x", "cols")])
        domains = names_in(given.get("by")) | set(extract_where_cols(given.get("where")))
        used = [r for r in records if r.y in measured | domains]
        if not used:
            return fn(self, **given)
        where = f"Sample.estimation.{fn.__name__}"
        if given.get("deff") is not None:
            raise _no_deff(used, where)
        check_counts(used, where=where)
        if used[0]._repeatable:
            return _reimputed(self, fn, given, used, domains=domains, where=where)
        return _estimate(self, fn, given, used, all_rows=any(r.y in domains for r in used))

    return wrapper  # type: ignore[return-value]


def _no_deff(used: Sequence[Imputed], where: str) -> EstimationError:
    return EstimationError.ValueError(
        title="Design effect undefined for imputed variables",
        detail=f"{', '.join(repr(r.y) for r in used)} is imputed; the variance then includes the "
        "imputation, which no simple random sample reference does.",
        code=Code.IMPUTATION_DEFF_UNDEFINED,
        where=where,
        param="deff",
        hint=f"Leave deff out, or ask for it on a completed column, e.g. {used[0].y_imputed[0]!r}.",
    )


def _estimate(
    est: Estimation,
    fn: Callable[..., Any],
    given: dict[str, Any],
    used: Sequence[Imputed],
    *,
    all_rows: bool,
) -> Estimate | ResultList[Estimate]:
    sample = est._sample
    held = Held()
    runs = [fn(view.estimation, **given) for view in views(sample, used, held)]
    names = {r.y for r in used}
    for w in held:
        # A proportion at 0 or 1 in one imputation is not one in the combined estimate.
        if w.code != Code.PROP_CI_BOUNDARY or not (all_rows or w.var in names):
            sample.warn(w)

    def combined(members: Sequence[Estimate]) -> Estimate:
        first = members[0]
        under_version((f for m in members for f in m.findings), sample._data_version)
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
    return absent_domain(domain, i, where=where)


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
    df, fmi = pooled_df(np.diag(pooled.within), np.diag(pooled.between), len(members), complete_df)
    _fill(est, out, rows, pooled.est, pooled.total, df, n)
    out.estimates = [msgspec.structs.replace(p, fmi=float(f)) for p, f in zip(out.estimates, fmi)]
    out._pooled = pooled
    dfs = [m.design_df for m in members if m.design_df is not None]
    out.design_df = min(dfs) if dfs else None
    out.domains = list(
        dict.fromkeys(
            p.by_level[0] if len(p.by_level) == 1 else p.by_level for p in rows if p.by_level
        )
    )
    return out


def _fill(
    est: Estimation,
    out: Estimate,
    rows: Sequence[ParamEst],
    theta: np.ndarray,
    cov: np.ndarray,
    df: np.ndarray,
    n: Sequence[int | None],
) -> None:
    """Give ``out`` these rows, with the variance in ``cov`` and all that follows from it."""
    se = np.sqrt(np.diag(cov))
    lci, uci = _intervals(est, out, theta, se, df, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(theta != 0, se / theta, np.inf)
    out.estimates = [
        msgspec.structs.replace(
            p,
            est=float(theta[j]),
            se=float(se[j]),
            cv=float(cv[j]),
            lci=float(lci[j]),
            uci=float(uci[j]),
            df=None if np.isnan(df[j]) else as_df(df[j]),
            n=n[j],
        )
        for j, p in enumerate(rows)
    ]
    # A quantile's covariance is on the scale of its distribution function, so
    # between rows only the variances combine.
    joint = out._cov_filled and out.param not in (PopParam.QUANTILE, PopParam.MEDIAN)
    out.covariance = cov if joint else np.diag(np.diag(cov))
    if out.param == PopParam.PROP:
        out.findings += est._prop_ci_boundary_findings(out.estimates, cast(str, out.ci_method))


# ── Imputed by svy ─────────────────────────────────────────────────────────


def _reimputed(
    est: Estimation,
    fn: Callable[..., Any],
    given: dict[str, Any],
    used: Sequence[Imputed],
    *,
    domains: set[str],
    where: str,
) -> Estimate | ResultList[Estimate]:
    """The ordinary replicate estimate, its variance from imputing again in each replicate."""
    sample = est._sample
    if normalize_variance_method(given.get("method", "taylor")) == "taylor":
        raise _needs_replication(used, where)
    held = Held()
    (view,) = views(sample, used, held)
    full = fn(view.estimation, **given)
    names = {r.y for r in used}
    all_rows = bool(names & domains)
    for w in held:
        # The interval it speaks of is replaced below.
        if w.code != Code.PROP_CI_BOUNDARY or not (all_rows or w.var in names):
            sample.warn(w)

    reimputation = Reimputation(sample, used, where=where)
    rep = cast(RepWgts, sample._design.rep_wgts)
    if not rep._redraws:
        _check_moves(fn.__name__, given, used, reimputation.records, domains, where)
    several = isinstance(full, ResultList)
    members = list(full) if several else [full]
    theta = [np.empty((rep.n_reps, len(m.estimates))) for m in members]
    short: dict[str, int] = {}
    given = {**given, "method": "taylor"}
    data = view._data
    for g, column in enumerate(sample.rep_columns):
        values, lost = reimputation.under(column, redraw=rep._redraws)
        for y in lost:
            short[y] = short.get(y, 0) + 1
        run = copy.copy(view)
        run._warnings = Held()
        run._design = Design(wgt=column)
        run._internal_design = dict.fromkeys(view._internal_design)
        run._data = data.with_columns(v for v in values if v.name in names)
        result = fn(run.estimation, **given)
        for t, m, r in zip(theta, members, result if several else [result], strict=True):
            t[g] = _at_rows(m, r)
    for y, count in short.items():
        sample.warn(_donors_lost(y, count, rep.n_reps, where))

    def with_imputation(m: Estimate, t: np.ndarray) -> Estimate:
        m.metadata = sample._metadata
        under_version(m.findings, sample._data_version)
        if not (all_rows or any(p.y in names or p.x in names for p in m.estimates)):
            return m
        m.variance = f"{m.variance} + imputation"
        m.findings = [f for f in m.findings if f.code != Code.PROP_CI_BOUNDARY]
        est_ = np.array([p.est for p in m.estimates])
        center = est_ if rep.variance_center == "estimate" else t.mean(axis=0)
        cov = (t - center).T @ (np.array(rep.coefficients())[:, None] * (t - center))
        df = np.array([np.nan if p.df is None else p.df for p in m.estimates])
        _fill(est, m, m.estimates, est_, cov, df, [p.n for p in m.estimates])
        return m

    out = [with_imputation(m, t) for m, t in zip(members, theta)]
    return ResultList(out) if several else out[0]


def _at_rows(full: Estimate, replicate: Estimate) -> np.ndarray:
    """The replicate's estimates on the rows of ``full``."""
    found = {_row_id(p): p for p in replicate.estimates}
    # A level nobody has in this replicate still has a total and a share, zero.
    levels = {p.by_level for p in replicate.estimates}
    is_total = full.param == PopParam.TOTAL
    is_share = full.param == PopParam.PROP
    out = np.full(len(full.estimates), np.nan)
    for j, p in enumerate(full.estimates):
        r = found.get(_row_id(p))
        if r is None:
            out[j] = 0.0 if is_total or (is_share and p.by_level in levels) else np.nan
        elif full.param == PopParam.COV and p.n and r.n and min(p.n, r.n) > 1:
            # Its n / (n - 1) is the full sample's in every replicate, as in R.
            out[j] = r.est * (1 - 1 / r.n) / (1 - 1 / p.n)
        else:
            out[j] = r.est
    return out


def _needs_replication(used: Sequence[Imputed], where: str) -> EstimationError:
    names = ", ".join(repr(r.y) for r in used)
    return EstimationError.ValueError(
        title="Imputed variables need replicate weights",
        detail=f"{names} was imputed by svy. The variance then comes from imputing again under "
        "each replicate weight, which method='taylor' does not do.",
        code=Code.IMPUTATION_NEEDS_REPLICATION,
        where=where,
        param="method",
        hint='Pass method="replication"; sample.weighting.create_bs_wgts() makes replicate '
        "weights. Or call impute() with n_imputations=5, which needs none. To take the imputed "
        f"values as observed, name {used[0].y_imputed[0]!r}: the standard errors are then too "
        "small.",
    )


def _check_moves(
    name: str,
    given: dict[str, Any],
    used: Sequence[Imputed],
    chain: Sequence[Imputed],
    domains: set[str],
    where: str,
) -> None:
    """With a jackknife, a random imputation can only move with its expected value."""
    drawn = [r for r in chain if r._stochastic]
    names = {r.y for r in used}
    linear = name in ("mean", "total", "ratio") and not given.get("as_factor")
    behind = {c for r in chain for c in r._inputs}
    bad = [r.y for r in drawn if not linear or r.y in domains | behind or r.y not in names]
    if bad:
        raise EstimationError.not_applicable(
            where=where,
            method=name,
            reason=f"{', '.join(map(repr, bad))} was imputed at random; with jackknife weights "
            "its imputation is only accounted for in a mean, a total or a ratio of it, not as a "
            "domain, a category or a quantile",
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
