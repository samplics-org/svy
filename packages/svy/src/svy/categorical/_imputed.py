# src/svy/categorical/_imputed.py
"""Tables and tests of an imputed variable: run once per imputation, combined with Rubin's rules.

One imputation by svy is accounted for in ``_reimputed`` instead.
"""

from __future__ import annotations

import functools
import inspect
import math

from collections.abc import Callable, Hashable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar, cast

import msgspec
import numpy as np
import polars as pl

from svy.categorical.ranktest import RankTest, RankTestRow
from svy.categorical.table import CellEst, Table, TableStats, _levels_by_text
from svy.categorical.ttest import TTest
from svy.core.containers import ChiSquare, FDist
from svy.core.data_prep import extract_where_cols
from svy.core.types import Category
from svy.errors import Code
from svy.errors._findings import merge_findings
from svy.imputation._rubin import joint_wald, pool, pool_rows, pooled_df
from svy.imputation._runs import (
    Held,
    absent_domain,
    check_counts,
    differs,
    listed,
    names_in,
    under_version,
    views,
)


try:
    from svy_rs import _internal as rs
except ImportError:
    import svy_rs as rs


if TYPE_CHECKING:
    from svy.categorical.base import Categorical
    from svy.core.sample import Sample

_F = TypeVar("_F", bound=Callable[..., Any])
_Row = TypeVar("_Row")

#: What a run raises when its imputation leaves the domain or a group empty.
_EMPTY = (Code.TEST_GROUP_COUNT, Code.ZERO_WEIGHT, Code.METHOD_NOT_APPLICABLE)


def accounts_for_imputation(fn: _F) -> _F:
    """Run the analysis on each imputation when its call names an imputed variable."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(self: Categorical, *args: Any, **kwargs: Any) -> Any:
        records = self._sample._imputation
        if not records:
            return fn(self, *args, **kwargs)
        given = signature.bind(self, *args, **kwargs).arguments
        given = {k: listed(v) for k, v in given.items() if k != "self"}
        named = [given.get(k) for k in ("row", "col", "y", "y_pair", "group", "by")]
        names = names_in(named) | set(extract_where_cols(given.get("where")))
        used = [r for r in records if r.y in names]
        if not used:
            return fn(self, **given)
        where = f"Sample.categorical.{fn.__name__}"
        check_counts(used, where=where)
        if fn.__name__ == "tabulate":
            return _tabulate(self, fn, given, used, where=where)
        return _run(self._sample, fn, given, used, where)

    return wrapper  # type: ignore[return-value]


def _run(
    sample: Sample, fn: Callable[..., Any], given: dict[str, Any], used: Sequence[Any], where: str
) -> Any:
    from svy.categorical._reimputed import reimputed

    if used[0]._repeatable:
        return reimputed(sample, fn, given, used, where)
    held = Held()
    runs = _each(sample, fn, given, used, held, where=where)
    findings = _findings(sample, held, runs)
    if fn.__name__ == "tabulate":
        return _table(sample, runs, given, findings)
    combine = _ttest if fn.__name__ == "ttest" else _ranktest
    return msgspec.structs.replace(combine(runs, where=where), findings=findings)


def _each_batched(
    sample: Sample,
    fn: Callable[..., Any],
    given: dict[str, Any],
    used: Sequence[Any],
    held: Held,
) -> list[tuple[Any, Any]] | None:
    """Run all M categorical imputations in one parallel Rust batch call when eligible."""
    name = fn.__name__
    if name not in ("tabulate", "ttest", "ranktest") or given.get("drop_nulls"):
        return None
    by_name = {r.y: r for r in used}
    imp_names = set(by_name)
    if set(extract_where_cols(given.get("where"))) & imp_names:
        return None
    if names_in(given.get("by")) & imp_names:
        return None
    if name == "ttest" and given.get("y_pair") is not None:
        return None
    if name == "ranktest" and given.get("score_fn") is not None:
        return None

    all_imp_cols = [c for r in used for c in r.y_imputed]
    if any(sample._data.get_column(c).null_count() > 0 for c in all_imp_cols):
        return None

    from svy.categorical.base import Categorical

    view = next(views(sample, used, held))
    cat = Categorical(view)
    if name == "tabulate":
        return cat._tabulate_batch(used=used, **given)
    if name == "ttest":
        return cat._ttest_batch(used=used, **given)
    return cat._ranktest_batch(used=used, **given)


def _each(
    sample: Sample,
    fn: Callable[..., Any],
    given: dict[str, Any],
    used: Sequence[Any],
    held: Held,
    *,
    where: str,
) -> list[tuple[Any, Any]]:
    """Each imputation's result, with the kernel's frames behind it (None when it keeps none)."""
    from svy.categorical.base import Categorical

    batched = _each_batched(sample, fn, given, used, held)
    if batched is not None:
        return batched

    runs, empty = [], {}
    for i, view in enumerate(views(sample, used, held)):
        cat = Categorical(view)
        kept = cat._kept = []
        try:
            result = fn(cat, **given)
        except Exception as e:
            if getattr(e, "code", None) not in _EMPTY:
                raise
            empty[i] = e
        else:
            runs.append((result, kept[0] if kept else None))
    if empty:
        i, e = next(iter(empty.items()))
        if not runs:
            raise e
        raise differs(i, getattr(e, "detail", None) or f"{e}.", where=where) from e
    return runs


def _findings(sample: Sample, held: Held, runs: Sequence[tuple[Any, Any]]) -> tuple[Any, ...]:
    for w in held:
        sample.warn(w)
    found = under_version((f for r, _ in runs for f in r.findings), sample._data_version)
    return merge_findings((), found)


def _aligned(
    per_run: Sequence[Sequence[_Row]],
    key: Callable[[_Row], Hashable],
    name: Callable[[_Row], str],
    *,
    where: str,
) -> list[tuple[_Row, ...]]:
    """Each row in every imputation; one an imputation lacks raises."""
    runs = [{key(row): row for row in rows} for rows in per_run]
    rows = {k: row for run in reversed(runs) for k, row in run.items()}
    for k, row in rows.items():
        for i, run in enumerate(runs):
            if k not in run:
                raise absent_domain(name(row), i, where=where)
    return [tuple(run[k] for run in runs) for k in runs[0]]


def _domain(by: Sequence[str] | None, level: Sequence[Any] | None, *more: str) -> str:
    return ", ".join([*(f"{c}={v}" for c, v in zip(by or (), level or ())), *more])


def _t_numbers(
    diff: float,
    se: float,
    df: float,
    fmi: float | None,
    *,
    null: float = 0.0,
    alpha: float,
    alternative: str,
) -> dict[str, float | None]:
    """The numbers of a test row from a difference and its standard error."""
    from scipy import stats

    from svy.categorical.base import _p_value

    t = (diff - null) / se if se > 0 else math.nan
    half = float(stats.t.ppf(1 - alpha / 2, df)) * se
    p = _p_value(t, df, float(2 * stats.t.sf(abs(t), df)), alternative)
    out = {"diff": diff, "se": se, "lci": diff - half, "uci": diff + half}
    return out | {"t": t, "df": df, "p_value": p, "fmi": fmi}


def _pool(
    rows: Sequence[Sequence[Any]], field: str, df: np.ndarray
) -> list[tuple[float, float, float, float]]:
    """Each row's estimate, SE, df and FMI over the imputations; ``df`` are the complete-data ones."""
    est, se = (np.array([[getattr(r, f) for r in row] for row in rows]).T for f in (field, "se"))
    return [tuple(map(float, v)) for v in zip(*pool_rows(est, se, df))]  # type: ignore[misc]


def _ttest(runs: Sequence[tuple[TTest, Any]], *, where: str) -> TTest:
    from scipy import stats

    results = [r for r, _ in runs]
    first = results[0]
    group = None if first.groups is None else first.groups.var

    def name(e: Any) -> str:
        more = [] if group is None else [f"{group}={e.group_level}"]
        return _domain(first.by, e.by_level, *more) or "the where= domain"

    means = _aligned(
        [r.estimates for r in results], lambda e: (e.by_level, e.group_level), name, where=where
    )
    for row in means:
        sizes = [e.n for e in row]
        if 0 in sizes and any(sizes):
            raise absent_domain(name(row[0]), sizes.index(0), where=where)
    tests = _aligned([r.tests for r in results], lambda t: t.by_level, name, where=where)
    df = np.array([min(t.df for t in row) for row in tests])
    null = 0.0 if first.groups is None else float(first.mean_h0)
    settings: dict[str, Any] = {"alpha": first.alpha, "alternative": first.alternative}
    df_of = {row[0].by_level: d for row, d in zip(tests, df)}
    estimates = []
    mean_df = np.array([df_of[row[0].by_level] for row in means])
    for row, (est, se, nu, fmi) in zip(means, _pool(means, "est", mean_df)):
        half = float(stats.t.ppf(1 - first.alpha / 2, nu)) * se
        estimates.append(
            msgspec.structs.replace(
                row[0],
                est=est,
                se=se,
                cv=abs(se / est) if est != 0 else math.nan,
                lci=est - half,
                uci=est + half,
                n=min((e.n for e in row if e.n is not None), default=None),
                fmi=fmi,
            )
        )
    return msgspec.structs.replace(
        first,
        variance=f"{first.variance} + MI",
        estimates=estimates,
        tests=[
            msgspec.structs.replace(row[0], **_t_numbers(*numbers, null=null, **settings))
            for row, numbers in zip(tests, _pool(tests, "diff", df))
        ],
    )


def _ranktest(runs: Sequence[tuple[RankTest, pl.DataFrame | None]], *, where: str) -> RankTest:
    first = runs[0][0]
    per_run = []
    for result, frame in runs:
        effects = [None] * len(result.tests) if frame is None else frame["beta", "cov"].rows()
        per_run.append(list(zip(result.tests, effects)))
    aligned = _aligned(
        per_run,
        lambda row: row[0].by_level,
        lambda row: _domain(first.by, row[0].by_level),
        where=where,
    )
    return msgspec.structs.replace(
        first,
        variance=f"{first.variance} + MI",
        tests=[_rank_row(first, row, where=where) for row in aligned],
    )


def _rank_row(
    first: RankTest, row: Sequence[tuple[RankTestRow, Any]], *, where: str
) -> RankTestRow:
    from scipy import stats

    tests, effects = zip(*row)
    test = tests[0]
    for level in dict.fromkeys(v for t in tests for v in t.levels):
        for i, t in enumerate(tests):
            if level not in t.levels:
                domain = _domain(first.by, t.by_level, f"{first.group}={level}")
                raise absent_domain(domain, i, where=where)
    two = test._two_sample
    empty = [t.diff is None or math.isnan(t.diff) if two else not e[0] for t, e in row]
    if all(empty):
        return test
    if any(empty):
        domain = _domain(first.by, test.by_level)
        reason = f"fewer than two levels of {first.group!r} have records in {domain}."
        raise differs(empty.index(True), reason, where=where)
    if two:
        (numbers,) = _pool([tests], "diff", np.array([min(t.df for t in tests)]))
        settings: dict[str, Any] = {"alpha": first.alpha, "alternative": first.alternative}
        return msgspec.structs.replace(test, **_t_numbers(*numbers, **settings))
    beta = np.array([e[0] for e in effects])
    k = beta.shape[1]
    pooled = pool(beta, np.array([e[1] for e in effects]).reshape(-1, k, k))
    f, df_den = joint_wald(pooled, range(k), min(t.df_den for t in tests))
    p = float(stats.f.sf(f, k, df_den))
    return msgspec.structs.replace(test, f=f, df_den=df_den, p_value=p)


def _tabulate(
    cat: Categorical,
    fn: Callable[..., Table],
    given: dict[str, Any],
    used: Sequence[Any],
    *,
    where: str,
) -> Table:
    from svy.categorical.base import _check_share_of

    share_of = given.pop("share_of", "total")
    row, col = given["row"], given.get("col")
    _check_share_of(
        share_of,
        col=col,
        units=given.get("units", "proportion"),
        count_total=given.get("count_total"),
    )
    table = _run(cat._sample, fn, given, used, where)
    if share_of == "total":
        return table
    options = {k: given[k] for k in ("where", "method", "alpha", "drop_nulls") if k in given}
    estimates, found = cat._conditional_cells(
        row,
        cast(str, col),
        share_of=share_of,
        scale=100.0 if table.units == "percent" else 1.0,
        **options,
    )
    seen = {f.code for f in table.findings}
    return _table_with(
        table,
        estimates=_sorted_cells(estimates, table.row_levels, table.col_levels),
        findings=(*table.findings, *(f for f in found if f.code not in seen)),
        share_of=share_of,
    )


def _table_with(table: Table, **changes: Any) -> Table:
    fields = {f: getattr(table, f) for f in inspect.signature(Table).parameters if f != "metadata"}
    return Table(**{**fields, "metadata": table._metadata, **changes})


def _sorted_cells(
    cells: Sequence[CellEst], rows: Sequence[Category] | None, cols: Sequence[Category] | None
) -> list[CellEst]:
    row_pos = {t: i for i, t in enumerate(_levels_by_text(rows, [c.row for c in cells]))}
    col_pos = {t: i for i, t in enumerate(_levels_by_text(cols, [c.col for c in cells]))}
    return sorted(
        cells, key=lambda c: (row_pos.get(c.row, len(row_pos)), col_pos.get(c.col, len(col_pos)))
    )


def _table(
    sample: Sample,
    runs: Sequence[tuple[Table, Any]],
    given: dict[str, Any],
    findings: Sequence[Any],
) -> Table:
    from scipy import stats

    from svy.categorical.base import _cell_limits, _norm_label

    row, col = given["row"], given.get("col")
    first = runs[0][0]
    frames = [kept for _, kept in runs]
    totals, scale = frames[0][2:]

    # A cell an imputation leaves empty counts as 0 in it.
    row_type, col_type = _dtype(sample, row), None if col is None else _dtype(sample, col)
    per_run = [
        [
            (_norm_label(r, row_type), _norm_label(c, col_type))
            for r, c in cells.select("rowvar", "colvar").rows()
        ]
        for cells, *_ in frames
    ]
    keys = list(dict.fromkeys(k for run in per_run for k in run))
    est, se = np.zeros((len(runs), len(keys))), np.zeros((len(runs), len(keys)))
    for i, (cells, *_) in enumerate(frames):
        at = [keys.index(k) for k in per_run[i]]
        est[i, at], se[i, at] = cells["est"].to_numpy(), cells["se"].to_numpy()
    theta, theta_se, df, fmi = pool_rows(est, se, min(cells["df"][0] for cells, *_ in frames))
    t_crit = stats.t.ppf(1 - first.alpha / 2, df)
    lci, uci = _cell_limits(theta, theta_se, t_crit, totals=totals)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(theta != 0, np.abs(theta_se / theta), np.nan)
    n = min(cells["n"][0] for cells, *_ in frames)
    estimates = [
        CellEst(
            row=r,
            col=c,
            est=float(theta[j] * scale),
            se=float(theta_se[j] * scale),
            cv=float(cv[j]),
            lci=float(lci[j] * scale),
            uci=float(uci[j] * scale),
            n=n,
            fmi=float(fmi[j]),
        )
        for j, (r, c) in enumerate(keys)
    ]
    row_levels = _all_levels(sample, row, [t.row_levels for t, _ in runs])
    col_levels = None if col is None else _all_levels(sample, col, [t.col_levels for t, _ in runs])
    return _table_with(
        first,
        estimates=_sorted_cells(estimates, row_levels, col_levels),
        stats=None if col is None else _rao_scott(frames, per_run, keys),
        row_levels=row_levels,
        col_levels=col_levels,
        findings=findings,
        variance=f"{first.variance} + MI",
    )


def _rao_scott(
    frames: Sequence[tuple[Any, ...]],
    per_run: Sequence[Sequence[tuple[str, str]]],
    keys: Sequence[tuple[str, str]],
) -> TableStats:
    """The Rao-Scott test of the averaged proportions, on their covariance under Rubin's rules.

    The test needs only proportions and a consistent covariance of them. The
    design df give way to those of Barnard and Rubin (1999), for the share of
    the summed generalized design effects that imputation adds.
    """
    rows, cols = (list(dict.fromkeys(k[a] for k in keys)) for a in (0, 1))
    size = len(rows) * len(cols)
    prop, cov = np.zeros((len(frames), size)), np.zeros((len(frames), size, size))
    for i, (cells, *_) in enumerate(frames):
        at = [rows.index(r) * len(cols) + cols.index(c) for r, c in per_run[i]]
        prop[i, at] = cells["prop"].to_numpy()
        cov[i][np.ix_(at, at)] = cells["prop_cov"].to_list()
    pooled = pool(prop, cov)
    n_obs = min(stats["n_obs"][0] for _, stats, *_ in frames)
    nu = min(stats["nu"][0] for _, stats, *_ in frames)

    test = functools.partial(
        _table_stats, pooled.est, n_rows=len(rows), n_cols=len(cols), n_obs=n_obs
    )
    within, between = (np.array(test(v, nu=nu)[1]) for v in (pooled.within, pooled.between))
    nu = float(pooled_df(within, between, len(frames), nu)[0])
    return test(pooled.total, nu=nu)[0]


def _table_stats(
    prop: np.ndarray, cov: np.ndarray, n_rows: int, n_cols: int, n_obs: int, nu: float
) -> tuple[TableStats, float]:
    """The Rao-Scott test of proportions by row, and the trace of their design effects."""
    (chisq, df, p_chisq, f, df_num, df_den, p_f), trace = rs.rao_scott_rs(
        prop.tolist(), cov, n_rows, n_cols, n_obs, nu
    )
    stats = TableStats(
        chisq=ChiSquare(df=int(df), value=chisq, p_value=p_chisq),
        f=FDist(df_num=df_num, df_den=df_den, value=f, p_value=p_f),
    )
    return stats, trace


def _dtype(sample: Sample, var: str) -> pl.DataType:
    """The type of a column, or of an imputed variable's first imputation."""
    column = next((r.y_imputed[0] for r in sample._imputation if r.y == var), var)
    return sample._data.schema[column]


def _all_levels(sample: Sample, var: str, per_run: Sequence[Sequence[Category]]) -> list[Category]:
    """The levels any imputation has, in the order of the column's own values."""
    levels = list(dict.fromkeys(v for run in per_run for v in run))
    if len(levels) == len(per_run[0]):
        return levels
    dtype = _dtype(sample, var)
    if isinstance(dtype, pl.Enum):
        rank = {c: i for i, c in enumerate(dtype.categories)}
        return sorted(levels, key=lambda v: rank[v])
    return sorted(levels)
