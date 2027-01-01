# src/svy/categorical/_reimputed.py
"""Tables and tests of a variable svy imputed once: computed again under each replicate weight."""

from __future__ import annotations

import math

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import msgspec
import numpy as np
import polars as pl

from svy.categorical._imputed import _EMPTY, _findings, _t_numbers, _table_stats, _table_with
from svy.categorical.ranktest import RankTest, RankTestRow
from svy.categorical.table import Table
from svy.categorical.ttest import TTest
from svy.core.data_prep import extract_where_cols, prepare_data
from svy.core.variance_method import normalize_variance_method
from svy.errors import DataError
from svy.imputation._reimpute import Replicates
from svy.imputation._runs import Held, names_in, views


if TYPE_CHECKING:
    from svy.core.sample import Sample

_Key = tuple[Any, ...]


def reimputed(
    sample: Sample, fn: Callable[..., Any], given: dict[str, Any], used: Sequence[Any], where: str
) -> Any:
    """The ordinary replicate result, its variance from imputing again in each replicate."""
    from svy.categorical.base import Categorical

    if normalize_variance_method(given.get("method", "taylor")) == "taylor":
        from svy.categorical._linearized import linearized

        return linearized(sample, fn, given, used, where)
    held = Held()
    (view,) = views(sample, used, held)
    cat = Categorical(view)
    cat._kept = []
    full = fn(cat, **given)
    compared = names_in([given.get("y"), given.get("y_pair")]) if fn.__name__ == "ttest" else set()
    split = names_in([given.get("group"), given.get("by")])
    split |= set(extract_where_cols(given.get("where")))
    replicates = Replicates(
        sample, view, used, linear=compared - split, where=where, error=DataError
    )
    # A replicate can bring into the domain a row left out for a missing value.
    given = {**given, "method": "taylor", "drop_nulls": True}
    if fn.__name__ == "tabulate":
        changes = _cells(full, cat._kept[0], fn, given, view, replicates)
    elif fn.__name__ == "ttest":
        changes = _means(full, given, replicates, where=where)
    else:
        changes = _ranks(full, given, view, replicates, where=where)
    replicates.report(sample)
    changes |= {
        "variance": f"{full.variance} + imputation",
        "findings": _findings(sample, held, [(full, None)]),
    }
    replaced = _table_with if isinstance(full, Table) else msgspec.structs.replace
    return replaced(full, **changes)


# ── Tables ─────────────────────────────────────────────────────────────────


def _cells(
    full: Table,
    frames: tuple[Any, ...],
    fn: Callable[..., Table],
    given: dict[str, Any],
    view: Sample,
    replicates: Replicates,
) -> dict[str, Any]:
    from scipy import stats

    from svy.categorical.base import Categorical, _cell_limits, _norm_label

    cells, tests, totals, scale = frames
    rows, cols = (cells[c].unique(maintain_order=True).to_list() for c in ("rowvar", "colvar"))
    at = {(r, c): i * len(cols) + j for i, r in enumerate(rows) for j, c in enumerate(cols)}

    def on_grid(frame: pl.DataFrame, field: str) -> np.ndarray:
        out = np.zeros(len(at))
        for r, c, value in frame.select("rowvar", "colvar", field).rows():
            if (r, c) in at:
                out[at[r, c]] = value
        return out

    est, prop = [], []
    for run in replicates:
        cat = Categorical(run)
        cat._kept = []
        try:
            fn(cat, **given)
        except Exception as e:
            if getattr(e, "code", None) not in _EMPTY:
                raise
            # Nobody is in the domain: its totals are zero, and it has no shares.
            est.append(np.full(len(at), 0.0 if totals else np.nan))
            prop.append(np.full(len(at), np.nan))
            continue
        est.append(on_grid(cat._kept[0][0], "est"))
        prop.append(on_grid(cat._kept[0][0], "prop"))

    theta, share = on_grid(cells, "est"), on_grid(cells, "prop")
    se = np.sqrt(np.diag(replicates.covariance(theta, np.array(est))))
    t_crit = float(stats.t.ppf(1 - full.alpha / 2, cells["df"][0]))
    lci, uci = _cell_limits(theta, se, t_crit, totals=totals)
    row, col, schema = given["row"], given.get("col"), view._data.schema
    row_type, col_type = schema[row], schema[col] if col else None
    index = {(_norm_label(r, row_type), _norm_label(c, col_type)): i for (r, c), i in at.items()}
    estimates = []
    for cell in full.estimates or ():
        i = index[cell.row, cell.col]
        estimates.append(
            msgspec.structs.replace(
                cell,
                se=float(se[i] * scale),
                cv=float(se[i] / theta[i]) if theta[i] else math.nan,
                lci=float(lci[i] * scale),
                uci=float(uci[i] * scale),
            )
        )
    if full.stats is None:
        return {"estimates": estimates}
    cov = replicates.covariance(share, np.array(prop))
    n_obs, nu = tests["n_obs"][0], tests["nu"][0]
    return {
        "estimates": estimates,
        "stats": _table_stats(share, cov, len(rows), len(cols), n_obs, nu)[0],
    }


# ── Tests ──────────────────────────────────────────────────────────────────


def _rows(sample: Sample, given: dict[str, Any], *, where: str) -> pl.DataFrame:
    """The rows a test reads: ``by``, ``group``, and its value and weight as ``v`` and ``w``."""
    by, group = given.get("by"), given.get("group")
    prep = prepare_data(
        sample,
        **{k: given.get(k) for k in ("y", "group", "y_pair", "by", "where")},
        drop_nulls=True,
        cast_y_float=True,
        select_columns=True,
        caller=where,
    )
    value, weight = pl.col(prep.y_col).alias("v"), pl.col(prep.weight_col).alias("w")
    split = [by] if isinstance(by, str) else list(by or ())
    keys = [pl.col(c).alias(f"k{i}") for i, c in enumerate([*split, *([group] if group else [])])]
    return prep.df.select(*keys, value, weight).filter(pl.col("w") != 0)


def _sums(rows: pl.DataFrame) -> dict[_Key, tuple[float, float]]:
    """The weight, and the weighted sum of ``v``, of each group of each domain."""
    keys = rows.columns[:-2]
    sums = [pl.col("w").sum(), (pl.col("w") * pl.col("v")).sum().alias("wv")]
    out = rows.group_by(keys).agg(sums) if keys else rows.select(sums)
    return {row[:-2]: row[-2:] for row in out.rows()}


def _means(
    full: TTest, given: dict[str, Any], replicates: Replicates, *, where: str
) -> dict[str, Any]:
    from scipy import stats

    def key(e: Any) -> _Key:
        return (e.by_level or ()) + (() if full.groups is None else (e.group_level,))

    at = {key(e): i for i, e in enumerate(full.estimates)}
    each = []
    for run in replicates:
        means = np.full(len(at), np.nan)
        for k, (w, wv) in _sums(_rows(run, given, where=where)).items():
            if k in at:
                means[at[k]] = wv / w
        each.append(means)
    cov = replicates.covariance(np.array([e.est for e in full.estimates]), np.array(each))

    null = 0.0 if full.groups is None else float(full.mean_h0)
    tests, estimates = [], []
    for test in full.tests:
        rows = [i for i, e in enumerate(full.estimates) if e.by_level == test.by_level]
        contrast = np.array([1.0] if len(rows) == 1 else [-1.0, 1.0])
        se = math.sqrt(contrast @ cov[np.ix_(rows, rows)] @ contrast)
        numbers = _t_numbers(
            float(test.diff),
            se,
            test.df,
            None,
            null=null,
            alpha=full.alpha,
            alternative=full.alternative,
        )
        tests.append(msgspec.structs.replace(test, **numbers))
        t_crit = float(stats.t.ppf(1 - full.alpha / 2, test.df))
        for i in rows:
            e, se = full.estimates[i], math.sqrt(cov[i, i])
            limits = {"lci": e.est - t_crit * se, "uci": e.est + t_crit * se}
            cv = abs(se / e.est) if e.est != 0 else math.nan
            estimates.append(msgspec.structs.replace(e, se=se, cv=cv, **limits))
    return {"tests": tests, "estimates": estimates}


class _MidRanks:
    """The full sample's mid-ranks, as a function of the value.

    The replicates read their values here instead of ranking them again, as
    without imputation.
    """

    def __init__(self, rows: pl.DataFrame) -> None:
        from svy.categorical.base import Categorical

        v, w = rows["v"].to_numpy(), rows["w"].to_numpy()
        ranks, self.total = Categorical._compute_midranks(v, w)
        self._values, first, code = np.unique(v, return_index=True, return_inverse=True)
        self._ranks = ranks[first]
        self._below = np.concatenate([[0.0], np.cumsum(np.bincount(code, weights=w))])

    def __call__(self, v: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self._values, v)
        last = np.minimum(i, len(self._values) - 1)
        return np.where(self._values[last] == v, self._ranks[last], self._below[i])


def _score(full: RankTest, given: dict[str, Any]) -> Callable[[np.ndarray, float], np.ndarray]:
    from scipy.special import ndtri

    if (own := given.get("score_fn")) is not None:
        return own
    return {
        "vander-waerden": lambda rank, n: ndtri(np.clip(rank / n, 1e-10, 1 - 1e-10)),
        "median": lambda rank, n: (rank > n / 2).astype(float),
    }.get(full.score, lambda rank, n: rank / n)


def _ranks(
    full: RankTest, given: dict[str, Any], view: Sample, replicates: Replicates, *, where: str
) -> dict[str, Any]:
    """Each group's mean score, linearized as without imputation, under each replicate."""
    score = _score(full, given)

    def domains(sample: Sample) -> dict[_Key, pl.DataFrame]:
        rows = _rows(sample, given, where=where)
        by = rows.columns[:-3]
        return rows.partition_by(by, as_dict=True) if by else {(): rows}

    def scored(rows: pl.DataFrame, ranks: _MidRanks) -> dict[_Key, tuple[float, float]]:
        values = np.asarray(score(ranks(rows["v"].to_numpy()), ranks.total), dtype=float)
        return _sums(rows.select(rows.columns[-3], v=pl.Series(values), w="w"))

    ranks, groups = {}, {}
    for k, rows in domains(view).items():
        ranks[k] = _MidRanks(rows)
        groups[k] = {g: (w, wv / w) for (g,), (w, wv) in scored(rows, ranks[k]).items()}
    each: dict[_Key, list[dict[Any, float]]] = {k: [] for k in ranks}
    for run in replicates:
        found = domains(run)
        for k in ranks:
            sums = scored(found[k], ranks[k]) if k in found else {}
            each[k].append(
                {
                    g: (sums[g,][1] - mean * sums[g,][0]) / w if (g,) in sums else 0.0
                    for g, (w, mean) in groups[k].items()
                }
            )

    def tested(test: RankTestRow) -> RankTestRow:
        k = test.by_level or ()
        levels = test.levels
        if k not in groups or not set(levels) <= groups[k].keys():
            return test
        influence = np.array([[r[g] for g in levels] for r in each[k]])
        mean = np.array([groups[k][g][1] for g in levels])
        cov = replicates.covariance(np.zeros(len(levels) - 1), influence[:, 1:] - influence[:, :1])
        return _rank_row(full, test, mean[1:] - mean[0], cov)

    return {"tests": [tested(t) for t in full.tests]}


def _rank_row(
    full: RankTest, test: RankTestRow, effects: np.ndarray, cov: np.ndarray
) -> RankTestRow:
    from scipy import stats

    if test._two_sample:
        numbers = _t_numbers(
            float(test.diff),  # type: ignore[arg-type]
            math.sqrt(cov[0, 0]),
            float(test.df),  # type: ignore[arg-type]
            None,
            alpha=full.alpha,
            alternative=full.alternative,
        )
        return msgspec.structs.replace(test, **numbers)
    try:
        f = float(effects @ np.linalg.solve(cov, effects)) / len(effects)
    except np.linalg.LinAlgError:
        f = math.nan
    return msgspec.structs.replace(
        test, f=f, p_value=float(stats.f.sf(f, len(effects), test.df_den))
    )
