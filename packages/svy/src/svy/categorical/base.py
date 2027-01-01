# src/svy/categorical/base.py
"""
Categorical data analysis facade on Sample.

All categorical analysis now calls the Rust backend directly:
  - tabulate: rs.tabulate_rs() for proportion/total estimation + Rao-Scott chi-square
  - ttest: rs.ttest_rs() for design-based t-tests
  - ranktest: rs.ranktest_rs() for design-based rank tests
"""

from __future__ import annotations

import logging
import re

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Literal, cast

import numpy as np
import polars as pl

from svy.categorical._imputed import accounts_for_imputation
from svy.categorical.ranktest import RankTest, RankTestRow
from svy.categorical.table import CellEst, Table, TableStats
from svy.categorical.ttest import GroupLevels, TTest, TTestEst, TTestRow, by_labels_present
from svy.core.constants import key_col
from svy.core.containers import ChiSquare, FDist
from svy.core.data_prep import (
    _ANALYSIS_MISSING_HINT,
    _DESIGN_MISSING_HINT,
    PreparedData,
    calib_kwargs,
    check_columns,
    decimals_to_float,
    extract_where_cols,
    level_lookup,
    prepare_data,
    record_columns,
)
from svy.core.design import PopSize
from svy.core.enumerations import (
    RankScoreMethod as _RankScoreMethod,
)
from svy.core.enumerations import (
    TableUnits as _TableUnits,
)
from svy.core.singleton import (
    domain_singleton_findings,
    require_singleton_rule,
    singleton_config,
    taylor_singleton_method,
)
from svy.core.terms import Ord
from svy.core.types import (
    Category,
    Number,
    WhereArg,
)
from svy.core.variance_method import resolve_variance_method
from svy.errors import Code, EstimationError
from svy.errors._api import guided_getattr
from svy.errors._findings import reports_findings
from svy.estimation.estimate import row_counts
from svy.estimation.replication import replicate_params
from svy.ui.printing import format_where_clause
from svy.utils.checks import any_missing, assert_no_missing, validate_alpha
from svy.utils.where import _compile_where


# Rust backend
try:
    from svy_rs import _internal as rs
except ImportError:
    import svy_rs as rs


# For type checkers only
if TYPE_CHECKING:
    from svy.core.sample import Sample
    from svy.estimation.estimate import Estimate
    from svy.metadata.variable_meta import ResolvedLabels

log = logging.getLogger(__name__)


# -------------------------------------------
# Normalization helpers
# -------------------------------------------


def _normalize_units(
    units: Literal["proportion", "percent", "count"] | None,
) -> _TableUnits:
    """
    Normalize user-facing units string to internal TableUnits enum.

    Accepts (case-insensitive):
      - "proportion", "prop"      -> TableUnits.PROPORTION  (default)
      - "percent", "pct", "perc"  -> TableUnits.PERCENT
      - "count"                   -> TableUnits.COUNT
    """
    _MAP = {
        "proportion": _TableUnits.PROPORTION,
        "prop": _TableUnits.PROPORTION,
        "percent": _TableUnits.PERCENT,
        "pct": _TableUnits.PERCENT,
        "perc": _TableUnits.PERCENT,
        "count": _TableUnits.COUNT,
    }
    if units is None:
        return _TableUnits.PROPORTION
    if not isinstance(units, str):
        raise EstimationError.invalid_type(
            where="Sample.categorical.tabulate",
            param="units",
            got=units,
            expected="'proportion', 'percent', 'count' or None",
        )
    result = _MAP.get(units.strip().lower())
    if result is None:
        raise EstimationError.invalid_choice(
            where="Sample.categorical.tabulate",
            param="units",
            got=units,
            allowed=["proportion", "percent", "count"],
        )
    return result


_ALTERNATIVES = ("two-sided", "less", "greater")


def _check_alternative(alternative: object, *, where: str) -> None:
    if alternative not in _ALTERNATIVES:
        raise EstimationError.invalid_choice(
            where=where, param="alternative", got=alternative, allowed=_ALTERNATIVES
        )


def _pop_size_columns(pop_size: str | PopSize | None) -> list[str]:
    """The population-size columns prepare_data must keep for the FPC to be computable."""
    if pop_size is None:
        return []
    psu = pop_size if isinstance(pop_size, str) else pop_size.psu
    ssu = None if isinstance(pop_size, str) else pop_size.ssu
    return [c for c in (psu, ssu) if isinstance(c, str)]


def _with_fpc(
    df: pl.DataFrame, pop_size: str | PopSize | None, prep: PreparedData
) -> tuple[pl.DataFrame, str | None, str | None]:
    """``df`` with the per-row FPC columns the Taylor kernels read, and their names."""
    if pop_size is None:
        return df, None, None
    from svy.estimation._fpc import compute_fpc_columns

    return compute_fpc_columns(df, pop_size, prep.strata_col, prep.psu_col, prep.ssu_col)


@contextmanager
def _test_groups(*, where: str) -> Iterator[None]:
    """The kernel's group-count error, coded; still the RuntimeError it was."""
    try:
        yield
    except rs.KernelValueError as e:
        if e.code != Code.TEST_GROUP_COUNT:
            raise
        msg = str(e)
        raise EstimationError.RuntimeError(
            title="Wrong number of groups",
            detail=msg.splitlines()[0] + ".",
            code=Code.TEST_GROUP_COUNT,
            where=where,
            param="group",
            hint="A t-test compares two levels of group= and a rank test at least two, "
            "within the analysis domain; where= selects them.",
        ) from e


def _normalize_rank_method(
    method: _RankScoreMethod | Literal["kruskal-wallis", "vander-waerden", "median"] | None,
) -> _RankScoreMethod | None:
    """
    Normalize a RankScoreMethod member or user-facing string to RankScoreMethod.

    Strings accepted (case-insensitive):
      - "kruskal-wallis", "kruskal", "kw"                 -> RankScoreMethod.KRUSKAL_WALLIS
      - "vander-waerden", "vanderwaerden", "vdw"          -> RankScoreMethod.VANDER_WAERDEN
      - "median"                                          -> RankScoreMethod.MEDIAN
    """
    _MAP = {
        "kruskal-wallis": _RankScoreMethod.KRUSKAL_WALLIS,
        "kruskal": _RankScoreMethod.KRUSKAL_WALLIS,
        "kw": _RankScoreMethod.KRUSKAL_WALLIS,
        "vander-waerden": _RankScoreMethod.VANDER_WAERDEN,
        "vanderwaerden": _RankScoreMethod.VANDER_WAERDEN,
        "vdw": _RankScoreMethod.VANDER_WAERDEN,
        "median": _RankScoreMethod.MEDIAN,
    }
    if method is None:
        return None
    if isinstance(method, _RankScoreMethod):
        return method
    if not isinstance(method, str):
        raise EstimationError.invalid_type(
            where="Sample.categorical.ranktest",
            param="score",
            got=method,
            expected="a RankScoreMethod, 'kruskal-wallis', 'vander-waerden', 'median' or None",
        )
    result = _MAP.get(method.strip().lower())
    if result is None:
        raise EstimationError.invalid_choice(
            where="Sample.categorical.ranktest",
            param="score",
            got=method,
            allowed=["kruskal-wallis", "vander-waerden", "median"],
        )
    return result


def _is_rank_score(value: object) -> bool:
    if isinstance(value, _RankScoreMethod):
        return True
    if not isinstance(value, str):
        return False
    try:
        _normalize_rank_method(value)  # type: ignore[arg-type]
    except ValueError:
        return False
    return True


def _score_label(value: object) -> str:
    return value.value if isinstance(value, _RankScoreMethod) else str(value)


def _by_key(by: str | Sequence[str] | None) -> str | tuple[str, ...] | None:
    """``by`` as a test's rows carry it: a name, or a tuple of names when several."""
    if by is None or isinstance(by, str):
        return by
    names = tuple(by)
    return names[0] if len(names) == 1 else names


def _by_lookup(data: pl.DataFrame | pl.LazyFrame, by_key: str | tuple[str, ...] | None) -> dict:
    """The kernel's ``by`` keys mapped to their levels, a tuple of them when several."""
    if by_key is None:
        return {}
    return level_lookup(data, [by_key] if isinstance(by_key, str) else list(by_key))


# -------------------------------------------
# Categorical data analysis facade on Sample
# -------------------------------------------


_USE_REPLICATES = "Pass method='replication' to use the replicates."


class Categorical:
    __getattr__ = guided_getattr("Categorical", "sample.categorical")
    # The kernel's frames with their covariances, kept when imputations are combined.
    _kept: list[Any] | None = None

    def __init__(self, sample: Sample) -> None:
        self._sample = sample

    def _keep(self, frames: Any) -> None:
        if self._kept is not None:
            self._kept.append(frames)

    @property
    def _cov_kw(self) -> dict[str, bool]:
        return {} if self._kept is None else {"return_cov": True}

    def _value_labels(self, var: str | None) -> ResolvedLabels | None:
        """`var`'s value labels, or None when it has none."""
        if var is None:
            return None
        resolved = self._sample.meta._resolve(var)
        return resolved if resolved.has_value_labels else None

    def _by_value_labels(self, by: Any) -> dict[str, ResolvedLabels]:
        names = [by] if isinstance(by, str) else list(by or [])
        return {v: lab for v in names if (lab := self._value_labels(v)) is not None}

    def _variance_name(self, rep_kw: dict | None) -> str:
        """``"Taylor"``, or the replicate method a replication variance uses."""
        return "Taylor" if rep_kw is None else str(self._sample.design.rep_wgts.method)

    def _replication(self, method: str, *, where: str) -> dict | None:
        """The kernel's replicate arguments, or None for a Taylor variance.

        Replicate weights carry the design, so a replication variance needs no
        singleton rule, FPC or calibration sweep."""
        if resolve_variance_method(self._sample, method, where=where) is None:
            require_singleton_rule(self._sample, where=where, use_replicates=_USE_REPLICATES)
            return None
        cols, df_val, coefs = replicate_params(self._sample, where=where)
        return {
            "rep_weight_cols": cols,
            "rep_coefs": coefs,
            "rep_df": float(df_val),
            "variance_center": self._sample._design.rep_wgts.variance_center,
        }

    # ════════════════════════════════════════════════════════════════════════
    # TABULATE (Rust backend)
    # ════════════════════════════════════════════════════════════════════════

    @reports_findings
    @accounts_for_imputation
    def tabulate(
        self,
        row: str,
        col: str | None = None,
        *,
        units: Literal["proportion", "percent", "count"] = "proportion",
        share_of: Literal["total", "row", "col"] = "total",
        count_total: float | int | None = None,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        alpha: float = 0.05,
        drop_nulls: bool = False,
    ) -> Table:
        """
        Create a frequency table or cross-tabulation.

        Parameters
        ----------
        row : str
            Variable for table rows.
        col : str | None
            Variable for table columns (creates two-way table). Default None.
        where : WhereArg
            Subpopulation (domain) filter, R's ``subset()`` on a design: rows
            outside it keep their design columns and get weight 0, so the PSU
            structure is intact and the df is that of the units with a row in
            the domain. Cells are formed from the domain's categories only,
            and a null key outside the domain is not missing data.
        units : str
            Output units: ``'proportion'``, ``'percent'``, or ``'count'``. Default ``'proportion'``.
        share_of : {"total", "row", "col"}
            What each cell is a share of: the table total (the default), its
            row, or its column. Row shares are ``estimation.prop(col,
            by=row)`` (column shares the reverse), with the same estimates,
            SEs and intervals, and a level absent from a row shows as 0. The
            Rao-Scott test does not depend on it. Two-way tables only; not
            with ``units="count"`` or ``count_total``.
        count_total : float | int | None
            Total for count scaling. Default None.
        method : {"taylor", "replication"}, default "taylor"
            Variance method: Taylor linearization;
            ``"replication"`` uses the design's replicate weights: cell
            proportions and totals are re-estimated with each replicate, and
            the Rao-Scott test uses their replicate covariance (R's
            ``svymean``/``svytotal``/``svychisq`` on a ``svrepdesign``).
        alpha : float
            Significance level for confidence intervals. Default 0.05.
        drop_nulls : bool, default False
            Exclude rows missing a table value from the estimate; they keep their
            place in the variance. A missing stratum, PSU or weight raises.

        Returns
        -------
        Table
            Frequency table with estimates and statistics.

        Notes
        -----
        Confidence intervals use the t distribution with design degrees of
        freedom (#PSUs - #strata) throughout: logit-transformed for
        proportions, Wald for counts. This matches Stata's ``svy: tabulate``
        and svy's ``estimation.total``. R's ``confint()`` default on
        ``svytotal`` uses the normal critical value instead; to reproduce
        svy's count CIs in R, pass ``df = degf(design)`` to ``confint()``.
        With ``method="replication"`` the df is the replicate df
        (``n_reps - 1`` unless the design records one), domain or not.

        With a variable declared in ``sample.imputation``, the cells are
        combined over its imputations with Rubin's rules. The Rao-Scott test is
        then that of the averaged proportions, on their covariance under those
        rules, with the df reduced for the missing information.
        """
        alpha = validate_alpha(alpha, where="Sample.categorical.tabulate")
        rep_kw = self._replication(method, where="Sample.categorical.tabulate")
        _check_share_of(share_of, col=col, units=units, count_total=count_total)
        from scipy.stats import t as t_dist

        local_data: pl.DataFrame = self._sample._data
        design = self._sample._design

        for param, value in (("row", row), ("col", col)):
            if isinstance(value, Ord):
                raise EstimationError.ord_not_accepted(
                    where="Sample.categorical.tabulate",
                    param=param,
                    term=value,
                    use=f"the column name {value.name!r}",
                )
            if value is not None and not isinstance(value, str):
                raise EstimationError.invalid_type(
                    where="Sample.categorical.tabulate",
                    param=param,
                    got=value,
                    expected="a column name",
                )
        where_cols = extract_where_cols(where)
        check_columns(
            local_data.columns,
            row=[row],
            col=[col],
            where=where_cols,
        )
        if col == row:
            raise EstimationError.invalid_value(
                where="Sample.categorical.tabulate",
                param="col",
                got=col,
                detail=f"row= and col= are the same variable, {row!r}.",
                hint=f"Drop col= for a one-way table of {row!r}, or pass another variable.",
            )

        # required columns
        key_cols = [row] + ([col] if col else [])
        cols = key_cols + design._specified_fields()
        cols = self._sample._dedup_preserve_order(cols)
        # Carried through selection but deliberately out of `cols`, so the
        # null checks below never see them: a snapshotted cells column is null
        # wherever a row fell outside the adjustment.
        _rec_cols = [c for c in record_columns(design, local_data) if c not in cols]
        # The singleton rule's variance strata and PSUs (recoded by certainty,
        # collapse and pool), as estimation uses them.
        _sconfig = singleton_config(self._sample)
        _var_cols = (
            [_sconfig.var_stratum_col, _sconfig.var_psu_col]
            if _sconfig is not None
            and _sconfig.var_stratum_col in local_data.columns
            and _sconfig.var_psu_col in local_data.columns
            else []
        )
        _rec_cols += [c for c in _var_cols if c not in cols]
        if rep_kw is not None:
            _rec_cols += [c for c in rep_kw["rep_weight_cols"] if c not in cols + _rec_cols]
        # The design keys Sample keeps: dropping them here made every call rebuild them.
        _rec_cols += [
            k
            for k in self._sample._internal_design.values()
            if k and k in local_data.columns and k not in cols + _rec_cols
        ]

        # Domain mask: materialized as a column so it filters along with any
        # row drop below (design nulls), then handed to the kernel.
        domain_col: str | None = None
        where_expr = _compile_where(where)
        if where_expr is not None:
            domain_col = "__svy_domain__"
            local_data = local_data.with_columns(
                where_expr.fill_null(False).cast(pl.Boolean).alias(domain_col)
            )
            _rec_cols.append(domain_col)
        local_data = local_data.select(cols + _rec_cols)

        # Design columns must be complete everywhere; the table variables only
        # inside the domain. With drop_nulls a missing table value leaves the
        # domain (weight 0) rather than the frame, so its PSU stays in the variance.
        # Replicate weights are checked with the variance method that uses them.
        rep_cols = design.rep_wgts.columns if design.rep_wgts is not None else []
        design_only = [c for c in cols if c not in key_cols and c not in rep_cols]
        assert_no_missing(df=local_data, subset=design_only, hint=_DESIGN_MISSING_HINT)
        if drop_nulls:
            if any_missing(local_data, key_cols, infinite=True):
                schema = local_data.schema
                keys_present = pl.all_horizontal(
                    pl.col(c).is_finite().fill_null(False)
                    if schema[c] in (pl.Float32, pl.Float64)
                    else pl.col(c).is_not_null()
                    for c in key_cols
                )
                if domain_col is None:
                    domain_col = "__svy_domain__"
                    local_data = local_data.with_columns(keys_present.alias(domain_col))
                else:
                    local_data = local_data.with_columns(
                        (pl.col(domain_col) & keys_present).alias(domain_col)
                    )
        elif domain_col is None:
            assert_no_missing(df=local_data, subset=key_cols, hint=_ANALYSIS_MISSING_HINT)
        else:
            assert_no_missing(
                df=local_data.filter(pl.col(domain_col)),
                subset=key_cols,
                scope="inside the `where` domain",
                hint=_ANALYSIS_MISSING_HINT,
            )
        valid_data = local_data
        if domain_col is not None and not valid_data.get_column(domain_col).any():
            raise EstimationError.not_applicable(
                where="Sample.categorical.tabulate",
                method="tabulate",
                reason=(
                    "No rows are in scope for `where`."
                    if where_expr is not None
                    else "Every row is missing a table value."
                ),
                hint=(
                    "Check `where` and for nulls in the table variables."
                    if where_expr is not None
                    else "Check the table variables for missing values."
                ),
            )

        # Create concatenated design columns
        _cc, _ = self._sample._create_concatenated_cols_from_lists(
            data=valid_data,
            design=design,
            by=None,
            null_token="__Null__",
            categorical=True,
            drop_original=False,
        )
        concat_data: pl.DataFrame = cast(pl.DataFrame, _cc)

        # Build DataFrame for Rust
        weight_col = design.wgt if design.wgt else "__svy_ones__"
        if not design.wgt:
            concat_data = concat_data.with_columns(pl.lit(1.0).alias(weight_col))

        # Scale weights for units.
        #
        # There are two distinct estimands here, and they need different
        # variances:
        #
        # 1. A *proportion of the estimated total* — ``proportion``,
        #    ``percent``, or scaling to a caller-supplied ``count_total`` N.
        #    All three are the same ratio (Hajek) estimator ``p_hat`` times a
        #    constant (1, 100, or N), so the variance is ``scale^2 *
        #    Var(p_hat)`` using the CENTERED score from
        #    ``estimate_proportions`` (which subtracts the cell proportion
        #    before forming the score). This matches ``estimation.prop`` and
        #    R's ``svymean(~interaction(...))``.
        # 2. A *population total* — bare ``count`` with no ``count_total``.
        #    The estimand is the total itself, including uncertainty in its
        #    overall scale, so the un-centered ``estimate_totals`` path is
        #    correct (it matches R's ``svytotal``).
        #
        # ``compute_totals`` below is inferred from ``sum(weights) != 1``, so
        # any regime in group (1) must hand the Rust backend weights that sum
        # to 1; the display scaling is re-applied afterwards via
        # ``_display_scale``. Scaling the weights themselves (e.g. to sum to
        # 100 for percent) would route to the un-centered path and inflate the
        # SE by the dropped numerator/denominator covariance term.
        _units = _normalize_units(units)
        wgt_arr = concat_data[weight_col].to_numpy().astype(np.float64)
        # Normalization is over the domain: out-of-domain weights are zeroed
        # in the kernel, so the "sum to 1" contract refers to in-domain rows.
        in_dom = concat_data[domain_col].to_numpy() if domain_col else None
        base = wgt_arr if in_dom is None else wgt_arr[in_dom]
        # A zero-weight domain divides by 0 on purpose: its estimates come out NaN.
        with np.errstate(divide="ignore", invalid="ignore"):
            if count_total is not None:
                wgt_arr = wgt_arr / float(base.sum())
                _display_scale = float(count_total)
            elif _units is _TableUnits.PERCENT:
                wgt_arr = wgt_arr / float(base.sum())
                _display_scale = 100.0
            elif _units is _TableUnits.PROPORTION:
                wgt_arr = wgt_arr / float(base.sum())
                _display_scale = 1.0
            else:
                # bare COUNT: raw weights, totals.
                _display_scale = 1.0
        concat_data = concat_data.with_columns(
            pl.Series(name="__svy_scaled_wgt__", values=wgt_arr)
        )

        if _var_cols:
            strata_col, psu_col = _var_cols
        else:
            strata_col = key_col("stratum") if design.stratum is not None else None
            psu_col = key_col("psu") if design.variance_psu is not None else None
        ssu_col = key_col("ssu") if design.ssu is not None else None

        # Levels are ordered on the columns' own values (an Enum's categories in
        # its order, numbers numerically), which the cast below loses.
        _level_data = concat_data.select(
            [row] + ([col] if col else []) + ([domain_col] if domain_col else [])
        )

        # Cast all design columns to String in a single with_columns call
        _cast_cols = [row] + ([col] if col else [])
        for _c in [strata_col, psu_col, ssu_col]:
            if _c and _c in concat_data.columns:
                _cast_cols.append(_c)
        concat_data = concat_data.with_columns([pl.col(c).cast(pl.String) for c in _cast_cols])
        concat_data = decimals_to_float(concat_data)

        # Determine whether to compute totals (weights not normalized)
        in_sum = float(wgt_arr.sum() if in_dom is None else wgt_arr[in_dom].sum())
        compute_totals = abs(in_sum - 1.0) > 1e-6

        # FPC, from the full frame: n_h counts every sampled unit of the
        # stratum whether or not it has an in-domain row, as R's subset()
        # keeps the fpc of the parent design.
        if rep_kw is not None:
            # Replicate weights are passed as they are: a cell share is a
            # ratio, and a bare count is the replicate total.
            cells_df, stats_df = rs.tabulate_rs(
                concat_data,
                rowvar_col=row,
                weight_col="__svy_scaled_wgt__",
                colvar_col=col,
                compute_totals=compute_totals,
                domain_col=domain_col,
                **rep_kw,
                **self._cov_kw,
            )
            findings = []
        else:
            fpc_col = fpc_ssu_col = None
            if design.pop_size is not None:
                from svy.estimation._fpc import compute_fpc_columns

                concat_data, fpc_col, fpc_ssu_col = compute_fpc_columns(
                    concat_data, design.pop_size, strata_col, psu_col, ssu_col
                )

            findings = domain_singleton_findings(
                self._sample,
                concat_data,
                strata_col=strata_col,
                psu_col=psu_col,
                mask=pl.col(domain_col) if domain_col else None,
                where="Sample.categorical.tabulate",
            )

            cells_df, stats_df = rs.tabulate_rs(
                concat_data,
                rowvar_col=row,
                weight_col="__svy_scaled_wgt__",
                colvar_col=col,
                strata_col=strata_col,
                psu_col=psu_col,
                ssu_col=ssu_col,
                fpc_col=fpc_col,
                fpc_ssu_col=fpc_ssu_col,
                singleton_method=taylor_singleton_method(self._sample),
                compute_totals=compute_totals,
                domain_col=domain_col,
                **calib_kwargs(self._sample, concat_data),
                **self._cov_kw,
            )
        self._keep((cells_df, stats_df, compute_totals, _display_scale))

        # Unpack cells DataFrame into CellEst objects — vectorized CI computation
        df_val = float(cells_df["df"][0]) if cells_df.height > 0 else 1
        t_crit = float(t_dist.ppf(1 - alpha / 2, df_val))

        # Extract all columns as numpy arrays — one pass, no iter_rows
        est_arr = cells_df["est"].to_numpy()
        se_arr = cells_df["se"].to_numpy()
        cv_arr = cells_df["cv"].to_numpy()
        row_arr = cells_df["rowvar"].to_list()
        col_arr = cells_df["colvar"].to_list()

        lci_arr, uci_arr = _cell_limits(est_arr, se_arr, t_crit, totals=compute_totals)

        # Percent and ``count_total`` scaling are computed on the 0-1
        # proportion scale (centered variance and logit CI above); rescale the
        # estimate, SE, and CI bounds by the display factor (100, or the
        # caller's N). ``cv = se / est`` is scale-invariant, so it is left
        # unchanged.
        if _display_scale != 1.0:
            est_arr = est_arr * _display_scale
            se_arr = se_arr * _display_scale
            lci_arr = lci_arr * _display_scale
            uci_arr = uci_arr * _display_scale

        n_list = row_counts(cells_df)
        row_type = _level_data.schema[row]
        col_type = _level_data.schema[col] if col else None
        cell_rows = [
            CellEst(
                row=_norm_label(row_arr[i], row_type),
                col=_norm_label(col_arr[i], col_type),
                est=float(est_arr[i]),
                se=float(se_arr[i]),
                cv=float(cv_arr[i]),
                lci=float(lci_arr[i]),
                uci=float(uci_arr[i]),
                n=n_list[i],
            )
            for i in range(len(est_arr))
        ]

        # Unpack stats DataFrame into TableStats (two-way only)
        tbl_stats = None
        if col is not None and stats_df.height > 0:
            cs = stats_df.filter(pl.col("stat") == "chisq").row(0, named=True)
            fs = stats_df.filter(pl.col("stat") == "f").row(0, named=True)

            tbl_stats = TableStats(
                chisq=ChiSquare(
                    df=int(cs["df"]),
                    value=cs["value"],
                    p_value=cs["p_value"],
                ),
                f=FDist(
                    df_num=fs["df"],
                    df_den=fs["df2"],
                    value=fs["value"],
                    p_value=fs["p_value"],
                ),
            )

        if share_of != "total":
            cell_rows, share_findings = self._conditional_cells(
                row,
                cast(str, col),
                share_of=share_of,
                scale=_display_scale,
                where=where,
                method=method,
                alpha=alpha,
                drop_nulls=drop_nulls,
            )
            seen = {f.code for f in findings}
            findings = [*findings, *(f for f in share_findings if f.code not in seen)]

        # levels for display
        _dom_data = _level_data.filter(pl.col(domain_col)) if domain_col else _level_data

        def _levels(var: str) -> tuple[list, list[str]]:
            """The levels as the column holds them, and as text, the form cells carry."""
            s = _dom_data[var].unique().sort()
            return s.to_list(), s.cast(pl.String).to_list()

        row_levels, row_text = _levels(row)
        col_levels, col_text = _levels(col) if col else (None, [])

        # Cells come back in the kernel's order; list them by row, then column level.
        row_pos = {_norm_label(v, row_type): i for i, v in enumerate(row_text)}
        col_pos = {_norm_label(v, col_type): i for i, v in enumerate(col_text)}
        cell_rows.sort(
            key=lambda c: (
                row_pos.get(c.row, len(row_pos)),
                col_pos.get(c.col, len(col_pos)),
            )
        )

        metadata = getattr(self._sample, "_metadata", None)

        table = Table(
            row=row,
            col=col,
            estimates=cell_rows,
            stats=tbl_stats,
            row_levels=row_levels,
            col_levels=col_levels,
            alpha=alpha,
            metadata=metadata,
            findings=findings,
            share_of=share_of,
            units=_units.value.lower(),
            variance=self._variance_name(rep_kw),
        )

        return table

    def _tabulate_batch(
        self,
        row: str,
        col: str | None = None,
        *,
        used: Sequence[Any],
        units: Literal["proportion", "percent", "count"] = "proportion",
        count_total: Number | None = None,
        share_of: Literal["total", "row", "col"] = "total",
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        alpha: float = 0.05,
        drop_nulls: bool = False,
    ) -> list[tuple[Table, Any]] | None:
        """Run all M ``tabulate`` imputations in one parallel Rust ``tabulate_batch_rs`` call."""
        from scipy.stats import t as t_dist

        if share_of != "total" or drop_nulls:
            return None
        if (
            not isinstance(row, str)
            or (col is not None and not isinstance(col, str))
            or col == row
        ):
            return None
        alpha = validate_alpha(alpha, where="Sample.categorical.tabulate")
        _units = _normalize_units(units)
        rep_kw = self._replication(method, where="Sample.categorical.tabulate")

        by_name = {r.y: r for r in used}
        m = len(used[0].y_imputed)
        row_cols = list(by_name[row].y_imputed) if row in by_name else [row] * m
        col_cols = (
            (list(by_name[col].y_imputed) if col in by_name else [col] * m)
            if col is not None
            else None
        )
        all_tab_cols = list(dict.fromkeys([*row_cols, *(col_cols or [])]))

        local_data: pl.DataFrame = self._sample._data
        design = self._sample._design
        where_cols = extract_where_cols(where)
        check_columns(local_data.columns, row=[row], col=[col], where=where_cols)

        key_cols = [row] + ([col] if col else [])
        cols = self._sample._dedup_preserve_order(
            key_cols + all_tab_cols + design._specified_fields()
        )
        _rec_cols = [c for c in record_columns(design, local_data) if c not in cols]
        _sconfig = singleton_config(self._sample)
        _var_cols = (
            [_sconfig.var_stratum_col, _sconfig.var_psu_col]
            if _sconfig is not None
            and _sconfig.var_stratum_col in local_data.columns
            and _sconfig.var_psu_col in local_data.columns
            else []
        )
        _rec_cols += [c for c in _var_cols if c not in cols]
        if rep_kw is not None:
            _rec_cols += [c for c in rep_kw["rep_weight_cols"] if c not in cols + _rec_cols]
        _rec_cols += [
            k
            for k in self._sample._internal_design.values()
            if k and k in local_data.columns and k not in cols + _rec_cols
        ]

        domain_col: str | None = None
        where_expr = _compile_where(where)
        if where_expr is not None:
            domain_col = "__svy_domain__"
            local_data = local_data.with_columns(
                where_expr.fill_null(False).cast(pl.Boolean).alias(domain_col)
            )
            _rec_cols.append(domain_col)
        local_data = local_data.select(cols + _rec_cols)

        rep_cols = design.rep_wgts.columns if design.rep_wgts is not None else []
        design_only = [
            c for c in cols if c not in key_cols and c not in all_tab_cols and c not in rep_cols
        ]
        assert_no_missing(df=local_data, subset=design_only, hint=_DESIGN_MISSING_HINT)
        if domain_col is None:
            assert_no_missing(df=local_data, subset=key_cols, hint=_ANALYSIS_MISSING_HINT)
        else:
            assert_no_missing(
                df=local_data.filter(pl.col(domain_col)),
                subset=key_cols,
                scope="inside the `where` domain",
                hint=_ANALYSIS_MISSING_HINT,
            )
        if domain_col is not None and not local_data.get_column(domain_col).any():
            return None

        _cc, _ = self._sample._create_concatenated_cols_from_lists(
            data=local_data,
            design=design,
            by=None,
            null_token="__Null__",
            categorical=True,
            drop_original=False,
        )
        concat_data: pl.DataFrame = cast(pl.DataFrame, _cc)

        weight_col = design.wgt if design.wgt else "__svy_ones__"
        if not design.wgt:
            concat_data = concat_data.with_columns(pl.lit(1.0).alias(weight_col))

        wgt_arr = concat_data[weight_col].to_numpy().astype(np.float64)
        in_dom = concat_data[domain_col].to_numpy() if domain_col else None
        base = wgt_arr if in_dom is None else wgt_arr[in_dom]
        with np.errstate(divide="ignore", invalid="ignore"):
            if count_total is not None:
                wgt_arr = wgt_arr / float(base.sum())
                _display_scale = float(count_total)
            elif _units is _TableUnits.PERCENT:
                wgt_arr = wgt_arr / float(base.sum())
                _display_scale = 100.0
            elif _units is _TableUnits.PROPORTION:
                wgt_arr = wgt_arr / float(base.sum())
                _display_scale = 1.0
            else:
                _display_scale = 1.0
        concat_data = concat_data.with_columns(
            pl.Series(name="__svy_scaled_wgt__", values=wgt_arr)
        )

        if _var_cols:
            strata_col, psu_col = _var_cols
        else:
            strata_col = key_col("stratum") if design.stratum is not None else None
            psu_col = key_col("psu") if design.variance_psu is not None else None
        ssu_col = key_col("ssu") if design.ssu is not None else None

        _level_data = concat_data.select(all_tab_cols + ([domain_col] if domain_col else []))
        _cast_cols = list(all_tab_cols)
        for _c in [strata_col, psu_col, ssu_col]:
            if _c and _c in concat_data.columns and _c not in _cast_cols:
                _cast_cols.append(_c)
        concat_data = concat_data.with_columns([pl.col(c).cast(pl.String) for c in _cast_cols])
        concat_data = decimals_to_float(concat_data)

        in_sum = float(wgt_arr.sum() if in_dom is None else wgt_arr[in_dom].sum())
        compute_totals = abs(in_sum - 1.0) > 1e-6

        if rep_kw is not None:
            raw = rs.tabulate_batch_rs(
                concat_data,
                rowvar_cols=row_cols,
                weight_col="__svy_scaled_wgt__",
                colvar_cols=col_cols,
                compute_totals=compute_totals,
                domain_col=domain_col,
                **rep_kw,
                return_cov=True,
            )
            findings: list[Any] = []
        else:
            fpc_col = fpc_ssu_col = None
            if design.pop_size is not None:
                from svy.estimation._fpc import compute_fpc_columns

                concat_data, fpc_col, fpc_ssu_col = compute_fpc_columns(
                    concat_data, design.pop_size, strata_col, psu_col, ssu_col
                )
            findings = domain_singleton_findings(
                self._sample,
                concat_data,
                strata_col=strata_col,
                psu_col=psu_col,
                mask=pl.col(domain_col) if domain_col else None,
                where="Sample.categorical.tabulate",
            )
            raw = rs.tabulate_batch_rs(
                concat_data,
                rowvar_cols=row_cols,
                weight_col="__svy_scaled_wgt__",
                colvar_cols=col_cols,
                strata_col=strata_col,
                psu_col=psu_col,
                ssu_col=ssu_col,
                fpc_col=fpc_col,
                fpc_ssu_col=fpc_ssu_col,
                singleton_method=taylor_singleton_method(self._sample),
                compute_totals=compute_totals,
                domain_col=domain_col,
                **calib_kwargs(self._sample, concat_data),
                return_cov=True,
            )

        if any(err is not None or pair is None for pair, err in raw):
            return None

        _dom_data = _level_data.filter(pl.col(domain_col)) if domain_col else _level_data
        metadata = getattr(self._sample, "_metadata", None)
        variance_name = self._variance_name(rep_kw)
        runs: list[tuple[Table, Any]] = []
        for i, (pair, _) in enumerate(raw):
            assert pair is not None
            cells_df, stats_df = pair
            df_val = float(cells_df["df"][0]) if cells_df.height > 0 else 1
            t_crit = float(t_dist.ppf(1 - alpha / 2, df_val))
            est_arr = cells_df["est"].to_numpy()
            se_arr = cells_df["se"].to_numpy()
            cv_arr = cells_df["cv"].to_numpy()
            row_arr = cells_df["rowvar"].to_list()
            col_arr = cells_df["colvar"].to_list()
            lci_arr, uci_arr = _cell_limits(est_arr, se_arr, t_crit, totals=compute_totals)
            if _display_scale != 1.0:
                est_arr = est_arr * _display_scale
                se_arr = se_arr * _display_scale
                lci_arr = lci_arr * _display_scale
                uci_arr = uci_arr * _display_scale
            n_list = row_counts(cells_df)
            row_type = _level_data.schema[row_cols[i]]
            col_type = _level_data.schema[col_cols[i]] if col_cols else None
            cell_rows = [
                CellEst(
                    row=_norm_label(row_arr[j], row_type),
                    col=_norm_label(col_arr[j], col_type),
                    est=float(est_arr[j]),
                    se=float(se_arr[j]),
                    cv=float(cv_arr[j]),
                    lci=float(lci_arr[j]),
                    uci=float(uci_arr[j]),
                    n=n_list[j],
                )
                for j in range(len(est_arr))
            ]
            tbl_stats = None
            if col is not None and stats_df.height > 0:
                cs = stats_df.filter(pl.col("stat") == "chisq").row(0, named=True)
                fs = stats_df.filter(pl.col("stat") == "f").row(0, named=True)
                tbl_stats = TableStats(
                    chisq=ChiSquare(df=int(cs["df"]), value=cs["value"], p_value=cs["p_value"]),
                    f=FDist(
                        df_num=fs["df"], df_den=fs["df2"], value=fs["value"], p_value=fs["p_value"]
                    ),
                )

            s_row = _dom_data[row_cols[i]].unique().sort()
            row_levels, row_text = s_row.to_list(), s_row.cast(pl.String).to_list()
            if col_cols is not None:
                s_col = _dom_data[col_cols[i]].unique().sort()
                col_levels, col_text = s_col.to_list(), s_col.cast(pl.String).to_list()
            else:
                col_levels, col_text = None, []
            row_pos = {_norm_label(v, row_type): k for k, v in enumerate(row_text)}
            col_pos = {_norm_label(v, col_type): k for k, v in enumerate(col_text)}
            cell_rows.sort(
                key=lambda c: (row_pos.get(c.row, len(row_pos)), col_pos.get(c.col, len(col_pos)))
            )
            table = Table(
                row=row,
                col=col,
                estimates=cell_rows,
                stats=tbl_stats,
                row_levels=row_levels,
                col_levels=col_levels,
                alpha=alpha,
                metadata=metadata,
                findings=findings,
                share_of=share_of,
                units=_units.value.lower(),
                variance=variance_name,
            )
            runs.append((table, (cells_df, stats_df, compute_totals, _display_scale)))
        return runs

    def _ttest_batch(
        self,
        y: str,
        *,
        used: Sequence[Any],
        mean_h0: Number = 0.0,
        group: str | None = None,
        y_pair: str | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        alpha: float = 0.05,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        drop_nulls: bool = False,
    ) -> list[tuple[TTest, Any]] | None:
        """Run all M ``ttest`` imputations in one parallel Rust ``ttest_batch_rs`` call."""
        if y_pair is not None or drop_nulls or not isinstance(y, str):
            return None
        if group is not None and not isinstance(group, str):
            return None
        alpha = validate_alpha(alpha, where="Sample.categorical.ttest")
        _check_alternative(alternative, where="Sample.categorical.ttest")
        rep_kw = self._replication(method, where="Sample.categorical.ttest")
        group_labels = self._value_labels(group)
        pop_size = self._sample._design.pop_size if rep_kw is None else None

        by_name = {r.y: r for r in used}
        m = len(used[0].y_imputed)
        ys = list(by_name[y].y_imputed) if y in by_name else [y] * m
        groups = (
            (list(by_name[group].y_imputed) if group in by_name else [group] * m)
            if group is not None
            else None
        )
        if any(
            not (
                self._sample._data.schema[c].is_numeric()
                or self._sample._data.schema[c] == pl.Boolean
            )
            for c in ys
        ):
            return None
        extra_cols = list(
            dict.fromkeys(
                [
                    *_pop_size_columns(pop_size),
                    *[c for c in ys if c != y],
                    *[c for c in (groups or ()) if c != group],
                ]
            )
        )
        prep = prepare_data(
            self._sample,
            y=y,
            group=group,
            y_pair=None,
            by=by,
            where=where,
            extra_cols=extra_cols,
            drop_nulls=False,
            cast_y_float=True,
            select_columns=True,
            caller="Sample.categorical.ttest",
        )
        if rep_kw is not None:
            rep_kw = {**rep_kw, "rep_weight_cols": prep.rep_weight_cols}
        ttest_df, fpc_col, fpc_ssu_col = _with_fpc(prep.df, pop_size, prep)
        cast_exprs = [pl.col(c).cast(pl.Float64) for c in dict.fromkeys(ys) if c != prep.y_col]
        if groups is not None:
            cast_exprs.extend(pl.col(c).cast(pl.String) for c in dict.fromkeys(groups))
        if cast_exprs:
            ttest_df = ttest_df.with_columns(cast_exprs)

        y_arg_cols = [prep.y_col if c == y else c for c in ys]
        if rep_kw is not None:
            findings: list[Any] = []
            raw = rs.ttest_batch_rs(
                ttest_df,
                y_cols=y_arg_cols,
                weight_col=prep.weight_col,
                group_cols=groups,
                null_value=float(mean_h0),
                domain_col=prep.domain_col,
                domain_val=prep.domain_val,
                by_col=prep.by_col,
                **rep_kw,
            )
        else:
            findings = self._domain_findings(prep, ttest_df, where="Sample.categorical.ttest")
            raw = rs.ttest_batch_rs(
                ttest_df,
                y_cols=y_arg_cols,
                weight_col=prep.weight_col,
                group_cols=groups,
                strata_col=prep.strata_col,
                psu_col=prep.psu_col,
                ssu_col=prep.ssu_col,
                fpc_col=fpc_col,
                fpc_ssu_col=fpc_ssu_col,
                singleton_method=prep.singleton_method,
                null_value=float(mean_h0),
                **calib_kwargs(self._sample, ttest_df),
                domain_col=prep.domain_col,
                domain_val=prep.domain_val,
                by_col=prep.by_col,
            )

        if any(err is not None or frame is None for frame, err in raw):
            return None

        by_names = _by_names(by)
        by_lookup = _by_lookup(self._sample._data, _by_key(by))
        by_val_labels = self._by_value_labels(by)
        variance_name = self._variance_name(rep_kw)
        runs: list[tuple[TTest, Any]] = []
        for idx, (result_df, _) in enumerate(raw):
            assert result_df is not None
            g_col = groups[idx] if groups is not None else None
            group_lookup = level_lookup(self._sample._data, [g_col]) if g_col is not None else {}
            estimates: list[TTestEst] = []
            tests: list[TTestRow] = []
            levels = None
            for i in range(result_df.height):
                row_d = result_df.row(i, named=True)
                by_level = (
                    None
                    if by is None
                    else _as_tuple(by_lookup.get(row_d[prep.by_col], row_d[prep.by_col]))
                )
                ests, test, row_levels = _ttest_parts(
                    row_d,
                    alpha=alpha,
                    alternative=alternative,
                    by_level=by_level,
                    group_lookup=group_lookup,
                )
                estimates += ests
                tests.append(test)
                levels = levels or row_levels
            grp_obj = (
                None
                if group is None or levels is None
                else GroupLevels(var=group, levels=levels).labelled(group_labels)
            )
            runs.append(
                (
                    TTest(
                        y=y,
                        groups=grp_obj,
                        paired=False,
                        pair=None,
                        mean_h0=mean_h0,
                        alternative=alternative,
                        alpha=alpha,
                        variance=variance_name,
                        where=format_where_clause(where),
                        by=by_names,
                        estimates=estimates,
                        tests=tests,
                        findings=tuple(findings),
                        _by_labels=by_labels_present(
                            by_val_labels, by_names, (r.by_level for r in tests)
                        ),
                    ),
                    None,
                )
            )
        return runs

    def _ranktest_batch(
        self,
        y: str,
        *,
        used: Sequence[Any],
        group: str,
        score: Literal["kruskal-wallis", "vander-waerden", "median"] | None = None,
        score_fn: Callable[[np.ndarray, float], np.ndarray] | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        alpha: float = 0.05,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        drop_nulls: bool = False,
    ) -> list[tuple[RankTest, pl.DataFrame]] | None:
        """Run all M ``ranktest`` imputations in one parallel Rust ``ranktest_batch_rs`` call."""
        if (
            score_fn is not None
            or drop_nulls
            or not isinstance(y, str)
            or not isinstance(group, str)
        ):
            return None
        alpha = validate_alpha(alpha, where="Sample.categorical.ranktest")
        _check_alternative(alternative, where="Sample.categorical.ranktest")
        if _is_rank_score(method):
            return None
        rep_kw = self._replication(method, where="Sample.categorical.ranktest")
        group_labels = self._value_labels(group)
        by_labels = self._by_value_labels(by)
        _method = _normalize_rank_method(score if score is not None else "kruskal-wallis")
        score_method_str = {
            _RankScoreMethod.KRUSKAL_WALLIS: "wilcoxon",
            _RankScoreMethod.VANDER_WAERDEN: "vanderwaerden",
            _RankScoreMethod.MEDIAN: "median",
        }.get(_method, "wilcoxon")

        by_name = {r.y: r for r in used}
        m = len(used[0].y_imputed)
        ys = list(by_name[y].y_imputed) if y in by_name else [y] * m
        groups = list(by_name[group].y_imputed) if group in by_name else [group] * m
        if any(
            not (
                self._sample._data.schema[c].is_numeric()
                or self._sample._data.schema[c] == pl.Boolean
            )
            for c in ys
        ):
            return None

        pop_size = self._sample._design.pop_size if rep_kw is None else None
        extra_cols = list(
            dict.fromkeys(
                [
                    *_pop_size_columns(pop_size),
                    *[c for c in ys if c != y],
                    *[c for c in groups if c != group],
                ]
            )
        )
        prep = prepare_data(
            self._sample,
            y=y,
            group=group,
            by=by,
            where=where,
            extra_cols=extra_cols,
            drop_nulls=False,
            cast_y_float=True,
            select_columns=True,
            caller="Sample.categorical.ranktest",
        )
        if rep_kw is not None:
            rep_kw = {**rep_kw, "rep_weight_cols": prep.rep_weight_cols}
        rank_df, fpc_col, fpc_ssu_col = _with_fpc(prep.df, pop_size, prep)
        cast_exprs = [pl.col(c).cast(pl.Float64) for c in dict.fromkeys(ys) if c != prep.y_col]
        if cast_exprs:
            rank_df = rank_df.with_columns(cast_exprs)

        y_arg_cols = [prep.y_col if c == y else c for c in ys]
        if rep_kw is not None:
            findings: list[Any] = []
            raw = rs.ranktest_batch_rs(
                rank_df,
                y_cols=y_arg_cols,
                group_cols=groups,
                weight_col=prep.weight_col,
                score_method=score_method_str,
                domain_col=prep.domain_col,
                domain_val=prep.domain_val,
                by_col=prep.by_col,
                **rep_kw,
                return_cov=True,
            )
        else:
            findings = self._domain_findings(prep, rank_df, where="Sample.categorical.ranktest")
            raw = rs.ranktest_batch_rs(
                rank_df,
                y_cols=y_arg_cols,
                group_cols=groups,
                weight_col=prep.weight_col,
                strata_col=prep.strata_col,
                psu_col=prep.psu_col,
                ssu_col=prep.ssu_col,
                fpc_col=fpc_col,
                fpc_ssu_col=fpc_ssu_col,
                score_method=score_method_str,
                singleton_method=prep.singleton_method,
                **calib_kwargs(self._sample, rank_df),
                domain_col=prep.domain_col,
                domain_val=prep.domain_val,
                by_col=prep.by_col,
                return_cov=True,
            )

        if any(err is not None or frame is None for frame, err in raw):
            return None

        by_names = _by_names(by)
        by_lookup = _by_lookup(self._sample._data, _by_key(by))
        variance_name = self._variance_name(rep_kw)
        base_mask = pl.col(prep.weight_col).cast(pl.Float64) > 0
        if prep.domain_col is not None and prep.domain_col in prep.df.columns:
            base_mask = base_mask & (pl.col(prep.domain_col) == prep.domain_val)

        runs: list[tuple[RankTest, pl.DataFrame]] = []
        for idx, (result_df, _) in enumerate(raw):
            assert result_df is not None
            g_col = groups[idx]
            group_lookup = level_lookup(self._sample._data, [g_col])
            g_dtype = prep.df.schema[g_col]
            g_key = float if (g_dtype.is_integer() or g_dtype.is_float()) else None

            def _active(by_level: object = None) -> list[Category]:
                mask = base_mask
                if by_level is not None and prep.by_col is not None:
                    mask = mask & (pl.col(prep.by_col).cast(pl.String) == str(by_level))
                vals = (
                    prep.df.filter(mask)
                    .get_column(g_col)
                    .drop_nulls()
                    .cast(pl.String)
                    .unique()
                    .to_list()
                )
                return [group_lookup.get(v, v) for v in sorted(vals, key=g_key)]

            all_levels = _active()
            tests = []
            for i in range(result_df.height):
                row_d = result_df.row(i, named=True)
                by_level = None
                levels = all_levels
                if by is not None:
                    raw_by = row_d[prep.by_col]
                    by_level = _as_tuple(by_lookup.get(raw_by, raw_by))
                    levels = _active(raw_by)
                    levels = levels if len(levels) >= 2 else all_levels
                tests.append(
                    _rank_row(
                        row_d,
                        levels=levels,
                        alpha=alpha,
                        alternative=alternative,
                        by_level=by_level,
                    )
                )
            runs.append(
                (
                    RankTest(
                        y=y,
                        group=group,
                        levels=tuple(all_levels),
                        level_labels=_level_labels(group_labels, all_levels),
                        score=_SCORE_VALUES[_method],
                        alternative=alternative,
                        alpha=alpha,
                        variance=variance_name,
                        where=format_where_clause(where),
                        by=by_names,
                        tests=tests,
                        findings=tuple(findings),
                        _by_labels=by_labels_present(
                            by_labels, by_names, (r.by_level for r in tests)
                        ),
                    ),
                    result_df,
                )
            )
        return runs

    def _conditional_cells(
        self,
        row: str,
        col: str,
        *,
        share_of: str,
        scale: float,
        **prop_kw: Any,
    ) -> tuple[list[CellEst], tuple]:
        """Row (or column) shares as ``prop(col, by=row)`` (or the reverse) estimates."""
        y, by = (col, row) if share_of == "row" else (row, col)
        est = self._sample.estimation.prop(y, by=by, **prop_kw)
        params = list(cast("Estimate", est).estimates)

        def text(values: list) -> list[str]:
            s = pl.Series(values)
            return [_norm_label(v, s.dtype) for v in s.cast(pl.String).to_list()]

        y_text = text([p.y_level for p in params])
        by_text = text([p.by_level[0] if p.by_level else None for p in params])
        rows, cols = (by_text, y_text) if share_of == "row" else (y_text, by_text)
        cells = [
            CellEst(
                row=r,
                col=c,
                est=float(p.est) * scale,
                se=float(p.se) * scale,
                cv=float(p.cv),
                lci=float(p.lci) * scale,
                uci=float(p.uci) * scale,
                n=p.n,
                fmi=p.fmi,
            )
            for r, c, p in zip(rows, cols, params)
        ]
        return cells, tuple(cast("Estimate", est).findings)

    # ════════════════════════════════════════════════════════════════════════
    # T-TEST: Main entry point (Rust backend)
    # ════════════════════════════════════════════════════════════════════════

    def _domain_findings(self, prep, df: pl.DataFrame, *, where: str) -> list:
        """The domain-singleton findings of a t-test or rank test: its domain
        is ``where=`` crossed with the ``by=`` level (the groups compared are
        not domains, as in R's ``svyttest`` on a subset)."""
        mask = (
            pl.col(prep.domain_col).cast(pl.Utf8) == str(prep.domain_val)
            if prep.domain_col
            else None
        )
        return domain_singleton_findings(
            self._sample,
            df,
            strata_col=prep.strata_col,
            psu_col=prep.psu_col,
            by_col=prep.by_col,
            by_cols=prep.by_cols,
            mask=mask,
            where=where,
        )

    @reports_findings
    @accounts_for_imputation
    def ttest(
        self,
        y: str,
        *,
        mean_h0: Number = 0,
        group: str | None = None,
        y_pair: str | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        alpha: float = 0.05,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        drop_nulls: bool = False,
    ) -> TTest:
        """
        Perform a design-based t-test.

        Args:
            y: Name of the continuous variable to test.
            mean_h0: Hypothesized mean (one-sample) or difference (two-sample). Default 0.
            group: Grouping variable for two-sample test. If None, performs one-sample test.
            y_pair: Second variable for paired t-test (computes y - y_pair).
            by: Domain variable(s): one row of ``tests`` (and of ``estimates``
                per group) for each of their levels.
            where: Subpopulation filter. Restricts the analysis to observations
                matching the condition. Accepts Polars expressions, dicts, or lists.
                Default None.
            method: Variance method. "taylor" (the default) is Taylor linearization;
                "replication" re-estimates the means (and their difference) with
                each replicate weight, as R's svyttest on a svrepdesign. The df
                is then the replicate df minus 1.
            alpha: Significance level for confidence intervals. Default 0.05.
            alternative: Alternative hypothesis. One of "two-sided", "less", "greater".
                Default "two-sided".
            drop_nulls: Exclude rows missing a value this call uses from the estimate;
                they keep their place in the variance. A missing stratum, PSU or
                weight raises. Default False.

        Returns:
            TTest: ``estimates`` (means), ``tests`` (difference and t), a row per domain.
        """
        alpha = validate_alpha(alpha, where="Sample.categorical.ttest")
        _check_alternative(alternative, where="Sample.categorical.ttest")
        rep_kw = self._replication(method, where="Sample.categorical.ttest")
        group_labels = self._value_labels(group)
        # The population-size column has to survive prepare_data's projection
        # for the FPC to be computable below.
        pop_size = self._sample._design.pop_size if rep_kw is None else None

        prep = prepare_data(
            self._sample,
            y=y,
            group=group,
            y_pair=y_pair,
            by=by,
            where=where,
            extra_cols=_pop_size_columns(pop_size),
            drop_nulls=drop_nulls,
            cast_y_float=True,
            select_columns=True,
            caller="Sample.categorical.ttest",
        )
        if rep_kw is not None:
            rep_kw = {**rep_kw, "rep_weight_cols": prep.rep_weight_cols}
        y_name = f"svy_{y}_minus_{y_pair}" if y_pair else y
        pair = (y, y_pair) if y_pair else None

        # FPC. prepare_data leaves this to each facade, and this one used to
        # skip it, so every t-test on a design with pop_size silently answered
        # the fpc-free question -- R's svyttest, which routes through svyglm on
        # the full design, applies it.
        ttest_df, fpc_col, fpc_ssu_col = _with_fpc(prep.df, pop_size, prep)

        with _test_groups(where="Sample.categorical.ttest"):
            if rep_kw is not None:
                findings = []
                result_df: pl.DataFrame = rs.ttest_rs(
                    ttest_df,
                    y_col=prep.y_col,
                    weight_col=prep.weight_col,
                    group_col=group,
                    null_value=float(mean_h0),
                    domain_col=prep.domain_col,
                    domain_val=prep.domain_val,
                    by_col=prep.by_col,
                    **rep_kw,
                )
            else:
                findings = self._domain_findings(prep, ttest_df, where="Sample.categorical.ttest")

                # Single Rust call — handles by-levels internally
                result_df = rs.ttest_rs(
                    ttest_df,
                    y_col=prep.y_col,
                    weight_col=prep.weight_col,
                    group_col=group,
                    strata_col=prep.strata_col,
                    psu_col=prep.psu_col,
                    ssu_col=prep.ssu_col,
                    fpc_col=fpc_col,
                    fpc_ssu_col=fpc_ssu_col,
                    singleton_method=prep.singleton_method,
                    null_value=float(mean_h0),
                    **calib_kwargs(self._sample, ttest_df),
                    domain_col=prep.domain_col,
                    domain_val=prep.domain_val,
                    by_col=prep.by_col,
                )

        # The kernel returns by and group levels as strings; restore the
        # source columns' types.
        by_names = _by_names(by)
        by_lookup = _by_lookup(self._sample._data, _by_key(by))
        group_lookup = level_lookup(self._sample._data, [group]) if group is not None else {}

        estimates: list[TTestEst] = []
        tests: list[TTestRow] = []
        levels = None
        for i in range(result_df.height):
            row = result_df.row(i, named=True)
            by_level = (
                None
                if by is None
                else _as_tuple(by_lookup.get(row[prep.by_col], row[prep.by_col]))
            )
            ests, test, row_levels = _ttest_parts(
                row,
                alpha=alpha,
                alternative=alternative,
                by_level=by_level,
                group_lookup=group_lookup,
            )
            estimates += ests
            tests.append(test)
            levels = levels or row_levels
        groups = (
            None
            if group is None or levels is None
            else GroupLevels(var=group, levels=levels).labelled(group_labels)
        )
        return TTest(
            y=y_name,
            groups=groups,
            paired=pair is not None,
            pair=pair,
            mean_h0=mean_h0,
            alternative=alternative,
            alpha=alpha,
            variance=self._variance_name(rep_kw),
            where=format_where_clause(where),
            by=by_names,
            estimates=estimates,
            tests=tests,
            findings=tuple(findings),
            _by_labels=by_labels_present(
                self._by_value_labels(by), by_names, (r.by_level for r in tests)
            ),
        )

    # ════════════════════════════════════════════════════════════════════════
    # RANKTEST: Main entry point (Rust backend)
    # ════════════════════════════════════════════════════════════════════════

    @reports_findings
    @accounts_for_imputation
    def ranktest(
        self,
        y: str,
        *,
        group: str,
        score: Literal["kruskal-wallis", "vander-waerden", "median"] | None = None,
        score_fn: Callable[[np.ndarray, float], np.ndarray] | None = None,
        by: str | Sequence[str] | None = None,
        where: WhereArg = None,
        method: Literal["taylor", "replication"] = "taylor",
        alpha: float = 0.05,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        drop_nulls: bool = False,
    ) -> RankTest:
        """
        Perform a design-based rank test.

        Implements Lumley & Scott (2013) methodology via the Rust backend.
        Automatically selects two-sample (Wilcoxon) or k-sample (Kruskal-Wallis)
        form based on the number of unique levels in ``group``.

        ``score`` names the rank score (``"kruskal-wallis"``,
        ``"vander-waerden"`` or ``"median"``); ``score_fn`` supplies one
        instead. With neither, the score is ``"kruskal-wallis"`` (Wilcoxon for
        two groups), R's ``svyranktest`` default. ``method`` is the variance method: ``"taylor"`` (the default)
        is Taylor linearization; ``"replication"`` re-totals the full-sample
        influence values with each replicate weight, as R's ``svyranktest``
        on a ``svrepdesign`` does (the ranks are not recomputed per
        replicate). Its df is the replicate df minus the number of groups
        less one. The two groups and the ``by`` levels show their value
        labels when they have any. ``drop_nulls`` excludes rows missing a value the test uses from the
        estimate; they keep their place in the variance. A missing stratum, PSU
        or weight raises.
        """
        alpha = validate_alpha(alpha, where="Sample.categorical.ranktest")
        _check_alternative(alternative, where="Sample.categorical.ranktest")
        from svy.errors import EstimationError

        # `method=` named the rank score before it named the variance method.
        if _is_rank_score(method):
            raise EstimationError.invalid_choice(
                where="Sample.categorical.ranktest",
                param="method",
                got=method,
                allowed=["taylor", "replication"],
                hint=f"The rank score is passed as score=: score={_score_label(method)!r}.",
            )

        # --- Validate score / score_fn ---
        if score is not None and score_fn is not None:
            raise EstimationError.not_applicable(
                where="ranktest",
                method="ranktest",
                reason="cannot specify both 'score' and 'score_fn'",
                param="score / score_fn",
                hint="Use one or the other.",
            )
        rep_kw = self._replication(method, where="Sample.categorical.ranktest")
        group_labels = self._value_labels(group)
        by_labels = self._by_value_labels(by)
        if score_fn is not None:
            return self._ranktest_custom_score(
                y=y,
                group=group,
                score_fn=score_fn,
                by=by,
                where=where,
                alpha=alpha,
                alternative=alternative,
                drop_nulls=drop_nulls,
                rep_kw=rep_kw,
                group_labels=group_labels,
                by_labels=by_labels,
            )

        # Normalize and map to Rust string
        _method = _normalize_rank_method(score if score is not None else "kruskal-wallis")
        score_method_str = {
            _RankScoreMethod.KRUSKAL_WALLIS: "wilcoxon",
            _RankScoreMethod.VANDER_WAERDEN: "vanderwaerden",
            _RankScoreMethod.MEDIAN: "median",
        }.get(_method, "wilcoxon")

        pop_size = self._sample._design.pop_size if rep_kw is None else None
        prep = prepare_data(
            self._sample,
            y=y,
            group=group,
            by=by,
            where=where,
            extra_cols=_pop_size_columns(pop_size),
            drop_nulls=drop_nulls,
            cast_y_float=True,
            select_columns=True,
            caller="Sample.categorical.ranktest",
        )
        if rep_kw is not None:
            rep_kw = {**rep_kw, "rep_weight_cols": prep.rep_weight_cols}
        rank_df, fpc_col, fpc_ssu_col = _with_fpc(prep.df, pop_size, prep)

        with _test_groups(where="Sample.categorical.ranktest"):
            if rep_kw is not None:
                findings = []
                result_df: pl.DataFrame = rs.ranktest_rs(
                    prep.df,
                    y_col=prep.y_col,
                    group_col=group,
                    weight_col=prep.weight_col,
                    score_method=score_method_str,
                    domain_col=prep.domain_col,
                    domain_val=prep.domain_val,
                    by_col=prep.by_col,
                    **rep_kw,
                    **self._cov_kw,
                )
            else:
                findings = self._domain_findings(
                    prep, rank_df, where="Sample.categorical.ranktest"
                )

                # Single Rust call — handles by-levels internally
                result_df = rs.ranktest_rs(
                    rank_df,
                    y_col=prep.y_col,
                    group_col=group,
                    weight_col=prep.weight_col,
                    strata_col=prep.strata_col,
                    psu_col=prep.psu_col,
                    ssu_col=prep.ssu_col,
                    fpc_col=fpc_col,
                    fpc_ssu_col=fpc_ssu_col,
                    score_method=score_method_str,
                    singleton_method=prep.singleton_method,
                    **calib_kwargs(self._sample, rank_df),
                    domain_col=prep.domain_col,
                    domain_val=prep.domain_val,
                    by_col=prep.by_col,
                    **self._cov_kw,
                )
        self._keep(result_df)

        by_names = _by_names(by)
        by_lookup = _by_lookup(self._sample._data, _by_key(by))
        group_lookup = level_lookup(self._sample._data, [group])

        # Group levels actually used by the Rust kernel: rows in-domain with
        # positive weight (mirrors prepare_two_sample_data in svy-rs
        # categorical/api.rs). Under `where=` out-of-domain rows survive with
        # zeroed weights, so deriving labels from all rows would report
        # excluded levels and mislabel the two-sample delta. The kernel orders
        # numeric levels by value and all others as sorted strings.
        def _active_group_levels(by_level: object = None) -> list[Category]:
            if group not in prep.df.columns:
                return []
            mask = pl.col(prep.weight_col).cast(pl.Float64) > 0
            if prep.domain_col is not None and prep.domain_col in prep.df.columns:
                mask = mask & (pl.col(prep.domain_col) == prep.domain_val)
            if by_level is not None and prep.by_col is not None:
                mask = mask & (pl.col(prep.by_col).cast(pl.String) == str(by_level))
            vals = (
                prep.df.filter(mask)
                .get_column(group)
                .drop_nulls()
                .cast(pl.String)
                .unique()
                .to_list()
            )
            dtype = prep.df.schema[group]
            key = float if (dtype.is_integer() or dtype.is_float()) else None
            return [group_lookup.get(v, v) for v in sorted(vals, key=key)]

        all_levels = _active_group_levels()
        tests = []
        for i in range(result_df.height):
            row = result_df.row(i, named=True)
            by_level = None
            levels = all_levels
            if by is not None:
                raw = row[prep.by_col]
                by_level = _as_tuple(by_lookup.get(raw, raw))
                # A by-group with fewer than two weighted groups comes back as a
                # NaN row over the frame's levels, so it is labelled with those.
                levels = _active_group_levels(raw)
                levels = levels if len(levels) >= 2 else all_levels
            tests.append(
                _rank_row(
                    row, levels=levels, alpha=alpha, alternative=alternative, by_level=by_level
                )
            )
        return RankTest(
            y=y,
            group=group,
            levels=tuple(all_levels),
            level_labels=_level_labels(group_labels, all_levels),
            score=_SCORE_VALUES[_method],
            alternative=alternative,
            alpha=alpha,
            variance=self._variance_name(rep_kw),
            where=format_where_clause(where),
            by=by_names,
            tests=tests,
            findings=tuple(findings),
            _by_labels=by_labels_present(by_labels, by_names, (r.by_level for r in tests)),
        )

    # ════════════════════════════════════════════════════════════════════════
    # RANKTEST: Custom score function support
    # ════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _compute_midranks(y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Compute estimated population mid-ranks.

        Matches R's:
            ii <- order(y)
            rankhat[ii] <- ave(cumsum(w[ii]) - w[ii]/2, factor(y[ii]))

        Returns (rankhat, N_hat) where N_hat = sum(w).
        """
        n = len(y)
        ii = np.argsort(y, kind="mergesort")
        y_sorted = y[ii]
        w_sorted = w[ii]

        cumw = np.cumsum(w_sorted)
        midrank_sorted = cumw - w_sorted / 2.0

        # Average over ties — vectorized with np.unique + np.bincount
        _, inverse, counts = np.unique(y_sorted, return_inverse=True, return_counts=True)
        group_sums = np.bincount(inverse, weights=midrank_sorted, minlength=len(counts))
        rankhat_sorted = (group_sums / counts)[inverse]

        rankhat = np.empty(n, dtype=np.float64)
        rankhat[ii] = rankhat_sorted
        N_hat = float(np.sum(w))
        return rankhat, N_hat

    def _ranktest_custom_score(
        self,
        y: str,
        group: str,
        score_fn: Callable[[np.ndarray, float], np.ndarray],
        by: str | Sequence[str] | None,
        where: WhereArg,
        alpha: float,
        alternative: str,
        drop_nulls: bool,
        rep_kw: dict | None,
        group_labels: ResolvedLabels | None,
        by_labels: dict[str, ResolvedLabels],
    ) -> RankTest:
        """
        Rank test with a custom score function.

        Computes weighted mid-ranks and applies score_fn in Python,
        then delegates to rs.ttest_rs on the scores as the y variable.
        With ``by``, ranks and scores are computed within each by-level,
        each level a row of the result's tests.

        A replication variance goes through rs.ranktest_rs instead, which
        re-totals the scores' influence values with each replicate as R's
        svyranktest does; replicating the t-test would refit the difference.
        """
        pop_size = self._sample._design.pop_size if rep_kw is None else None
        prep = prepare_data(
            self._sample,
            y=y,
            group=group,
            by=by,
            where=where,
            extra_cols=_pop_size_columns(pop_size),
            drop_nulls=drop_nulls,
            cast_y_float=True,
            select_columns=True,
            caller="Sample.categorical.ranktest",
        )
        if rep_kw is not None:
            rep_kw = {**rep_kw, "rep_weight_cols": prep.rep_weight_cols}
        y_arr = prep.df[prep.y_col].to_numpy().astype(np.float64)
        w_arr = prep.df[prep.weight_col].to_numpy().astype(np.float64)

        # prepare_data already zeroed weights for non-domain obs,
        # so w_arr > 0 correctly identifies domain-active observations.
        mask = w_arr > 0

        # Build full-length score column (0 for non-active rows). With by=,
        # each by-level is its own domain: ranks and scores are computed
        # within the level's active rows, matching the per-level tests the
        # Rust backend runs for the built-in methods.
        scores_full = np.zeros(len(y_arr), dtype=np.float64)
        if prep.by_col is not None:
            by_arr = prep.df[prep.by_col].cast(pl.String).to_numpy()
            for level in dict.fromkeys(by_arr[mask]):
                m = mask & (by_arr == level)
                rankhat, n_hat = self._compute_midranks(y_arr[m], w_arr[m])
                scores_full[m] = score_fn(rankhat, n_hat)
        else:
            rankhat, n_hat = self._compute_midranks(y_arr[mask], w_arr[mask])
            scores_full[mask] = score_fn(rankhat, n_hat)

        # Add scores as a column and use ttest_rs on scores ~ group
        score_col_name = "__svy_custom_rankscore__"
        df = prep.df.with_columns(pl.Series(name=score_col_name, values=scores_full))
        df, fpc_col, fpc_ssu_col = _with_fpc(df, pop_size, prep)

        with _test_groups(where="Sample.categorical.ranktest"):
            if rep_kw is not None:
                findings = []
                result_df: pl.DataFrame = rs.ranktest_rs(
                    df,
                    y_col=score_col_name,
                    group_col=group,
                    weight_col=prep.weight_col,
                    domain_col=prep.domain_col,
                    domain_val=prep.domain_val,
                    by_col=prep.by_col,
                    scores_given=True,
                    **rep_kw,
                )
                if "delta" in result_df.columns:
                    result_df = result_df.rename({"delta": "diff"})
            else:
                findings = self._domain_findings(prep, df, where="Sample.categorical.ranktest")

                result_df = rs.ttest_rs(
                    df,
                    y_col=score_col_name,
                    weight_col=prep.weight_col,
                    group_col=group,
                    strata_col=prep.strata_col,
                    psu_col=prep.psu_col,
                    ssu_col=prep.ssu_col,
                    fpc_col=fpc_col,
                    fpc_ssu_col=fpc_ssu_col,
                    singleton_method=prep.singleton_method,
                    null_value=0.0,
                    **calib_kwargs(self._sample, df),
                    domain_col=prep.domain_col,
                    domain_val=prep.domain_val,
                    by_col=prep.by_col,
                )

        by_names = _by_names(by)
        by_lookup = _by_lookup(self._sample._data, _by_key(by))
        group_lookup = level_lookup(self._sample._data, [group])

        tests = []
        for i in range(result_df.height):
            row = result_df.row(i, named=True)
            if row["type"] != "two-sample":
                raise EstimationError.not_applicable(
                    where="ranktest",
                    method="ranktest",
                    reason="Custom score_fn with more than 2 groups is not yet supported. "
                    "Use a built-in method for k-sample tests.",
                    param="score_fn",
                )
            by_level = None
            if by is not None:
                raw = row[prep.by_col]
                by_level = _as_tuple(by_lookup.get(raw, raw))
            levels = [group_lookup.get(row[k], row[k]) for k in ("level_0", "level_1")]
            row = {**row, "delta": row["diff"]}
            tests.append(
                _rank_row(
                    row, levels=levels, alpha=alpha, alternative=alternative, by_level=by_level
                )
            )
        all_levels = list(dict.fromkeys(v for r in tests for v in r.levels))
        return RankTest(
            y=y,
            group=group,
            levels=tuple(all_levels),
            level_labels=_level_labels(group_labels, all_levels),
            score=getattr(score_fn, "__name__", "custom"),
            alternative=alternative,
            alpha=alpha,
            variance=self._variance_name(rep_kw),
            where=format_where_clause(where),
            by=by_names,
            tests=tests,
            findings=tuple(findings),
            _by_labels=by_labels_present(by_labels, by_names, (r.by_level for r in tests)),
        )


_NUMERIC_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$")


def _norm_label(v: str, dtype: pl.DataType | None) -> str:
    """A level's text in the cells: a numeric column's '1.0' → '1', any other as it is."""
    if dtype is None or not dtype.is_numeric():
        return v
    s = v.strip()
    if _NUMERIC_RE.fullmatch(s):
        try:
            x = float(s)
            return str(int(x)) if x == int(x) else s
        except (ValueError, OverflowError):
            pass
    return s


def _cell_limits(
    est: np.ndarray, se: np.ndarray, t_crit: float | np.ndarray, *, totals: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Confidence limits of cells: Wald for totals, logit for proportions (0-1 scale)."""
    if totals:
        # Design-df t, as estimation.total: z is anti-conservative for few PSUs.
        return est - t_crit * se, est + t_crit * se
    valid = (est > 0) & (est < 1) & (se > 0)
    # Safe denominators for masked positions
    p = np.where(valid, est, 0.5)
    scale = np.where(valid, se / (p * (1.0 - p)), 0.0)
    logit = np.where(valid, np.log(p / (1.0 - p)), 0.0)
    # A zero SE gives the estimate itself; an undefined one gives no limits.
    other = np.where(np.isnan(se), np.nan, est)
    lci = np.where(valid, 1.0 / (1.0 + np.exp(-(logit - t_crit * scale))), other)
    uci = np.where(valid, 1.0 / (1.0 + np.exp(-(logit + t_crit * scale))), other)
    return lci, uci


def _by_names(by: str | Sequence[str] | None) -> tuple[str, ...] | None:
    if by is None:
        return None
    return (by,) if isinstance(by, str) else tuple(by)


def _as_tuple(level: Any) -> tuple[Any, ...]:
    """A domain's level as a test row carries it: one value per ``by`` variable."""
    return level if isinstance(level, tuple) else (level,)


def _p_value(t_stat: float, df: float, p_two_sided: float, alternative: str) -> float:
    """The kernel's two-sided p-value, or the one-sided one ``alternative`` asks for."""
    from scipy.stats import t as t_dist

    if alternative == "two-sided":
        return p_two_sided
    p_left = float(t_dist.cdf(t_stat, df))
    return p_left if alternative == "less" else 1 - p_left


def _ttest_parts(
    row: dict[str, Any],
    *,
    alpha: float,
    alternative: str,
    by_level: tuple[Any, ...] | None,
    group_lookup: dict[str, Any],
) -> tuple[list[TTestEst], TTestRow, tuple[Any, Any] | None]:
    """A kernel row's estimates, its test, and the two group levels (None for one sample)."""
    from scipy.stats import t as t_dist

    t_stat, df_val = row["t"], row["df"]
    t_crit = float(t_dist.ppf(1 - alpha / 2, df_val))
    diff, se = row["diff"], row["se"]
    test = TTestRow(
        by_level=by_level,
        diff=diff,
        se=se,
        lci=diff - t_crit * se,
        uci=diff + t_crit * se,
        t=t_stat,
        df=df_val,
        p_value=_p_value(t_stat, df_val, row["p_value"], alternative),
    )

    def est(level: Any, value: float, value_se: float, n: int | None) -> TTestEst:
        return TTestEst(
            by_level=by_level,
            group_level=level,
            est=value,
            se=value_se,
            cv=abs(value_se / value) if value != 0 else float("nan"),
            lci=value - t_crit * value_se,
            uci=value + t_crit * value_se,
            n=n,
        )

    if row["type"] == "one-sample":
        return [est(None, row["estimate"], se, row.get("n"))], test, None
    levels = (
        group_lookup.get(row["level_0"], row["level_0"]),
        group_lookup.get(row["level_1"], row["level_1"]),
    )
    ests = [
        est(levels[0], row["mean_0"], row["se_0"], row.get("n_0")),
        est(levels[1], row["mean_1"], row["se_1"], row.get("n_1")),
    ]
    return ests, test, levels


def _rank_row(
    row: dict[str, Any],
    *,
    levels: Sequence[Any],
    alpha: float,
    alternative: str,
    by_level: tuple[Any, ...] | None,
) -> RankTestRow:
    """A kernel row as a rank test's row: a t test of two groups, an F test of more."""
    from scipy.stats import t as t_dist

    if row["type"] != "two-sample":
        return RankTestRow(
            by_level=by_level,
            levels=tuple(levels),
            f=row["f_stat"],
            df_num=float(row["ndf"]),
            df_den=row["ddf"],
            p_value=row["p_value"],
        )
    delta, se, t_stat, df_val = row["delta"], row["se"], row["t"], row["df"]
    t_crit = float(t_dist.ppf(1 - alpha / 2, df_val))
    return RankTestRow(
        by_level=by_level,
        levels=tuple(levels[:2]),
        diff=delta,
        se=se,
        lci=delta - t_crit * se,
        uci=delta + t_crit * se,
        t=t_stat,
        df=df_val,
        p_value=_p_value(t_stat, df_val, row["p_value"], alternative),
    )


def _level_labels(labels: ResolvedLabels | None, levels: Sequence[Any]) -> tuple[str, ...] | None:
    return None if labels is None else tuple(labels.display(v, levels=levels) for v in levels)


_SCORE_VALUES = {
    _RankScoreMethod.KRUSKAL_WALLIS: "kruskal-wallis",
    _RankScoreMethod.VANDER_WAERDEN: "vander-waerden",
    _RankScoreMethod.MEDIAN: "median",
}


def _check_share_of(share_of: Any, *, col: str | None, units: Any, count_total: Any) -> None:
    where = "Sample.categorical.tabulate"
    if share_of not in ("total", "row", "col"):
        raise EstimationError.invalid_choice(
            where=where, param="share_of", got=share_of, allowed=["total", "row", "col"]
        )
    if share_of == "total":
        return
    if col is None:
        raise EstimationError.not_applicable(
            where=where,
            method=f"share_of={share_of!r}",
            reason="row and column shares need a two-way table",
            param="share_of",
            hint="Pass col=, or use share_of='total'.",
        )
    if _normalize_units(units) is _TableUnits.COUNT or count_total is not None:
        raise EstimationError.not_applicable(
            where=where,
            method=f"share_of={share_of!r}",
            reason="a count does not depend on what it is a share of",
            param="share_of",
            hint="Use units='proportion' or 'percent' with row or column shares.",
        )
