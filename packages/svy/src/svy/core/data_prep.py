# src/svy/core/data_prep.py
"""
Unified data preparation for all svy Rust backend calls.

Centralizes the common operations that every public API (estimation and
categorical) needs before calling Rust:

  1. Column selection (only needed columns for efficiency)
  2. Missing value handling (drop or assert)
  3. Concatenated design columns (stratum, psu, ssu, by)
  4. Paired difference (y - y_pair)
  5. Weight column creation (if no design weight)
  6. Type casting (y→Float64, strata/psu→String)
  7. Singleton filtering
  8. FPC column computation
  10. Where clause → domain column + zero weights (main AND replicate)
      for non-domain observations

Both ``estimation.base.Estimation`` and ``categorical.base.Categorical``
call :func:`prepare_data` rather than maintaining their own prep logic.
"""

from __future__ import annotations

import logging

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Mapping, Sequence, cast

import polars as pl
import polars.selectors as cs

from svy.core.constants import SVY_OWN_PREFIX, key_col
from svy.core.imputed import refuse_imputed
from svy.core.singleton import taylor_singleton_method
from svy.core.types import WhereArg
from svy.errors import Code, DataError, DesignWarning
from svy.utils.checks import any_missing, assert_no_missing, drop_missing
from svy.utils.helpers import _colspec_to_list


if TYPE_CHECKING:
    from svy.core.sample import Sample

log = logging.getLogger(__name__)

# ── Phase C: cached integer design-code columns ─────────────────────────────
# Hidden UInt32 columns that are bijective with the string design labels. The
# Rust variance/df kernels re-densify them (first-appearance order) to exactly
# the partition the string labels would produce, so results are bit-identical
# but the per-call string hashing is replaced by cheap integer densification.
# Built once per Sample data version and reused across estimation calls.
_STRATUM_CODE = "__svy_stratum_code__"
_PSU_CODE = "__svy_psu_code__"
_SSU_CODE = "__svy_ssu_code__"

_ANALYSIS_MISSING_HINT = (
    "Set drop_nulls=True to exclude those rows from the estimate; "
    "they keep their place in the variance."
)
_DESIGN_MISSING_HINT = (
    "A row without its stratum, PSU or weight has no place in the design, even with "
    "drop_nulls=True: fill those values or remove the rows (wrangling.filter_records) "
    "before estimating."
)


def _code_expr(cols: list[str], alias: str) -> pl.Expr:
    """Factorize one design group to UInt32 codes; nulls form their own group
    (code 0), as in the string keys."""
    cols = list(dict.fromkeys(cols))  # a PSU may repeat its stratum column
    key = pl.col(cols[0]) if len(cols) == 1 else pl.struct(cols)
    return key.rank("dense").fill_null(0).cast(pl.UInt32).alias(alias)


def _get_design_codes(sample: Sample, design) -> dict[str, pl.Series] | None:
    """Full-data UInt32 design codes, cached on the Sample per data version.

    - stratum code: factorizes the stratum column(s).
    - psu code: factorizes the (stratum + psu) columns, so PSU labels reused
      across strata become distinct PSUs (matches the Rust pair-nesting).
    - ssu code: factorizes the ssu column(s).

    Returns ``None`` when the design has neither stratum nor psu (nothing to
    factorize). The codes are full-length (unfiltered) so callers can attach
    them before row filtering and let them filter along.
    """
    strat_cols = _colspec_to_list(design.stratum) if design.stratum else []
    psu_cols = _colspec_to_list(design.variance_psu) if design.variance_psu else []
    ssu_cols = _colspec_to_list(design.ssu) if design.ssu else []
    if not strat_cols and not psu_cols:
        return None

    version = getattr(sample, "_data_version", None)
    cached = getattr(sample, "_design_codes_cache", None)
    if cached is not None and cached[0] == version:
        return cached[1]

    data = sample._data

    exprs: list[pl.Expr] = []
    key_to_name: dict[str, str] = {}
    if strat_cols:
        exprs.append(_code_expr(strat_cols, _STRATUM_CODE))
        key_to_name["stratum"] = _STRATUM_CODE
    if psu_cols:
        exprs.append(_code_expr(strat_cols + psu_cols, _PSU_CODE))
        key_to_name["psu"] = _PSU_CODE
    if ssu_cols:
        exprs.append(_code_expr(ssu_cols, _SSU_CODE))
        key_to_name["ssu"] = _SSU_CODE

    code_df = cast(pl.DataFrame, data).select(exprs)
    codes = {key: code_df[name] for key, name in key_to_name.items()}
    sample._design_codes_cache = (version, codes)
    return codes


# Cache for design._specified_fields() keyed on id(design).
# Stores (design_obj, data_version, fields). The held design_obj reference
# catches CPython id-reuse (a new design reusing a freed id), and the
# data_version — globally unique per Sample mutation — catches the case where
# the same design object persists while the underlying data columns change.
# Bounded: cleared when it exceeds _DESIGN_FIELDS_CACHE_MAX so long-lived
# processes creating many Samples don't pin Design objects forever.
_design_fields_cache: dict[int, tuple] = {}
_DESIGN_FIELDS_CACHE_MAX = 512

# Records whether a weight-adjustment record still describes the data in hand,
# keyed the same way as the design-fields cache. Its job is to make the
# invalidation warning fire ONCE per data/design rebind rather than on every
# estimate: without that it would be unusable noise, and a warning people mute
# is the same as no warning at all.
_calib_valid_cache: dict[int, tuple] = {}

# Snapshot of the calibrated weight taken BEFORE `where` zeroing. R keeps the
# full-sample weights on `postStrata` and zeroes only the design weights, so its
# cell means are unaffected by a subpopulation filter. svy zeroes the weight
# column itself, which would leave the sweep dividing by zero, so the
# pre-zeroing values are carried alongside under this name.
CALIB_NEW_WGT_COL = "__svy_calib_new_wgt__"

# Internal column name for the materialized where-clause boolean mask.
# Created and dropped within prepare_data; never exposed to the caller.
_MASK_COL = "__svy_where_mask__"

# Internal Float64 domain-mask column (1.0 inside the `where=` domain, 0.0
# outside). Emitted instead of zeroing R replicate columns when
# ``domain_mask_for_replication=True``; the Rust replicate kernels apply it on
# the fly. Carried through to Rust (not dropped), so it stays namespaced.
_DOMAIN_MASK_COL = "__svy_domain_mask__"

# The weights, when the design's weight column is also an analysis variable.
_WGT_COL = "__svy_wgt__"

# The same, for a replicate weight.
_REP_WGT_COL = "__svy_rep_wgt_{}__"

# Boolean `where` predicate handed back when ``apply_where=False``.
_WHERE_COL = "__svy_where_domain__"


# ═══════════════════════════════════════════════════════════════════════
# Return type
# ═══════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class PreparedData:
    """Result of :func:`prepare_data`."""

    df: pl.DataFrame
    y_col: str
    weight_col: str
    # Not always the design's names: one that is also a variable is copied.
    rep_weight_cols: list[str] = field(default_factory=list)
    strata_col: str | None = None
    psu_col: str | None = None
    ssu_col: str | None = None
    fpc_col: str | None = None
    fpc_ssu_col: str | None = None
    domain_col: str | None = None
    domain_val: str | None = None
    domain_mask_col: str | None = None
    where_col: str | None = None
    by_col: str | None = None
    by_cols: list[str] = field(default_factory=list)
    singleton_method: str | None = None


# ═══════════════════════════════════════════════════════════════════════
# Kernel level strings → source values
# ═══════════════════════════════════════════════════════════════════════

# How a null grouping value, and the join between several ``by`` columns, are
# spelled in the string key the kernel groups on (Sample._concatenate_cols).
NULL_LEVEL = "__Null__"
BY_KEY_SEP = "__by__"


def level_lookup(data: pl.DataFrame | pl.LazyFrame, cols: Sequence[str]) -> dict[str, object]:
    """Map the level strings the kernel returns back to the source values.

    The kernel groups on strings, so levels come back as text. Matching each
    string against the column's own unique values (rather than parsing it)
    restores ints, floats, bools, dates and categories exactly. Several
    ``cols`` map their joined key to a tuple; a null maps to ``None``.

    A response column may also be cast before the kernel sees it -- to
    Float64 for ``as_factor`` estimates, to Int64 for proportions of
    integer-valued floats -- so those spellings are mapped too. The plain
    spelling wins wherever two would collide.

    Returns an empty dict when a column is missing from ``data``.
    """
    cols = list(cols)
    if not cols or any(c not in data.collect_schema().names() for c in cols):
        return {}
    if isinstance(data, pl.DataFrame) and len(cols) == 1:
        # Several times cheaper than a frame-level unique on string columns.
        uniq = data.get_column(cols[0]).unique().to_frame()
    else:
        uniq = data.select(cols).unique()
        if isinstance(uniq, pl.LazyFrame):
            uniq = uniq.collect()

    if len(cols) > 1:
        keys = uniq.select(
            pl.concat_str(
                [pl.col(c).cast(pl.Utf8).fill_null(NULL_LEVEL) for c in cols],
                separator=BY_KEY_SEP,
            )
        ).to_series()
        return dict(zip(keys.to_list(), uniq.rows()))

    col = pl.col(cols[0])
    dtype = uniq.schema[cols[0]]
    forms = [col.cast(pl.Utf8).fill_null(NULL_LEVEL)]
    if dtype.is_numeric() or dtype == pl.Boolean:
        forms.append(col.cast(pl.Float64).cast(pl.Utf8))
    if dtype.is_float() or dtype.is_decimal():
        forms.append(
            pl.when(col == col.floor()).then(col.cast(pl.Int64, strict=False)).cast(pl.Utf8)
        )
    values = uniq.get_column(cols[0]).to_list()
    lookup: dict[str, object] = {}
    for keys in uniq.select([f.alias(f"k{i}") for i, f in enumerate(forms)]).iter_columns():
        for k, v in zip(keys.to_list(), values):
            if k is not None:
                lookup.setdefault(k, v)
    return lookup


# ═══════════════════════════════════════════════════════════════════════
# Where-clause column extraction
# ═══════════════════════════════════════════════════════════════════════


def extract_where_cols(where: WhereArg) -> list[str]:
    """Extract column names referenced by a where clause.

    Handles all WhereArg forms:
    - None → []
    - Mapping[str, Any] (dict) → list of keys
    - pl.Expr → expr.meta.root_names()
    - HasExpr (svy.col wrapper) → unwrap ._e then root_names()
    - Sequence[ExprLike] → union of all root_names()
    """
    if where is None:
        return []

    # Dict form: {"sex": 2, "region": "North"}
    if isinstance(where, Mapping):
        return list(where.keys())

    # svy Expr wrapper (HasExpr protocol): unwrap to pl.Expr
    if hasattr(where, "_e"):
        where = where._e

    # Single Polars expression
    if isinstance(where, pl.Expr):
        try:
            return where.meta.root_names()
        except Exception:
            return []

    # Sequence of expressions (combined by AND)
    if isinstance(where, Sequence) and not isinstance(where, (str, bytes)):
        cols: list[str] = []
        for w in where:
            if hasattr(w, "_e"):
                w = w._e
            if isinstance(w, pl.Expr):
                try:
                    cols.extend(w.meta.root_names())
                except Exception:
                    pass
            elif isinstance(w, Mapping):
                cols.extend(w.keys())
        return cols

    return []


# ═══════════════════════════════════════════════════════════════════════
# Replicate-weight column resolution
# ═══════════════════════════════════════════════════════════════════════


def _resolve_rep_weight_cols(data: pl.DataFrame, design) -> list[str]:
    """Resolve replicate weight column names from the design.

    Operates on raw data + design with no dependency on an Estimation
    instance. Caches the result on ``rep_wgts._cached_cols`` so repeated
    calls within the same Sample lifetime are O(1).

    Mirrors the logic in ``svy.estimation.replication.get_rep_weight_cols``;
    that function may delegate to this helper to avoid duplication.
    """
    rw = getattr(design, "rep_wgts", None)
    if rw is None:
        return []

    cached = getattr(rw, "_cached_cols", None)
    if cached is not None:
        return cached

    data_cols = data.columns

    if rw.prefix:
        # The spec's own columns (prefix + 1..n_reps, padding and casing
        # resolved against the data), never whatever matches a pattern: a
        # regex absorbed look-alikes such as 'w2023' or 'W1' into the set.
        cols = rw.columns_from_data(data_cols)
        present = set(data_cols)
        missing = [c for c in cols if c not in present]
        if missing:
            raise DataError.missing_columns(
                where="core.data_prep", param="rep_wgts", missing=missing, available=data_cols
            )
    elif hasattr(rw, "wgts") and rw.wgts:
        # First-occurrence wins on case-insensitive collision.
        lower_index: dict[str, str] = {}
        for c in data_cols:
            lower_index.setdefault(c.lower(), c)

        cols = []
        missing = []
        for name in list(rw.wgts):
            actual = lower_index.get(name.lower())
            if actual is None:
                missing.append(name)
            else:
                cols.append(actual)
        if missing:
            raise ValueError(
                f"Replicate weight columns not found (case-insensitive match): "
                f"{missing}. Available columns: {data_cols}"
            )
    else:
        cols = []

    try:
        rw._cached_cols = cols
    except Exception:
        # rep_wgts may be frozen or otherwise non-mutable; cache miss is fine.
        pass
    return cols


# ═══════════════════════════════════════════════════════════════════════
# Main data preparation function
# ═══════════════════════════════════════════════════════════════════════


def check_columns(data_columns: list[str], **roles: Sequence[str | None]) -> None:
    present = set(data_columns)
    for param, cols in roles.items():
        missing = [c for c in cols if c is not None and c not in present]
        if missing:
            raise DataError.missing_columns(
                where="core.data_prep",
                param=param,
                missing=missing,
                available=[c for c in data_columns if not c.startswith(SVY_OWN_PREFIX)],
            )


def _require_numeric(df: pl.DataFrame, col: str, *, param: str) -> None:
    dtype = df.schema[col]
    if dtype.is_numeric() or dtype in (pl.Boolean, pl.Null):
        return
    raise DataError.TypeError(
        title="Column is not numeric",
        detail=f"'{col}' is {dtype}; {param} must be numeric here.",
        code=Code.COLUMN_NOT_NUMERIC,
        where="core.data_prep",
        param=param,
        expected="a numeric column",
        got=str(dtype),
        hint="prop() and tabulate() take categorical variables; "
        "sample.wrangling.cast() converts numbers stored as text.",
    )


def decimals_to_float(df: pl.DataFrame) -> pl.DataFrame:
    """``df`` with its Decimal columns as Float64."""
    # The extension cannot import a frame that holds a Decimal, even in a column it does not read.
    return df.with_columns(cs.decimal().cast(pl.Float64))


def prepare_data(
    sample: Sample,
    *,
    y: str,
    x: str | None = None,
    group: str | None = None,
    y_pair: str | None = None,
    by: str | Sequence[str] | None = None,
    where: WhereArg = None,
    extra_cols: list[str] | None = None,
    null_zero_cols: list[str] | None = None,
    drop_nulls: bool,
    cast_y_float: bool,
    select_columns: bool,
    domain_mask_for_replication: bool = False,
    factor_y: bool = False,
    apply_where: bool = True,
    keep_decimals: bool = False,
    caller: str = "core.data_prep",
) -> PreparedData:
    """
    Unified data preparation for all Rust backend calls.

    Parameters
    ----------
    sample : Sample
        The survey sample object.
    y : str
        Primary variable name.
    x : str | None
        Secondary variable (e.g. denominator for ratio estimation).
    group : str | None
        Grouping variable (two-sample tests).
    y_pair : str | None
        Second variable for paired tests.
    by : str | Sequence[str] | None
        Domain / stratification variable(s).
    where : WhereArg
        Subpopulation filter.
    extra_cols : list[str] | None
        Additional columns to include (e.g. col for tabulate).
    drop_nulls : bool
        If True, drop rows with missing values. Required — must be explicit.
    cast_y_float : bool
        If True, cast y to Float64. Set False for categorical y (tabulate). Required — must be explicit.
    select_columns : bool
        If True, select only needed columns for efficiency. Required — must be explicit.
    factor_y : bool
        Categorical y (``as_factor``): with ``drop_nulls``, a missing y makes the
        row out-of-domain like a numeric y does, and stays null (NaN/inf become
        null) so it is not read as a level.
    apply_where : bool
        False when the caller builds its own domain from ``where`` (GLM):
        ``where`` then only scopes the null check, and its predicate comes
        back as ``where_col``, evaluated on the uncast columns.
    keep_decimals : bool
        True when the caller reads levels from the frame and builds its own
        for the kernel (GLM).
    caller : str
        The method an error on an imputed variable names.

    Returns
    -------
    PreparedData
        Dataclass with all prepared data and column names.
    """
    # ── Materialize ──────────────────────────────────────────────────────
    # Derived design state (singleton variance columns) first: it may rebind
    # the data or design.
    _sync = getattr(sample, "_sync_parts", None)
    if _sync is not None:
        _sync()
    _contiguous = getattr(sample, "_contiguous_data", None)
    local_data: pl.DataFrame = _contiguous() if _contiguous is not None else sample._data
    design = sample._design

    # ── Phase C: cached integer design codes ────────────────────────────
    # The (cached, full-data) UInt32 stratum/psu/ssu codes are attached below,
    # BEFORE any row filtering so they filter along with the data; the Rust
    # kernel then densifies the filtered subset, matching the string path
    # bit-for-bit. Skipped when singleton variance columns take over the
    # design (that path keeps its own string columns).
    _sr_early = getattr(sample, "_singleton_result", None)
    _use_codes = not (_sr_early and _sr_early.config and _sr_early.config.var_stratum_col)
    _design_codes = _get_design_codes(sample, design) if _use_codes else None

    # ── Resolve replicate weight columns (cached on design.rep_wgts) ─────
    # These must be carried through `needed` so they survive select_columns,
    # and they must be zeroed alongside the main weight when `where` is set.
    # Empty list for Taylor-linearization designs.
    rep_weight_cols: list[str] = _resolve_rep_weight_cols(local_data, design)

    # ── Build analysis-relevant column list ─────────────────────────────
    # This list is ALWAYS built, regardless of select_columns, because:
    #   1. drop_nulls/assert_no_missing should only check columns involved
    #      in the analysis, not every column in the dataset.
    #   2. select_columns controls whether the dataframe is subsetted for
    #      efficiency — it should never change analytical results.
    needed = [y]
    if x:
        needed.append(x)
    if y_pair:
        needed.append(y_pair)
    if group:
        needed.append(group)
    if isinstance(by, str):
        needed.append(by)
    elif isinstance(by, (list, tuple)):
        needed.extend(by)
    if extra_cols:
        needed.extend(extra_cols)
    _variables = set(needed)
    where_cols = extract_where_cols(where)
    needed.extend(where_cols)
    refuse_imputed(sample, needed, where=caller)
    check_columns(
        local_data.columns,
        y=[y],
        x=[x],
        y_pair=[y_pair],
        group=[group],
        by=_colspec_to_list(by),
        where=where_cols,
        columns=extra_cols or [],
    )
    key = id(design)
    data_version = getattr(sample, "_data_version", None)
    cached = _design_fields_cache.get(key)
    if cached is None or cached[0] is not design or cached[1] != data_version:
        fields = design._specified_fields(data_columns=local_data.columns)
        if len(_design_fields_cache) >= _DESIGN_FIELDS_CACHE_MAX:
            _design_fields_cache.clear()
        _design_fields_cache[key] = (design, data_version, fields)
    else:
        fields = cached[2]
    needed.extend(fields)
    # Include singleton variance/exclude columns if present in data
    _sr_pre = getattr(sample, "_singleton_result", None)
    _sc_pre = _sr_pre.config if _sr_pre else None
    _singleton_check_cols: list[str] = []
    if _sc_pre:
        for _col in [_sc_pre.var_stratum_col, _sc_pre.var_psu_col, _sc_pre.var_exclude_col]:
            if _col and _col in local_data.columns:
                needed.append(_col)
                _singleton_check_cols.append(_col)
    # Carry replicate weights through column selection.
    # Without this, ``select_columns=True`` would drop them before the where
    # block can zero them out, leaving downstream Rust calls with full-sample
    # replicate weights and the wrong variance.
    needed.extend(rep_weight_cols)

    # Carry the weight-adjustment record's columns through selection so the
    # variance sweep can read them. They are deliberately NOT null-checked: a
    # snapshotted cells column is null exactly where a row fell outside the
    # adjustment, which is information, not missing data.
    _rec = getattr(design, "wgt_adjustment", None)
    calib_cols: list[str] = []
    if _rec is not None and _rec.is_variance_consumed:
        for _c in (_rec.prev_wgt, *(_rec.cells or ()), *(_rec.aux or ())):
            if _c in local_data.columns:
                calib_cols.append(_c)
    needed.extend(calib_cols)
    needed = sample._dedup_preserve_order(needed)

    # ── Column selection (optional optimization) and design codes ────────
    # Selecting before the missing handling leaves the same rows: it reads
    # only `needed` columns. One query either way.
    _code_series = list(_design_codes.values()) if _design_codes else []
    if select_columns:
        local_data = local_data.select([*needed, *_code_series])
    elif _code_series:
        local_data = local_data.with_columns(_code_series)
    needed.extend(s.name for s in _code_series)

    # ── Missing handling ─────────────────────────────────────────────────
    # Only analysis-relevant columns are checked. Replicate weights are checked
    # with the variance method that uses them (core.variance_method); one that
    # is itself a variable is checked here like any other.
    #
    # Design fields and singleton helpers must be complete, drop_nulls or
    # not: a row with no stratum, PSU or weight has no place in the design,
    # and deleting it would change the variance behind the user's back.
    #
    # With drop_nulls=True, the other missing values (null/NaN/±inf) fall in
    # two classes:
    #   * ANALYSIS values — numeric y/x/y_pair (cast_y_float paths), group,
    #     and by labels: the row is KEPT and treated like an out-of-domain
    #     observation — its weights (main + replicate) are zeroed in the
    #     domain block below. Physically dropping such rows deleted whole
    #     PSUs/strata under standard skip patterns (y null outside the
    #     domain), silently understating domain SEs and df; keeping them
    #     preserves the design structure, matching R's na.rm=TRUE /
    #     subset() domain semantics.
    #   * Everything else (extra_cols not in null_zero_cols, and categorical
    #     y when cast_y_float=False): rows are physically dropped.
    # Columns referenced only by `where` are excluded from the drop: a null
    # predicate value makes the row out-of-domain via Kleene logic in the
    # domain block.
    _no_null_check = (set(rep_weight_cols) | set(calib_cols)) - _variables
    if _no_null_check:
        null_check_cols = [c for c in needed if c not in _no_null_check]
    else:
        null_check_cols = needed

    # Without drop_nulls, a `where` domain scopes the check (R's subset()):
    # design columns must be complete everywhere, analysis columns only
    # inside the domain, and where-only columns not at all. Out-of-domain
    # missing values then take the out-of-domain path described above, so
    # results equal the drop_nulls=True ones.
    _domain_missing_cols: list[str] = []
    _fill_extra_cols: list[str] = []
    _structural = set(fields) - set(rep_weight_cols)
    _structural.update(_singleton_check_cols)
    # The codes are derived from the design fields, so checking the fields
    # reports the user's column instead of an internal one.
    _design_check = [c for c in null_check_cols if c in _structural]
    if _design_codes:
        _structural.update(s.name for s in _design_codes.values())
    assert_no_missing(df=local_data, subset=_design_check, hint=_DESIGN_MISSING_HINT)
    if drop_nulls:
        _domain_roles: list[str] = []
        if factor_y:
            _domain_roles.append(y)
        if cast_y_float:
            _domain_roles.append(y)
            if x:
                _domain_roles.append(x)
            if y_pair:
                _domain_roles.append(y_pair)
        if null_zero_cols:
            # Caller-designated columns (e.g. regression covariates) whose
            # nulls make the row out-of-domain (kept, weight-zeroed) instead
            # of physically dropped — preserving PSUs/strata in the design.
            _domain_roles.extend(null_zero_cols)
        if group:
            _domain_roles.append(group)
        if isinstance(by, str):
            _domain_roles.append(by)
        elif isinstance(by, (list, tuple)):
            _domain_roles.extend(by)

        _domain_missing_cols = [
            c
            for c in sample._dedup_preserve_order(_domain_roles)
            if c in local_data.columns and c not in _structural
        ]
        _dm_set = set(_domain_missing_cols)
        _where_only = (set(where_cols) - _structural) - _dm_set
        drop_cols = [
            c
            for c in null_check_cols
            if c not in _structural and c not in _dm_set and c not in _where_only
        ]
        if drop_cols:
            local_data = drop_missing(
                df=local_data,
                cols=drop_cols,
                treat_infinite_as_missing=True,
            )
    elif where is None:
        assert_no_missing(
            df=local_data,
            subset=[c for c in null_check_cols if c not in _structural],
            hint=_ANALYSIS_MISSING_HINT,
        )
    else:
        by_cols_in = [by] if isinstance(by, str) else list(by or ())
        _analysis = {
            y,
            x,
            y_pair,
            group,
            *by_cols_in,
            *(extra_cols or ()),
            *(null_zero_cols or ()),
        }
        _where_only = (set(where_cols) - _structural) - _analysis
        _scoped = [c for c in null_check_cols if c not in _structural and c not in _where_only]
        if _scoped:
            _in_domain = sample.estimation._compile_where_expr(where).fill_null(False)
            assert_no_missing(
                df=cast(
                    pl.DataFrame, local_data.lazy().filter(_in_domain).select(_scoped).collect()
                ),
                subset=_scoped,
                scope="inside the `where` domain",
                hint=_ANALYSIS_MISSING_HINT,
            )
            _domain_missing_cols = _scoped
            _fill_extra_cols = [
                c for c in (extra_cols or ()) if c in _scoped and local_data.schema[c].is_numeric()
            ]

    # ── Concatenated design columns ──────────────────────────────────────
    # When Phase C codes are active, skip the stratum/psu/ssu string concats
    # (the kernel uses the integer codes instead) and build only the ``by``
    # concat. This removes the per-call concat_str work from the hot path.
    # String, not Categorical: the kernel reads strings, so a Categorical key was cast back below.
    _cc, _ = sample._create_concatenated_cols_from_lists(
        data=local_data,
        design=design,
        by=by,
        null_token=NULL_LEVEL,
        categorical=False,
        drop_original=False,
        include_design=_design_codes is None,
    )
    df: pl.DataFrame = cast(pl.DataFrame, _cc)

    # ── Design column names ──────────────────────────────────────────────
    # Use singleton variance columns if present (scale/center/collapse methods
    # create __svy_var_stratum__ / __svy_var_psu__ as the correct variance cols).
    # Otherwise use the freshly created concatenated columns from the current
    # design — NOT the stale _internal_design from Sample.__init__, which may
    # reference pre-rename column names.
    _singleton_result = getattr(sample, "_singleton_result", None)
    _singleton_config = _singleton_result.config if _singleton_result else None

    if _singleton_config and _singleton_config.var_stratum_col:
        strata_col = _singleton_config.var_stratum_col
        psu_col = _singleton_config.var_psu_col
        ssu_col = key_col("ssu") if design.ssu else None
    elif _design_codes:
        # Phase C: point the kernel at the integer code columns (dtype-dispatch
        # picks the fast path). PSU codes are already stratum-nested.
        strata_col = _STRATUM_CODE if "stratum" in _design_codes else None
        psu_col = _PSU_CODE if "psu" in _design_codes else None
        ssu_col = _SSU_CODE if "ssu" in _design_codes else None
    else:
        strata_col = key_col("stratum") if design.stratum else None
        psu_col = key_col("psu") if design.variance_psu else None
        ssu_col = key_col("ssu") if design.ssu else None

    # ── By column resolution ─────────────────────────────────────────────
    if isinstance(by, str):
        by_cols_list = [by]
        by_col = key_col("by")
    elif isinstance(by, (list, tuple)) and len(by) > 0:
        by_cols_list = list(by)
        by_col = key_col("by")
    else:
        by_cols_list = []
        by_col = None

    # A variable may appear in BOTH `by` and `where` (issue #9). The two are
    # orthogonal: `where` is domain estimation (out-of-domain rows keep their
    # place but have their weight zeroed and are flagged via `__svy_domain__`),
    # while `by` groups on the original values. When a `where` predicate
    # excludes an entire `by` level, that level is dropped from the results by
    # blanking its grouping label in the `where` block below, matching R's
    # `design %>% filter(...) %>% group_by(...)`.

    # ── Paired difference ────────────────────────────────────────────────
    y_col = y
    if y_pair:
        diff_name = f"__svy_{y}_minus_{y_pair}__"
        df = df.with_columns(
            (pl.col(y).cast(pl.Float64) - pl.col(y_pair).cast(pl.Float64)).alias(diff_name)
        )
        y_col = diff_name

    # ── Weight column ────────────────────────────────────────────────────
    weight_col = design.wgt if design.wgt else "__svy_ones__"
    if design.wgt in _variables:
        # Zeroing the rows left out must not change the variable.
        weight_col = _WGT_COL
        df = df.with_columns(pl.col(design.wgt).alias(weight_col))
    _rep_copies = {
        c: _REP_WGT_COL.format(i) for i, c in enumerate(rep_weight_cols) if c in _variables
    }
    if _rep_copies:
        df = df.with_columns(pl.col(c).alias(copy) for c, copy in _rep_copies.items())
        rep_weight_cols = [_rep_copies.get(c, c) for c in rep_weight_cols]

    # Rep weight columns that actually exist in df after select/singleton.
    # `df.columns` rebuilds the whole name list on every access, so testing it
    # once per replicate is O(B^2) in Python-string construction — the dominant
    # cost at bootstrap replicate counts. Snapshot it once into a set instead.
    _df_col_set = set(df.columns)
    rep_weight_cols_in_df = [c for c in rep_weight_cols if c in _df_col_set]

    # ── Where clause → domain column + zero weights (main + replicate) ───
    # Must happen BEFORE the categorical/by/strata type casting below so
    # where expressions reference original column types (e.g. pl.col("sex")
    # == 2 where sex is still Int32).
    #
    # For replication designs: zero the main weight AND every replicate
    # weight, so that downstream Rust variance computation sees only
    # domain-active observations across all replicates. Without zeroing
    # the replicate weights, the point estimate (which uses the main weight)
    # correctly reflects the domain but the replicate-variance computation
    # sees the full sample, producing SEs identical to the unfiltered
    # estimate.
    #
    # Performance: the where_expr is materialized once as a Boolean column
    # (__svy_where_mask__) and reused across all downstream zeroing
    # operations. This guarantees a single evaluation of the predicate
    # regardless of Polars' CSE behavior, then folds the (cast + zero)
    # for the main weight and every replicate weight into one parallelized
    # ``with_columns`` call. The mask column is dropped before returning.
    domain_col = None
    domain_val = None
    domain_mask_col = None

    # Missing analysis values → out-of-domain (see the missing-handling
    # block above). Only engaged when something is actually missing, so the
    # no-missing fast path is unchanged.
    _miss_checks: list[pl.Expr] = []
    if _domain_missing_cols and any_missing(df, _domain_missing_cols, infinite=True):
        _dm_schema = df.schema
        for c in _domain_missing_cols:
            e = pl.col(c).is_null()
            if _dm_schema[c] in (pl.Float32, pl.Float64):
                e = e | pl.col(c).is_nan() | pl.col(c).is_infinite()
            _miss_checks.append(e)

    where_col = None
    if where is not None and not apply_where:
        where_col = _WHERE_COL
        df = df.with_columns(
            sample.estimation._compile_where_expr(where)
            .fill_null(False)
            .cast(pl.Boolean)
            .alias(where_col)
        )

    _zero_where = where is not None and apply_where
    if _zero_where or _miss_checks:
        _keep_exprs: list[pl.Expr] = []
        if _zero_where:
            _keep_exprs.append(sample.estimation._compile_where_expr(where))
        if _miss_checks:
            _keep_exprs.append(~pl.any_horizontal(_miss_checks))
        where_expr = pl.all_horizontal(_keep_exprs) if len(_keep_exprs) > 1 else _keep_exprs[0]
        # A null predicate is out of the domain (R's subset(): NA -> FALSE).
        where_expr = where_expr.fill_null(False)

        # Step 1: materialize the boolean mask once.
        df = df.with_columns(where_expr.alias(_MASK_COL))
        mask = pl.col(_MASK_COL)

        # Step 2: build the fused expression list for the domain flag and
        # all weight zeroing in a single pass over the frame.
        # Same strings as mask.cast(pl.String) (the mask has no nulls), at half the cost.
        exprs: list[pl.Expr] = [
            pl.when(mask).then(pl.lit("true")).otherwise(pl.lit("false")).alias("__svy_domain__")
        ]

        # Main weight: zero on the non-domain branch. If design has no wgt
        # the column doesn't exist yet — synthesize it inline. This one column
        # is what the Taylor path and the replicate full-sample estimate read,
        # so it is always zeroed (cheap).
        if design.wgt:
            # Taken in the same with_columns, so it reads the pre-zeroing
            # values: polars evaluates every expression against the original
            # frame. Only emitted when a record will actually use it.
            if calib_cols:
                exprs.append(pl.col(weight_col).cast(pl.Float64).alias(CALIB_NEW_WGT_COL))
            exprs.append(
                pl.when(mask)
                .then(pl.col(weight_col).cast(pl.Float64))
                .otherwise(0.0)
                .alias(weight_col)
            )
        else:
            exprs.append(pl.when(mask).then(pl.lit(1.0)).otherwise(0.0).alias(weight_col))

        if domain_mask_for_replication and rep_weight_cols_in_df:
            # Fast path (ungrouped replication): emit ONE Float64 domain mask
            # (1.0/0.0) and cast the replicate weights to Float64 WITHOUT
            # zeroing them. The Rust replicate kernels multiply the mask in on
            # the fly, avoiding the R materialised zeroed columns this loop
            # would otherwise write (R×n float stores per `where=` call).
            exprs.append(mask.cast(pl.Float64).alias(_DOMAIN_MASK_COL))
            for c in rep_weight_cols_in_df:
                exprs.append(pl.col(c).cast(pl.Float64).alias(c))
            domain_mask_col = _DOMAIN_MASK_COL
        else:
            # Default: cast + zero every replicate weight in one pass per
            # column (grouped/median replication and non-mask-aware callers).
            for c in rep_weight_cols_in_df:
                exprs.append(
                    pl.when(mask).then(pl.col(c).cast(pl.Float64)).otherwise(0.0).alias(c)
                )

        # Fill missing numeric analysis values with 0.0 — every such row is
        # out-of-domain with zero weight, but the Rust kernels require
        # non-null y/x. Non-missing values on out-of-domain rows are kept
        # untouched (rank tests read them).
        if _miss_checks:
            _fill_targets = [y_col] if cast_y_float else []
            if x and x not in _fill_targets:
                _fill_targets.append(x)
            if null_zero_cols:
                # Numeric caller-designated columns only: string/categorical
                # columns cannot carry a 0.0 fill (the caller's engineered
                # exprs handle their nulls downstream).
                _fill_targets.extend(
                    c
                    for c in null_zero_cols
                    if c in df.columns and df.schema[c].is_numeric() and c not in _fill_targets
                )
            _fill_targets.extend(c for c in _fill_extra_cols if c not in _fill_targets)
            if factor_y and df.schema[y_col] in (pl.Float32, pl.Float64):
                _bad = pl.col(y_col).is_nan() | pl.col(y_col).is_infinite()
                exprs.append(pl.when(_bad).then(None).otherwise(pl.col(y_col)).alias(y_col))
            for c in _fill_targets:
                if c not in df.columns:
                    continue
                _miss_c = pl.col(c).is_null()
                if df.schema[c] in (pl.Float32, pl.Float64):
                    _miss_c = _miss_c | pl.col(c).is_nan() | pl.col(c).is_infinite()
                if df.schema[c].is_integer():
                    # Kept integer: a Cat level names its dummy, and 2 must not become "2.0".
                    exprs.append(
                        pl.when(_miss_c)
                        .then(pl.lit(0, dtype=df.schema[c]))
                        .otherwise(pl.col(c))
                        .alias(c)
                    )
                    continue
                exprs.append(
                    pl.when(_miss_c).then(0.0).otherwise(pl.col(c).cast(pl.Float64)).alias(c)
                )

        df = df.with_columns(exprs).drop(_MASK_COL)
        domain_col = "__svy_domain__"
        domain_val = "true"

        # A variable may appear in BOTH `by` and `where` (issue #9). When a
        # `where` predicate excludes an entire `by` level (every one of its rows
        # out of the domain, e.g. a "don't know"/missing code), that level has
        # no domain estimate to report and must simply be absent from the
        # results — matching R's `design %>% filter(...) %>% group_by(...)`.
        #
        # We do NOT drop those rows: domain estimation requires the full sample
        # with out-of-domain weights zeroed so the design-based (Taylor /
        # replicate) variance of the surviving groups stays correct. Instead we
        # blank the grouping *label* of a fully-excluded level, so it forms no
        # group in the kernel (which iterates `by.unique()` and skips nulls) and
        # produces no row — while every row still flows to Rust and continues to
        # contribute to the shared design/df exactly as before. Partially
        # excluded levels keep their label (they have in-domain rows) and are
        # domain-estimated over their surviving observations as usual.
        if by_col is not None and by_col in df.columns:
            live_levels = (
                df.filter(pl.col(domain_col) == domain_val).get_column(by_col).unique().to_list()
            )
            df = df.with_columns(
                pl.when(pl.col(by_col).is_in(live_levels))
                .then(pl.col(by_col))
                .otherwise(None)
                .alias(by_col)
            )
    else:
        # No where → still need (a) the main weight column to exist and be
        # Float64 for Rust, and (b) replicate weights to be Float64. Bundle
        # both into a single ``with_columns`` call to minimize passes.
        no_where_exprs: list[pl.Expr] = []

        if design.wgt:
            if df[weight_col].dtype != pl.Float64:
                no_where_exprs.append(pl.col(weight_col).cast(pl.Float64))
        else:
            no_where_exprs.append(pl.lit(1.0).alias(weight_col))

        for c in rep_weight_cols_in_df:
            if df[c].dtype != pl.Float64:
                no_where_exprs.append(pl.col(c).cast(pl.Float64))

        if no_where_exprs:
            df = df.with_columns(no_where_exprs)

    # ── Type casting (y, x, strata, psu, ssu, by) ────────────────────────
    # Fused into a single with_columns call. Each cast checks the current
    # dtype and is skipped when already correct (Polars treats same-type
    # cast as a no-op anyway, but the explicit guard keeps the expression
    # list short).
    casts: list[pl.Expr] = []
    if cast_y_float:
        _require_numeric(df, y_col, param="y")
        if df[y_col].dtype != pl.Float64:
            casts.append(pl.col(y_col).cast(pl.Float64))
    if x:
        _require_numeric(df, x, param="x")
        if df[x].dtype != pl.Float64 and not (cast_y_float and x == y_col):
            casts.append(pl.col(x).cast(pl.Float64))
    # Design columns → String, EXCEPT the Phase C integer code columns, which
    # must stay UInt32 so the Rust kernel takes its integer fast path.
    _code_cols = {_STRATUM_CODE, _PSU_CODE, _SSU_CODE}
    if (
        strata_col
        and strata_col not in _code_cols
        and strata_col in df.columns
        and df[strata_col].dtype != pl.String
    ):
        casts.append(pl.col(strata_col).cast(pl.String))
    if (
        psu_col
        and psu_col not in _code_cols
        and psu_col in df.columns
        and df[psu_col].dtype != pl.String
    ):
        casts.append(pl.col(psu_col).cast(pl.String))
    if (
        ssu_col
        and ssu_col not in _code_cols
        and ssu_col in df.columns
        and df[ssu_col].dtype != pl.String
    ):
        casts.append(pl.col(ssu_col).cast(pl.String))
    if by_col and by_col in df.columns and df[by_col].dtype != pl.String:
        casts.append(pl.col(by_col).cast(pl.String))
    if casts:
        df = df.with_columns(casts)
    if not keep_decimals:
        df = decimals_to_float(df)

    # ── Singleton method ─────────────────────────────────────────────────
    singleton_method = taylor_singleton_method(sample)

    return PreparedData(
        df=df,
        y_col=y_col,
        weight_col=weight_col,
        rep_weight_cols=rep_weight_cols,
        strata_col=strata_col,
        psu_col=psu_col,
        ssu_col=ssu_col,
        fpc_col=None,  # FPC computed separately by estimation facade
        fpc_ssu_col=None,  # when needed (not all APIs use FPC)
        domain_col=domain_col,
        domain_val=domain_val,
        domain_mask_col=domain_mask_col,
        where_col=where_col,
        by_col=by_col,
        by_cols=by_cols_list,
        singleton_method=singleton_method,
    )


def calib_applies(sample, df) -> bool:
    """Whether the kernels will sweep the design's calibration record into the
    scores (what :func:`calib_kwargs` passes), without its warnings."""
    design = sample._design
    rec = getattr(design, "wgt_adjustment", None)
    if rec is None or not rec.is_variance_consumed or design.wgt != rec.new_wgt:
        return False
    needed = [rec.prev_wgt, *(rec.cells or ()), *(rec.aux or ())]
    return all(c in df.columns for c in needed)


def calib_kwargs(sample, df) -> dict:
    """Weight-adjustment columns for the Rust score-centring sweep.

    Returns nothing unless the design carries a variance-consumed record that
    still describes the data in hand. Two checks, both from the invalidation
    rule: the record says how the ACTIVE weight was made, so a different active
    weight means it no longer applies; and a snapshotted column that has since
    been dropped cannot be swept against.

    Either way variance falls back to treating weights as fixed -- what it did
    before any of this existed -- but it says so. A silent fallback is the worst
    outcome available here: the estimate is unchanged and the standard error
    quietly stops crediting the calibration, which looks like nothing happened.
    """
    design = sample._design
    rec = getattr(design, "wgt_adjustment", None)
    if rec is None or not rec.is_variance_consumed:
        return {}

    needed = [rec.prev_wgt, *(rec.cells or ()), *(rec.aux or ())]
    missing = [c for c in needed if c not in df.columns]
    wrong_weight = design.wgt != rec.new_wgt

    if wrong_weight or missing:
        _warn_invalid_record(sample, design, rec, missing=missing, wrong_weight=wrong_weight)
        return {}

    return {
        "calib_kind": rec.kind,
        "calib_cells": list(rec.cells) if rec.cells else None,
        "calib_aux": list(rec.aux) if rec.aux else None,
        "calib_prev_wgt": rec.prev_wgt,
        "calib_pins_total": rec.pins_total,
        # Present only when `where` zeroed the weight column out from under the
        # record; otherwise the active weight still holds the right values.
        "calib_new_wgt": (CALIB_NEW_WGT_COL if CALIB_NEW_WGT_COL in df.columns else None),
    }


def _warn_invalid_record(sample, design, rec, *, missing: list[str], wrong_weight: bool) -> None:
    """Warn once per data/design rebind that the calibration is not credited."""
    key = id(design)
    version = getattr(sample, "_data_version", None)
    # Identity, not equality: the entry holds the design, so its id cannot be
    # reused while cached, and an equal-but-distinct design is a new rebind.
    cached = _calib_valid_cache.get(key)
    if cached is not None and cached[0] is design and cached[1] == version:
        return
    stamp = (design, version)
    if len(_calib_valid_cache) >= _DESIGN_FIELDS_CACHE_MAX:
        _calib_valid_cache.clear()
    _calib_valid_cache[key] = stamp

    if wrong_weight:
        why = f"the active weight is {design.wgt!r} but the record describes {rec.new_wgt!r}"
        fix = f"Estimate on {rec.new_wgt!r} to have the {rec.kind} accounted for."
    else:
        why = f"it refers to column(s) no longer in the data: {missing}"
        fix = (
            "Those columns are written by the weighting method and are needed to "
            "reproduce the adjustment; re-run it, or keep them."
        )
    detail = (
        f"Standard errors do not account for the {rec.kind}: {why}. They treat the "
        f"weights as fixed, which understates or overstates them depending on the "
        f"estimand. {fix} Replication standard errors are unaffected."
    )
    if hasattr(sample, "warn"):
        sample.warn(
            DesignWarning(
                code=Code.ADJUSTMENT_NOT_CREDITED,
                title="Weight adjustment not credited",
                detail=detail,
                where="estimation",
                param="wgt_adjustment",
            )
        )
    else:
        from svy.errors._findings import emit_finding

        emit_finding(
            DesignWarning(
                code=Code.ADJUSTMENT_NOT_CREDITED,
                title="Weight adjustment not credited",
                detail=detail,
                where="estimation",
            )
        )


def record_columns(design, df) -> list[str]:
    """Columns a variance-consumed adjustment record needs, present in ``df``.

    Callers that subset columns themselves must carry these through, and must
    keep them out of null checks: a snapshotted cells column is null exactly
    where a row fell outside the adjustment.
    """
    rec = getattr(design, "wgt_adjustment", None)
    if rec is None or not rec.is_variance_consumed:
        return []
    return [c for c in (rec.prev_wgt, *(rec.cells or ()), *(rec.aux or ())) if c in df.columns]
