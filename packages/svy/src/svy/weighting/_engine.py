# src/svy/weighting/_engine.py
"""
Shared target-resolution and scaling engine for the level/share methods.

``normalize``, ``poststratify``, ``standardize`` and each of ``rake``'s margin
steps answer one question: what should each cell sum to?  Every supported
argument form resolves here to an *absolute* per-cell target array, which is the
single form that crosses the FFI.

The argument grammar is uniform across all of them:

    controls=<scalar>   grand total          (requires cells=None -- one cell)
    controls={...}      absolute per cell    (requires cells=)
    shares={...}        composition, total taken from the data (requires cells=)
    controls=None       sum to n / per-cell counts

``controls`` sets the total, ``shares`` preserves it.  A scalar is one cell, a
dict is many.
"""

from __future__ import annotations

import math
import numbers

from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import polars as pl

from svy.core.data_prep import extract_where_cols
from svy.core.imputed import refuse_imputed
from svy.core.terms import Cat, Cross, Ord
from svy.core.variance_method import require_complete_replicates
from svy.errors import Code, WeightingError, WeightingWarning
from svy.errors._findings import Severity
from svy.utils.checks import assert_no_missing
from svy.utils.where import _compile_where
from svy.weighting._keys import LevelIndex, match_keys, target_vector


try:
    from svy_rs._internal import poststratify as _rust_poststratify  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    _rust_poststratify = None

if TYPE_CHECKING:
    from svy.core.types import WhereArg


class CellSpec:
    """Dense cell coding for one adjustment.

    ``codes`` is 0..n_cells-1 for in-scope rows and -1 for rows outside the
    adjustment (failed ``where``, or a null in a cells column).  Out-of-scope
    rows are never handed to the kernel; they keep their previous weight, so the
    adjustment factor is exactly 1.

    Codes are dense and assigned in first-seen order, and ``labels`` is aligned
    to them.  That makes the Rust side's sort of the integer codes a no-op, so
    Python owns the label-to-code mapping outright -- the target vector can never
    arrive permuted relative to the cells it describes.
    """

    __slots__ = ("codes", "labels", "n_cells", "in_scope", "cols", "nulls")

    def __init__(
        self,
        codes: np.ndarray,
        labels: list[Any],
        in_scope: np.ndarray | None,
        cols: list[str] | None,
        nulls: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.codes = codes
        self.labels = labels
        self.n_cells = len(labels)
        self.in_scope = in_scope
        self.cols = cols
        # Per cells column: the rows within `where` left out for a null there.
        self.nulls = nulls or {}

    @property
    def has_cells(self) -> bool:
        """True when the caller named cells (as opposed to one implicit cell)."""
        return self.cols is not None


def refuse_missing_weights(sample: Any, *, where: str, replicates: bool) -> None:
    """Raise when a weight is null, NaN or infinite, even in a row that ``where=`` leaves out."""
    wgt = sample._design.wgt
    # The method itself reports a design without a weight, or a column the data lacks.
    if wgt not in sample._data.columns:
        return
    assert_no_missing(
        df=sample._data,
        subset=[wgt],
        where=where,
        hint="Fill those weights or remove the rows (wrangling.filter_records) first; "
        "where= does not remove them.",
    )
    if replicates:
        require_complete_replicates(
            sample,
            where=where,
            otherwise="ignore_reps=True adjusts the main weight alone.",
        )


def _refuse_ord(c: Any, *, where: str, param: str) -> None:
    if isinstance(c, Ord):
        raise WeightingError.ord_not_accepted(
            where=where, param=param, term=c, use=f"the column name {c.name!r}"
        )


def _cells_to_cols(
    cells: str | Sequence[str] | None, *, where: str, param: str = "cells"
) -> list[str] | None:
    if cells is None:
        return None
    if isinstance(cells, str):
        return [cells]
    _refuse_ord(cells, where=where, param=param)
    if isinstance(cells, Sequence) and not isinstance(cells, (bytes, bytearray)):
        cols = list(cells)
        if not cols:
            raise WeightingError.columns_empty(where=where, param=param)
        for c in cols:
            _refuse_ord(c, where=where, param=param)
            if not isinstance(c, str):
                raise WeightingError.invalid_type(
                    where=where, param=param, got=c, expected="str | Sequence[str] | None"
                )
        return cols
    raise WeightingError.invalid_type(
        where=where, param=param, got=cells, expected="str | Sequence[str] | None"
    )


def _where_mask(df: pl.DataFrame, where_arg: WhereArg, *, where: str) -> np.ndarray | None:
    expr = _compile_where(where_arg)
    if expr is None:
        return None
    try:
        mask = df.select(expr.alias("__svy_scope__")).get_column("__svy_scope__")
    except Exception as e:
        raise WeightingError.where_invalid(where=where, reason=str(e)) from e
    return mask.fill_null(False).to_numpy().astype(bool, copy=False)


def build_cells(
    df: pl.DataFrame,
    cells: str | Sequence[str] | None,
    where_arg: WhereArg = None,
    *,
    where: str,
) -> CellSpec:
    """Resolve ``cells`` x ``where`` into dense codes plus aligned labels.

    Labels are the raw values for a single cells column and tuples in ``cells``
    order for several, so user-supplied dict keys are compared in the form the
    user wrote them -- no internal separator to leak into error messages or to
    collide with a category value that happens to contain it.
    """
    n = df.height
    cols = _cells_to_cols(cells, where=where)
    scope = _where_mask(df, where_arg, where=where)

    if cols is None:
        codes = np.zeros(n, dtype=np.int64)
        if scope is not None:
            if not scope.any():
                raise WeightingError.no_rows_in_scope(
                    where=where, method=where.rsplit(".", 1)[-1], hint="Check `where`."
                )
            codes = np.where(scope, 0, -1).astype(np.int64)
        return CellSpec(codes, [None], scope, None)

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise WeightingError.missing_columns(
            where=where,
            param="cells",
            missing=missing,
            available=list(df.columns),
            hint="All `cells` columns must exist in the data.",
        )

    nulls: dict[str, np.ndarray] = {}
    for c in cols:
        is_null = df.get_column(c).is_null().to_numpy()
        if scope is not None:
            is_null = is_null & scope
        if is_null.any():
            nulls[c] = is_null

    if len(cols) == 1:
        raw: list[Any] = df.get_column(cols[0]).to_list()
    else:
        series = [df.get_column(c).to_list() for c in cols]
        raw = [tuple(vals) for vals in zip(*series)]

    codes = np.full(n, -1, dtype=np.int64)
    labels: list[Any] = []
    seen: dict[Any, int] = {}
    for i, lab in enumerate(raw):
        if scope is not None and not scope[i]:
            continue
        # A null anywhere in the cells key leaves the row unassignable, so it is
        # treated exactly like a failed `where`: kept, unadjusted.
        if lab is None or (isinstance(lab, tuple) and any(v is None for v in lab)):
            continue
        code = seen.get(lab)
        if code is None:
            code = len(labels)
            seen[lab] = code
            labels.append(lab)
        codes[i] = code

    if not labels:
        raise WeightingError.no_rows_in_scope(
            where=where,
            method=where.rsplit(".", 1)[-1],
            nulls={c: int(m.sum()) for c, m in nulls.items()},
        )

    in_scope = codes >= 0
    return CellSpec(codes, labels, in_scope if in_scope.sum() < n else None, cols, nulls)


def record_null_cells(
    sample: Any,
    spec: CellSpec,
    *,
    where: str,
    prev_wgt: str,
    wgt_name: str,
    n_rows: int | None = None,
    outcome: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Record the rows a null cell left out of the adjustment.

    ``n_rows`` limits the count to the first rows (panel adjust appends rows).
    """
    masks = {c: (m if n_rows is None else m[:n_rows]) for c, m in spec.nulls.items()}
    record_null_rows(
        sample,
        masks,
        where=where,
        param="cells",
        prev_wgt=prev_wgt,
        wgt_name=wgt_name,
        outcome=outcome,
        extra=extra,
    )


def record_null_rows(
    sample: Any,
    masks: dict[str, np.ndarray],
    *,
    where: str,
    param: str,
    prev_wgt: str,
    wgt_name: str,
    action: str = "belong to no cell",
    outcome: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Record, once per call, in-scope rows that a null left unadjusted.

    They keep their previous weight, as rows outside ``where`` do, but nobody
    asked for it, so it goes into ``sample.warnings`` with the count per column.
    """
    counts = {c: int(m.sum()) for c, m in masks.items() if m.any()}
    if not counts:
        return
    n = int(np.logical_or.reduce([masks[c] for c in counts]).sum())
    listed = ", ".join(f"{c!r} {k}" for c, k in counts.items())
    kept = outcome or (
        f"their {prev_wgt!r} value is unchanged"
        if wgt_name == prev_wgt
        else f"{wgt_name!r} keeps their {prev_wgt!r} value"
    )
    sample.warn(
        WeightingWarning(
            code=Code.CELLS_NULL_UNADJUSTED,
            title="Rows with a null left unadjusted",
            detail=(
                f"{n} row(s) in scope have a null in `{param}` ({listed}) and {action}, so {kept}."
            ),
            where=where,
            level=Severity.WARNING,
            param=param,
            expected=0,
            got=counts,
            hint=(
                "Fill the nulls (wrangling.fill_null) or recode them to a level to adjust "
                "these rows, or leave them out with where= to make the choice explicit."
            ),
            extra={"n_rows": n, "wgt_name": wgt_name, **(extra or {})},
        )
    )


def _extract_col_names(spec: Any) -> list[str]:
    """Column names referenced by a column name, term, or sequence of them."""
    if spec is None:
        return []
    if isinstance(spec, str):
        return [spec]
    if isinstance(spec, (Cat, Ord)):
        return [spec.name]
    if isinstance(spec, Cross):
        return _extract_col_names(spec.left) + _extract_col_names(spec.right)
    if isinstance(spec, Sequence) and not isinstance(spec, (bytes, bytearray)):
        out: list[str] = []
        for item in spec:
            out.extend(_extract_col_names(item))
        return out
    return []


def collect_weighting_cols(*specs: Any, where: Any = None) -> list[str]:
    """Deduplicated column names referenced across weighting arguments and ``where``."""
    cols: list[str] = []
    for spec in specs:
        cols.extend(_extract_col_names(spec))
    if where is not None:
        cols.extend(extract_where_cols(where))
    return list(dict.fromkeys(cols))


def check_imputed_auxiliaries(sample: Any, cols: Sequence[str], *, where: str) -> None:
    """Refuse recorded imputed variable names passed directly as weighting auxiliaries."""
    if not sample._imputation or not cols:
        return
    refuse_imputed(sample, cols, where=where)


def record_imputed_auxiliaries(
    sample: Any,
    cols: Sequence[str],
    *,
    where: str,
    param: str,
    wgt_name: str,
) -> None:
    """Warn once when a completed imputed column is used as a fixed weighting auxiliary."""
    if not sample._imputation or not cols:
        return
    owner = {c: r.y for r in sample._imputation for c in r.y_imputed}
    matched = {c: owner[c] for c in dict.fromkeys(cols) if c in owner}
    if not matched:
        return
    listed = ", ".join(f"{c!r} (from {y!r})" for c, y in matched.items())
    sample.warn(
        WeightingWarning(
            code=Code.IMPUTED_AUXILIARY,
            title="Imputed column used as weighting auxiliary",
            detail=(
                f"{listed} holds imputed values, which this adjustment treats as fixed; "
                "downstream standard errors do not account for the imputation uncertainty "
                f"in {wgt_name!r}."
            ),
            where=where,
            level=Severity.WARNING,
            param=param,
            got=matched,
            hint=(
                "Prefer observed auxiliaries for calibration; if an imputed column is used "
                "intentionally, treat standard errors as conditional on those values."
            ),
            extra={"wgt_name": wgt_name},
        )
    )


def _is_mapping(x: Any) -> bool:
    return isinstance(x, Mapping)


def _is_scalar(x: Any) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def cell_targets(
    supplied: Mapping[Any, Any], spec: CellSpec, *, param: str, where: str
) -> np.ndarray:
    """Per-cell targets from a mapping keyed by cell value, aligned to ``spec.labels``."""
    index = LevelIndex(spec.labels, width=len(spec.cols or [None]))
    matched = match_keys(supplied, index, where=where, param=param, cols=spec.cols)
    return np.asarray(target_vector(matched, index.levels, where=where, param=param))


def in_scope_sum(wgt_arr: np.ndarray, spec: CellSpec) -> float:
    if spec.in_scope is None:
        return float(wgt_arr.sum())
    return float(wgt_arr[spec.in_scope].sum())


def resolve_targets(
    *,
    controls: Any = None,
    shares: Any = None,
    spec: CellSpec,
    wgt_arr: np.ndarray,
    method: str,
    where: str,
    counts_when_none: bool = False,
) -> np.ndarray:
    """Resolve any supported argument form to absolute per-cell targets.

    ``counts_when_none`` enables ``controls=None`` meaning "sum to n" (per cell
    when cells are named) -- normalize's default, and not a form the constraint
    methods accept.
    """
    if controls is not None and shares is not None:
        raise WeightingError.targets_conflict(where=where, method=method)

    if controls is None and shares is None:
        if not counts_when_none:
            raise WeightingError.targets_missing(where=where, method=method)
        counts = np.bincount(spec.codes[spec.codes >= 0], minlength=spec.n_cells).astype(
            np.float64
        )
        return counts

    if shares is not None:
        if _is_scalar(shares):
            raise WeightingError.targets_type(
                where=where,
                param="shares",
                got=shares,
                expected="a dict with one entry per cell",
                hint=(
                    "`shares` must be a dict; for an equal composition build it "
                    "explicitly, e.g. dict.fromkeys(levels, 1)."
                ),
            )
        if not _is_mapping(shares):
            raise WeightingError.targets_type(
                where=where, param="shares", got=shares, expected="a dict[cell, number]"
            )
        if not spec.has_cells:
            raise WeightingError.cells_required(
                where=where,
                param="shares",
                reason="`shares` describes a composition across cells, so cells= is required.",
                hint="Name the composition axis with cells=, or use controls= for a grand total.",
            )
        vec = cell_targets(shares, spec, param="shares", where=where)
        total_share = float(vec.sum())
        if total_share <= 0:
            raise WeightingError.all_zero(where=where, param="shares")
        # Normalized internally: only composition matters, and the in-scope
        # weight total is carried through unchanged.
        return (vec / total_share) * in_scope_sum(wgt_arr, spec)

    if _is_scalar(controls):
        if spec.has_cells:
            raise WeightingError.scalar_for_cells(
                where=where, param="controls", got=controls, levels=spec.labels
            )
        val = float(controls)
        if not np.isfinite(val) or val < 0:
            raise WeightingError.value_invalid(
                where=where, param="controls", bad={"controls": controls}
            )
        return np.array([val], dtype=np.float64)

    if not _is_mapping(controls):
        raise WeightingError.targets_type(
            where=where, param="controls", got=controls, expected="a number or dict[cell, number]"
        )
    if not spec.has_cells:
        raise WeightingError.cells_required(
            where=where,
            param="controls",
            reason="`controls` is a dict but no cells were named.",
            hint="Name the cells with cells=, or pass a single number for the grand total.",
        )
    return cell_targets(controls, spec, param="controls", where=where)


def scale_to_targets(wgts: np.ndarray, spec: CellSpec, targets: np.ndarray) -> np.ndarray:
    """Scale each cell to its target. Out-of-scope rows keep their weight (g = 1).

    ``wgts`` is (n, n_cols); the same targets apply to every column, which is what
    makes each replicate hit the same absolute totals as the main weight.
    """
    assert _rust_poststratify is not None  # noqa: S101
    if spec.in_scope is None:
        return _rust_poststratify(
            np.ascontiguousarray(wgts, dtype=np.float64), spec.codes, targets
        )

    out = np.array(wgts, dtype=np.float64, copy=True)
    idx = np.flatnonzero(spec.in_scope)
    out[idx] = _rust_poststratify(
        np.ascontiguousarray(out[idx], dtype=np.float64), spec.codes[idx], targets
    )
    return out


#: Prefix for snapshotted cell columns. These are hidden from user-facing
#: output and exist so the variance sweep can reproduce the exact membership
#: the adjustment used -- a `where` expression is not reliably replayable, and
#: a cells column may legitimately be recoded afterwards.
CELLS_PREFIX = "__svy_cells_"

#: Prefix for materialized calibration auxiliary columns.
AUX_PREFIX = "__svy_aux_"


def materialize_cells(
    df: pl.DataFrame, spec: CellSpec, *, wgt_name: str, margin: int = 0
) -> tuple[pl.DataFrame, str]:
    """Snapshot a cell coding into a hidden column, null outside the scope.

    One column per margin: raking sweeps each margin separately, so a single
    concatenated A x B column would encode poststratification on the full
    cross, which is a different and stronger calibration.
    """
    name = f"{CELLS_PREFIX}{wgt_name}" if margin == 0 else f"{CELLS_PREFIX}{wgt_name}_{margin}"
    values = [None if c < 0 else int(c) for c in spec.codes]
    return df.with_columns(pl.Series(name=name, values=values, dtype=pl.Int32)), name


def record_trim_cycle(
    sample: Any,
    *,
    where: str,
    what: str,
    trimming: Any,
    level: Severity = Severity.WARNING,
    infeasible: WeightingError | None = None,
    wgt_name: str | None = None,
) -> None:
    """A trim-and-readjust cycle that ran out of cycles and was kept.

    ``infeasible`` is the TRIM_INFEASIBLE diagnosis, when the controls were out
    of reach of the bounds; it is recorded in place of WEIGHTING_NOT_CONVERGED.
    """
    if infeasible is not None:
        sample.warn(
            WeightingWarning(
                code=infeasible.code,
                title=infeasible.title,
                detail=infeasible.detail.replace(
                    " The sample has NOT been modified.",
                    f" {wgt_name!r} holds the last cycle's weights, which miss the trimming "
                    "bounds or the controls.",
                ),
                where=infeasible.where,
                level=level,
                param=infeasible.param,
                expected=infeasible.expected,
                got=infeasible.got,
                hint=infeasible.hint,
            )
        )
        return
    sample.warn(
        WeightingWarning(
            code=Code.WEIGHTING_NOT_CONVERGED,
            title=f"{what} did not converge",
            detail=(
                f"{what} did not converge after {trimming.max_iter} cycles; the weights "
                "are the last cycle's, which may miss the targets or the trimming bounds."
            ),
            where=where,
            level=level,
            param="trimming.max_iter",
            got={"cycles": trimming.max_iter},
            hint="Increase TrimConfig.max_iter or use a less restrictive trim threshold.",
        )
    )


def unit_bounds(
    w: np.ndarray, lower: float | None, upper: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Per-unit range trimming holds a weight to: zero weights stay zero."""
    pos = w > 0
    lo = np.where(pos, 0.0 if lower is None else lower, 0.0)
    hi = np.where(pos, np.inf if upper is None else upper, 0.0)
    return lo, hi


def unreachable_controls(
    X: np.ndarray,
    totals: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    names: Sequence[str],
    *,
    domain: Any = None,
) -> list[dict[str, Any]]:
    """Controls that no weights within [lo, hi] can meet.

    With each weight in its range, ``X[:, j]'w`` can only reach an interval; a
    control outside it cannot be met however many trim cycles run. The check is
    per control, so it is necessary but not sufficient: rake margins or
    calibration columns can be unreachable together while each is reachable
    alone. Callers use it only to diagnose a cycle that already failed.
    """
    lo2, hi2 = lo[:, None], hi[:, None]
    with np.errstate(invalid="ignore"):
        low = np.where(X > 0, X * lo2, np.where(X < 0, X * hi2, 0.0)).sum(axis=0)
        high = np.where(X > 0, X * hi2, np.where(X < 0, X * lo2, 0.0)).sum(axis=0)
    units = ~((lo == 0) & (hi == 0))[:, None] & (X != 0)
    n = units.sum(axis=0)
    indicator = np.all((X == 1) | ~units, axis=0)
    return _out_of_reach(low, high, totals, n, indicator, names, domain)


def unreachable_cells(
    codes: np.ndarray,
    totals: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    names: Sequence[str],
) -> list[dict[str, Any]]:
    """``unreachable_controls`` for cell indicators (a code of -1 is in no cell)."""
    k = len(totals)
    inside = codes >= 0
    c = codes[inside]
    low = np.bincount(c, weights=lo[inside], minlength=k)
    high = np.bincount(c, weights=hi[inside], minlength=k)
    active = ~((lo == 0) & (hi == 0))[inside]
    n = np.bincount(c, weights=active.astype(np.float64), minlength=k).astype(np.int64)
    return _out_of_reach(low, high, totals, n, np.ones(k, dtype=bool), names, None)


def _out_of_reach(
    low: np.ndarray,
    high: np.ndarray,
    totals: np.ndarray,
    n: np.ndarray,
    indicator: np.ndarray,
    names: Sequence[str],
    domain: Any,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for j, total in enumerate(np.asarray(totals, dtype=np.float64)):
        slack = 1e-6 * max(abs(total), 1e-12)
        if low[j] - slack <= total <= high[j] + slack:
            continue
        nj = int(n[j])
        entry: dict[str, Any] = {
            "control": names[j],
            "total": float(total),
            "reachable": [
                None if np.isinf(low[j]) else float(low[j]),
                None if np.isinf(high[j]) else float(high[j]),
            ],
            "n": nj,
            # For a cell or level indicator, the bound its units need on average.
            "mean_needed": float(total / nj) if nj and indicator[j] else None,
        }
        if domain is not None:
            entry["domain"] = domain
        out.append(entry)
    return out


def control_name(cols: Sequence[str] | None, label: Any) -> str:
    """A cell or level as the caller would write it: ``c='b'`` or ``(c, d)=('b', 1)``."""
    from svy.errors._weighting import show

    if not cols:
        return show(label)
    if len(cols) == 1:
        return f"{cols[0]}={show(label)}"
    return f"({', '.join(cols)})={show(label)}"


def resolve_bounds(bounds: Any, *, where: str) -> tuple[float | None, float | None]:
    """``bounds=(lo, hi)`` on the factor g = new/old weight, validated.

    None, or None on a side, leaves that side open.
    """
    if bounds is None:
        return (None, None)
    if not isinstance(bounds, (tuple, list)):
        raise WeightingError.bounds_invalid(
            where=where, got=bounds, reason="must be None or a 2-tuple (lo, hi)", as_type=True
        )
    if len(bounds) != 2:
        raise WeightingError.bounds_invalid(
            where=where,
            got=bounds,
            reason=f"has {len(bounds)} {'entry' if len(bounds) == 1 else 'entries'}; "
            "it takes exactly two, (lo, hi)",
            as_type=True,
        )
    sides: list[float | None] = []
    for name, v in zip(("lo", "hi"), bounds):
        if v is None:
            sides.append(None)
            continue
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            raise WeightingError.bounds_invalid(
                where=where,
                got=bounds,
                reason=f"{name} is {type(v).__name__}; each side is a number or None",
                as_type=True,
            )
        if not math.isfinite(float(v)):
            raise WeightingError.bounds_invalid(
                where=where,
                got=bounds,
                reason=f"{name} is {float(v)}; use None for an open side",
            )
        sides.append(float(v))
    lo, hi = sides
    if lo is not None and hi is not None and lo > hi:
        raise WeightingError.bounds_invalid(
            where=where, got=bounds, reason=f"has lo={lo:g} above hi={hi:g}"
        )
    return (lo, hi)
