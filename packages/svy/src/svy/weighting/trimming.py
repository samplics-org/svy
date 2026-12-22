# src/svy/weighting/trimming.py
"""
Sample-aware weight trimming.

trim() is the public entry point called by Weighting.trim() in base.py.
It handles all Sample interaction: extracting weights, resolving thresholds,
domain splitting, replicate weight detection, writing results back,
warnings, and audit.

The pure algorithm lives in the Rust extension (svy_rs._internal.trim_weights)
and works entirely with flat numpy arrays and Python primitives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import numpy as np
import polars as pl

from svy.errors import Code, WeightingError, WeightingWarning
from svy.errors._findings import Severity, check_on_finding, finding_level


try:
    from svy_rs._internal import trim_weights as rust_trim_weights  # type: ignore[import-untyped]
    from svy_rs._internal import (
        trim_weights_matrix as rust_trim_weights_matrix,  # type: ignore[import-untyped]
    )
except ImportError:  # pragma: no cover
    rust_trim_weights = None
    rust_trim_weights_matrix = None

from svy.core.design import WgtAdjustment
from svy.weighting._engine import _where_mask, record_null_rows
from svy.weighting._helpers import check_new_columns
from svy.weighting.types import (
    TrimConfig,
    TrimResult,
    resolve_threshold,
)


if TYPE_CHECKING:
    from svy.core.sample import Sample
    from svy.core.types import WhereArg


def trim(
    sample: Sample,
    upper=None,
    lower=None,
    by=None,
    *,
    where: WhereArg = None,
    redistribute: bool = True,
    min_cell_size: int = 10,
    max_iter: int = 10,
    tol: float = 1e-6,
    wgt_name: str | None = "trim_wgt",
    ignore_reps: bool = False,
    update_design_wgts: bool = True,
    on_nonconvergence: str = "error",
) -> Sample:
    """
    Trim survey weights and return a new Sample (chainable).

    Parameters
    ----------
    upper : float | Threshold | callable | None
        Upper bound spec.
        number                -> absolute bound, e.g. 40 or 0.9
        Threshold.quantile(p) -> p quantile of the weights, e.g. Threshold.quantile(0.99)
        Threshold(stat, k)    -> k * stat(w), e.g. Threshold("median", 6.0)
        callable              -> f(w: np.ndarray) -> float
    lower : same type options as upper
    by : str | list[str] | None
        Trim within domains. Thresholds computed per domain;
        redistribution also within each domain.
    where : WhereArg
        Scope: only matching rows are trimmed, and thresholds and
        redistribution are computed from them alone. Rows outside the scope
        keep their weight. Contrast with estimation's ``where``, which
        zero-weights for subpopulation variance.
    redistribute : bool
        Redistribute trimmed mass proportionally to non-trimmed units.
        Default True. Raises TRIM_INFEASIBLE when a domain's mean positive
        weight is outside [lower, upper], since the total cannot be kept.
    min_cell_size : int
        Skip and warn for domains with fewer positive-weight units.
        Default 10.
    max_iter : int
        Maximum iterations. Default 10.
    tol : float
        Convergence tolerance (fraction of weights changed). Default 1e-6.
    wgt_name : str | None
        Name for the output weight column. Default "trim_wgt".
        Pass None to trim in-place: the current design weight column is
        modified directly, no new column is created, and replicate weight
        columns are also modified in-place.
    update_design_wgts : bool
        Update design.wgt to point to the trimmed weight column.
        Has no effect when wgt_name=None (in-place mode).
    on_nonconvergence : {"error", "warn", "ignore"}
        What to do when a domain does not converge within max_iter.

    Returns
    -------
    Sample
    """
    ctx = "Sample.weighting.trim"
    check_on_finding(on_nonconvergence, param="on_nonconvergence", where=ctx)
    scope = _where_mask(sample._data, where, where=ctx)

    config = TrimConfig(
        upper=upper,
        lower=lower,
        by=by,
        redistribute=redistribute,
        min_cell_size=min_cell_size,
        max_iter=max_iter,
        tol=tol,
    )

    # wgt_name=None -> in-place (replace=True); otherwise create new column
    return _run_trim(
        sample,
        config,
        wgt_name=wgt_name,
        replace=wgt_name is None,
        ignore_reps=ignore_reps,
        update_design_wgts=update_design_wgts,
        where=ctx,
        scope=scope,
        on_nonconvergence=on_nonconvergence,
    )


def _run_trim(
    sample: Sample,
    config: TrimConfig,
    *,
    wgt_name: str | None = None,
    replace: bool = False,
    ignore_reps: bool = False,
    update_design_wgts: bool = True,
    where: str = "Sample.weighting.trim",
    scope: np.ndarray | None = None,
    on_nonconvergence: str = "error",
    param: str = "max_iter",
) -> Sample:
    """
    Core Sample-aware trim logic. Accepts a pre-built TrimConfig so that
    other weighting methods (adjust) can call this directly via their
    trimming= parameter.

    Non-convergence is judged over every domain before anything is written,
    so raising on it leaves the sample as it was. ``param`` names the
    iteration cap in findings (``trimming.max_iter`` for a caller's config).
    """
    df: pl.DataFrame = sample._data
    design = sample._design

    # ── Validate ─────────────────────────────────────────────────────────
    if design.wgt is None:
        raise WeightingError.no_weight(where=where, method="trim")
    wgt = design.wgt
    if wgt not in df.columns:
        raise WeightingError.missing_columns(
            where=where,
            param="design.wgt",
            missing=[wgt],
            available=list(df.columns),
            hint="Check that the weight column exists in the data.",
        )
    if replace and wgt_name is not None:
        raise WeightingError.not_applicable(
            where=where,
            method="trim",
            reason="Pass either replace=True or wgt_name=..., not both.",
        )
    target_wgt = wgt if replace else (wgt_name if wgt_name is not None else "trim_wgt")
    if not replace:
        check_new_columns(
            df.columns,
            target_wgt,
            None if ignore_reps else design.rep_wgts,
            where=where,
            method="trim",
        )

    # ── Extract weights ───────────────────────────────────────────────────
    w_orig = df.get_column(wgt).to_numpy().astype(np.float64, copy=False)

    # Negative weights → hard error
    neg_mask = w_orig < 0
    if neg_mask.any():
        n_neg = int(neg_mask.sum())
        raise WeightingError.ValueError(
            title="Negative weights found",
            detail=f"trim() found {n_neg} negative weight(s). Trimming cannot proceed.",
            code=Code.NEGATIVE_WEIGHTS,
            where=where,
            param=wgt,
            got=n_neg,
            expected="all weights >= 0",
            hint="Remove or correct negative weights before trimming.",
        )

    # Zero weights → info
    n_zero = int((w_orig == 0.0).sum())
    if n_zero > 0:
        sample.warn(
            WeightingWarning(
                code=Code.ZERO_WEIGHT,
                title="Zero-weight units excluded from trimming",
                detail=(
                    f"{n_zero} unit(s) have zero weights and will be preserved "
                    "but excluded from trimming and redistribution."
                ),
                where=where,
                level=Severity.INFO,
                got=n_zero,
            )
        )

    # ── Domain splitting or global ────────────────────────────────────────
    w_out = w_orig.copy()
    results: list[tuple[str, TrimResult]] = []
    by_cols: list[str] | None = None
    null_by: dict[str, np.ndarray] = {}

    if config.by is not None:
        by_cols = [config.by] if isinstance(config.by, str) else list(config.by)
        missing = [c for c in by_cols if c not in df.columns]
        if missing:
            raise WeightingError.missing_columns(
                where=where,
                param="by",
                missing=missing,
                available=list(df.columns),
                hint="Check that all by= columns exist in the data.",
            )

    # Out-of-scope rows take no part: they neither inform the threshold nor
    # receive redistributed mass.
    parts: list[tuple[str, np.ndarray | None]]
    if by_cols is None:
        parts = [("(global)", scope)]
    else:
        domains, null_by = _domain_masks(df, by_cols)
        if scope is not None:
            null_by = {c: m & scope for c, m in null_by.items()}
            domains = [(d, m & scope) for d, m in domains]
        parts = [(d, m) for d, m in domains if m.any()]

    infeasible: list[dict] = []
    for label, mask in parts:
        w_in = w_out if mask is None else w_out[mask]
        result = _trim_domain(w_in, config, domain_label=label, sample=sample, where=where)
        if result is None:
            continue
        if config.redistribute and (bad := _infeasible_bound(w_in, result, label)):
            infeasible.append(bad)
        if mask is None:
            w_out = result.weights
        else:
            w_out[mask] = result.weights
        results.append((label, result))

    if infeasible:
        raise WeightingError.trim_infeasible(where=where, domains=infeasible)

    unconverged = [(label, r) for label, r in results if not r.converged]
    if unconverged and on_nonconvergence == "error":
        raise WeightingError.not_converged(
            where=where,
            method="trim",
            what="Trimming",
            max_iter=config.max_iter,
            got={"domains": [label for label, _ in unconverged], "max_iter": config.max_iter},
            expected={"tol": config.tol},
            hint=f"Increase {param} (now {config.max_iter}) or relax tol (now {config.tol:g}).",
        )
    for label, r in results:
        _emit_audit(
            sample,
            r,
            domain=label,
            where=where,
            # A weight replaced in place has no column from before to name.
            wgts=None if replace else (wgt, target_wgt),
            by=by_cols,
        )
        if not r.converged:
            sample.warn(
                WeightingWarning(
                    code=Code.WEIGHTING_NOT_CONVERGED,
                    title="Trimming did not converge",
                    detail=(
                        f"Domain {label!r}: max_iter={config.max_iter} reached "
                        f"without convergence (tol={config.tol}). "
                        f"Iterations run: {r.iterations}."
                    ),
                    where=where,
                    level=finding_level(on_nonconvergence),
                    param=param,
                    expected={"tol": config.tol},
                    got={"domain": label, "iterations": r.iterations},
                    hint=f"Increase {param} or relax tol.",
                )
            )

    # ── Warn if weight sum changed without redistribution ─────────────────
    if not config.redistribute:
        sum_before = float(np.sum(w_orig[w_orig > 0]))
        sum_after = float(np.sum(w_out[w_orig > 0]))
        if abs(sum_after - sum_before) > config.tol * max(sum_before, 1.0):
            sample.warn(
                WeightingWarning(
                    code=Code.WEIGHT_SUM_CHANGED,
                    title="Total weight sum changed",
                    detail=(
                        f"Weight sum changed from {sum_before:.4f} to {sum_after:.4f} "
                        f"({100 * (sum_after - sum_before) / sum_before:+.2f}%). "
                        "Set redistribute=True to preserve the total weight sum."
                    ),
                    where=where,
                    # Recorded, not raised: redistribute=False asked for exactly this.
                    level=Severity.INFO,
                    hint="Use redistribute=True to avoid changing the weighted sample size.",
                )
            )

    # ── Write back main weight ────────────────────────────────────────────
    df = df.with_columns(pl.Series(name=target_wgt, values=w_out))

    if update_design_wgts:
        sample._push_design()
        # Provenance only, and deliberately so: standalone trimming breaks the
        # constraints a calibration asserted, so centering afterwards would
        # claim a calibration that no longer holds. (R keeps centering here.)
        # The supported route for calibrated-and-trimmed is the integrated
        # trimming= cycle, which ends satisfying the controls.
        sample._design = sample._design.update(
            wgt=target_wgt,
            # Kept unless replaced below by the adjusted replicates. Untrimmed
            # ones do not go with the trimmed weight.
            rep_wgts=None if ignore_reps else sample._design.rep_wgts,
            wgt_adjustment=WgtAdjustment(kind="trimming", prev_wgt=wgt, new_wgt=target_wgt),
        )

    # ── Adjust replicate weights ──────────────────────────────────────────
    # Replicates get the same proportional adjustment as the main weight.
    # factor[i] = w_out[i] / w_orig[i] — computed once, applied to all reps.
    #
    # Scenario A — direct trim (replace=False):
    #   New rep columns are created as {target_wgt}1, {target_wgt}2, ...
    #   rep_wgts.prefix is updated to target_wgt — consistent with rake/poststratify.
    #
    # Scenario B — trim called by parent method (replace=True):
    #   Rep columns are modified in-place under their existing names.
    #   No metadata update — the parent method owns the design update.
    if design.rep_wgts is not None and not ignore_reps:
        rep_cols = design.rep_wgts.columns
        if rep_cols:
            with np.errstate(divide="ignore", invalid="ignore"):
                factors = np.where(w_orig > 0, w_out / w_orig, 1.0)

            rep_mat = df.select(rep_cols).to_numpy().astype(np.float64, order="C")
            adjusted_rep_mat = rep_mat * factors[:, np.newaxis]

            if replace:
                # In-place: overwrite existing rep columns
                df = df.with_columns(
                    [
                        pl.Series(name=col, values=adjusted_rep_mat[:, i])
                        for i, col in enumerate(rep_cols)
                    ]
                )
            else:
                # New columns: {target_wgt}1, {target_wgt}2, ...
                n_reps = len(rep_cols)
                new_rep_names = [f"{target_wgt}{i}" for i in range(1, n_reps + 1)]
                df = df.with_columns(
                    [
                        pl.Series(name=name, values=adjusted_rep_mat[:, i])
                        for i, name in enumerate(new_rep_names)
                    ]
                )
                if update_design_wgts:
                    sample._design = sample._design.update(
                        rep_wgts=msgspec.structs.replace(
                            design.rep_wgts, prefix=target_wgt, n_reps=n_reps
                        )
                    )

    # ── Flush to sample ───────────────────────────────────────────────────
    sample._data = df
    record_null_rows(
        sample,
        null_by,
        where=where,
        param="by",
        prev_wgt=wgt,
        wgt_name=wgt,
        action="are in no trimming domain",
        outcome="they are not trimmed",
    )
    return sample


# ---------------------------------------------------------------------------
# Domain helpers
# ---------------------------------------------------------------------------


def _domain_masks(
    df: pl.DataFrame, by_cols: list[str]
) -> tuple[list[tuple[str, np.ndarray]], dict[str, np.ndarray]]:
    """Row masks per trimming domain, in sorted order, and per ``by`` column the
    rows a null leaves in no domain."""
    n = df.height
    groups = (
        df.select(by_cols)
        .with_row_index("__svy_i")
        .group_by(by_cols)
        .agg(pl.col("__svy_i"))
        .sort(by_cols, nulls_last=True)
    )
    domains: list[tuple[str, np.ndarray]] = []
    for *vals, idx in groups.iter_rows():
        if any(v is None for v in vals):
            continue
        mask = np.zeros(n, dtype=bool)
        mask[np.asarray(idx, dtype=np.int64)] = True
        label = str(vals[0]) if len(vals) == 1 else "__".join(str(v) for v in vals)
        domains.append((label, mask))
    nulls = {c: df.get_column(c).is_null().to_numpy() for c in by_cols}
    return domains, {c: m for c, m in nulls.items() if m.any()}


def _trim_domain(
    w: np.ndarray,
    config: TrimConfig,
    domain_label: str,
    sample: Sample,
    where: str,
) -> TrimResult | None:
    """
    Resolve thresholds, call the engine with flat args, pack TrimResult.
    Returns None if domain is skipped (too small).
    """
    n_positive = int(np.sum(w > 0))

    if n_positive < config.min_cell_size:
        sample.warn(
            WeightingWarning(
                code=Code.DOMAIN_SKIPPED,
                title="Domain skipped — cell too small",
                detail=(
                    f"Domain {domain_label!r} has {n_positive} positive-weight unit(s), "
                    f"below min_cell_size={config.min_cell_size}. Trimming skipped."
                ),
                where=where,
                level=Severity.WARNING,
                hint="Increase min_cell_size or combine small domains.",
            )
        )
        return None

    # Resolve ThresholdSpec → float before passing to engine
    w_pos = w[w > 0].astype(np.float64)
    upper_val: float | None = (
        resolve_threshold(config.upper, w_pos) if config.upper is not None else None
    )
    lower_val: float | None = (
        resolve_threshold(config.lower, w_pos) if config.lower is not None else None
    )

    # Call Rust engine with flat primitives only
    assert rust_trim_weights is not None  # noqa: S101
    (
        trimmed_weights,
        n_trimmed_upper,
        n_trimmed_lower,
        weight_sum_before,
        weight_sum_after,
        ess_before,
        ess_after,
        iterations,
        converged,
    ) = rust_trim_weights(
        np.asarray(w, dtype=np.float64),
        upper_val,
        lower_val,
        config.redistribute,
        config.max_iter,
        config.tol,
    )

    # Pack into TrimResult for audit and return
    return TrimResult(
        weights=trimmed_weights,
        upper_threshold=upper_val,
        lower_threshold=lower_val,
        n_trimmed_upper=n_trimmed_upper,
        n_trimmed_lower=n_trimmed_lower,
        weight_sum_before=weight_sum_before,
        weight_sum_after=weight_sum_after,
        ess_before=ess_before,
        ess_after=ess_after,
        iterations=iterations,
        converged=converged,
    )


def _infeasible_bound(w: np.ndarray, r: TrimResult, domain: str) -> dict | None:
    """The bound redistribution cannot honour in this domain, or None.

    The total of the positive weights fits within [lower, upper] only if their
    mean does. Otherwise the engine ends with every weight at the bound and the
    excess (or deficit) is lost, while still reporting convergence.
    """
    pos = w[w > 0]
    if pos.size == 0:
        return None
    mean = float(pos.mean())
    if r.upper_threshold is not None and mean > r.upper_threshold * (1 + 1e-9):
        bound, value = "upper", r.upper_threshold
    elif r.lower_threshold is not None and mean < r.lower_threshold * (1 - 1e-9):
        bound, value = "lower", r.lower_threshold
    else:
        return None
    return {
        "domain": domain,
        "bound": bound,
        "value": value,
        "n": int(pos.size),
        "total": float(pos.sum()),
        "mean": mean,
        "min": float(pos.min()),
        "max": float(pos.max()),
    }


def _emit_audit(
    sample: Sample,
    result: TrimResult,
    domain: str,
    where: str,
    wgts: tuple[str, str] | None,
    by: list[str] | None,
) -> None:
    sample.warn(
        WeightingWarning(
            code=Code.WEIGHT_ADJ_AUDIT,
            title=f"Trim audit — domain {domain!r}",
            detail=(
                f"domain={domain!r}, "
                f"upper={result.upper_threshold}, lower={result.lower_threshold}, "
                f"n_trimmed_upper={result.n_trimmed_upper}, "
                f"n_trimmed_lower={result.n_trimmed_lower}, "
                f"ess_before={result.ess_before:.2f}, ess_after={result.ess_after:.2f}, "
                f"iterations={result.iterations}, converged={result.converged}"
            ),
            where=where,
            level=Severity.INFO,
            extra={
                "domain": domain,
                "by": by,
                "prev_wgt": wgts[0] if wgts else None,
                "new_wgt": wgts[1] if wgts else None,
                "upper_threshold": result.upper_threshold,
                "lower_threshold": result.lower_threshold,
                "n_trimmed_upper": result.n_trimmed_upper,
                "n_trimmed_lower": result.n_trimmed_lower,
                "weight_sum_before": result.weight_sum_before,
                "weight_sum_after": result.weight_sum_after,
                "ess_before": result.ess_before,
                "ess_after": result.ess_after,
                "iterations": result.iterations,
                "converged": result.converged,
            },
        )
    )
