"""Moving between the original and model scales, and benchmarking the point estimates."""

import dataclasses
import warnings

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from svy.errors import ModelError, ModelWarning, UsageError
from svy_sae.kernels.area.scale import backtransform as _backtransform
from svy_sae.kernels.area.scale import forward as _forward
from svy_sae.kernels.benchmark import apply_benchmark
from svy_sae.results import BenchmarkReport


_PACKAGE_DIR = str(Path(__file__).parents[1])


def _has_second_order_mse(spec, mse_method: str) -> bool:
    return spec is not None and spec.backtransform == "bc" and mse_method == "analytical"


def _check_transform_mse(spec, mse_method: str, spatial: bool) -> None:
    """Reject combinations with no MSE estimator before any data is read."""
    if spec is None:
        return
    name = f"{type(spec).__name__}(backtransform={spec.backtransform!r})"
    if mse_method == "bootstrap":
        if spatial and spec.backtransform == "crude":
            raise UsageError(
                title="No bootstrap MSE for the crude back-transform with SAR effects",
                detail=(
                    f"{name} adds half the analytical MSE to each refit's estimate. With "
                    "SAR effects that MSE has no upper bound as the area variance nears "
                    "zero, so one such refit makes the bootstrap MSE infinite."
                ),
                param="mse",
                got="bootstrap",
                expected="analytical",
                hint=(
                    "Pass mse='analytical', or transformation=LogTransform() (the "
                    "default 'bc') to use the bootstrap."
                ),
            )
        return
    if spec.backtransform == "naive":
        raise UsageError(
            title="No analytical MSE for the naive back-transform",
            detail=(
                f"{name} leaves the bias of the back-transformation in the estimate, and "
                "the analytical MSE is for the bias-corrected one."
            ),
            param="mse",
            got="analytical",
            expected="bootstrap",
            hint=(
                "Pass mse='bootstrap' (n_reps=1000 by default; set rng= to reproduce), or "
                "backtransform='bc' to keep the analytical MSE."
            ),
        )


def _bad_areas(area_ids, mask, limit: int = 5) -> str:
    bad = [a for a, m in zip(area_ids, mask) if m]
    more = f" and {len(bad) - limit} more" if len(bad) > limit else ""
    return f"{bad[:limit]}{more}"


def _to_model_scale(spec, y, D, eff, area_ids):
    """Direct estimates and sampling variances on the transformed scale."""
    if spec.kind == "log":
        bad = ~(y > 0)
        if bad.any():
            raise ModelError(
                title="Direct estimates outside the transformation's domain",
                detail=f"The log needs positive direct estimates; areas {_bad_areas(area_ids, bad)} are not.",
            )
        D_t = D / y**2
    elif spec.kind == "logit":
        bad = ~((y > 0) & (y < 1))
        if bad.any():
            raise ModelError(
                title="Direct estimates outside the transformation's domain",
                detail=(
                    "The logit needs direct estimates strictly between 0 and 1; areas "
                    f"{_bad_areas(area_ids, bad)} are not."
                ),
                hint="ArcsinTransform(eff_size=...) takes estimates of 0 and 1.",
            )
        D_t = D / (y * (1 - y)) ** 2
    else:
        bad = ~((y >= 0) & (y <= 1))
        if bad.any():
            raise ModelError(
                title="Direct estimates outside the transformation's domain",
                detail=f"The arcsin needs proportions in [0, 1]; areas {_bad_areas(area_ids, bad)} are not.",
            )
        if eff is None:
            edge = (y == 0) | (y == 1)
            if edge.any():
                raise ModelError(
                    title="Sampling variance undefined at 0 and 1",
                    detail=(
                        f"Areas {_bad_areas(area_ids, edge)} have direct estimates of 0 or 1, "
                        "where the delta-method variance D / (4p(1-p)) is undefined."
                    ),
                    hint=(
                        "Pass ArcsinTransform(eff_size=...) with a column of effective "
                        "sample sizes (n / deff) to use 1 / (4n) instead."
                    ),
                )
            D_t = D / (4 * y * (1 - y))
        else:
            bad = ~(eff > 0)
            if bad.any():
                raise ModelError(
                    title="Effective sample sizes must be positive",
                    detail=f"Column {spec.eff_size!r} is not positive for areas {_bad_areas(area_ids, bad)}.",
                )
            D_t = 1.0 / (4 * eff)
    return np.asarray(_forward(spec.kind, y)), np.asarray(D_t, dtype=float)


def _to_original_scale(spec, est, est_out, mse, mse_out, s2, s2_out):
    """Back-transform point estimates; the analytical MSE follows only for `crude`, which needs it.

    s2 and s2_out are the variances of the true values given the data, on the model scale.
    """
    if spec.backtransform == "crude":
        point, point_out = np.exp(est + mse / 2), np.exp(est_out + mse_out / 2)
        return point, point_out, point**2 * mse, point_out**2 * mse_out
    point = np.asarray(_backtransform(spec.kind, spec.backtransform, est, s2))
    point_out = np.asarray(_backtransform(spec.kind, spec.backtransform, est_out, s2_out))
    # Replaced by the second-order MSE or the bootstrap; the checks above allow nothing else.
    return point, point_out, mse, mse_out


def _bootstrap_benchmark(resolved, y_direct):
    """The benchmark each bootstrap replicate applies, from the observed directs."""
    if resolved is None or resolved.direct_weights is None:
        return resolved
    m = len(y_direct)
    observed = np.bincount(
        resolved.group_index[:m],
        weights=resolved.direct_weights[:m] * y_direct,
        minlength=len(resolved.targets),
    )
    return dataclasses.replace(resolved, targets=resolved.targets - observed)


def _warn_unreliable_mse(area_ids, unreliable) -> None:
    if not unreliable.any():
        return
    warnings.warn(
        ModelWarning(
            title="Analytical MSE unreliable for some areas",
            detail=(
                f"For areas {_bad_areas(area_ids, unreliable)}, the area variance is within "
                "a standard error of zero, or the correction for estimating the model is "
                "over a quarter of the MSE."
            ),
            hint="Pass mse='bootstrap'.",
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )


def _warn_unconverged_refits(n_failed: int, n_reps: int) -> None:
    if n_failed == 0:
        return
    warnings.warn(
        ModelWarning(
            title="Bootstrap refits did not converge",
            detail=f"{n_failed} of {n_reps} bootstrap refits did not converge; "
            "they are still averaged into the MSE.",
            hint="Raise max_iter, rescale the outcome, or drop collinear covariates.",
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )


def _benchmark_points(resolved, est, est_out, area_all):
    """Benchmarked point estimates and a per-group report of the adjustment."""
    before = np.concatenate([est, est_out])
    after = np.asarray(
        apply_benchmark(
            jnp.asarray(before),
            jnp.asarray(resolved.group_index),
            jnp.asarray(resolved.weights),
            jnp.asarray(resolved.targets),
            resolved.method,
        )
    )
    mean = np.bincount(resolved.group_index, weights=resolved.weights * before)
    report = BenchmarkReport(
        method=resolved.method,
        groups=list(resolved.labels),
        targets=resolved.targets.tolist(),
        before=mean.tolist(),
    )
    # Proportions in, proportions out: ratio can push one past 1, raking below 0.
    if ((before >= 0) & (before <= 1)).all():
        out = (after < 0) | (after > 1)
        if out.any():
            warnings.warn(
                ModelWarning(
                    title="Benchmarked estimates outside [0, 1]",
                    detail=f"Areas {_bad_areas(area_all, out)} left [0, 1] after benchmarking.",
                    hint="Raking can move small proportions below 0, ratio large ones above 1.",
                ),
                stacklevel=3,
            )
    n = len(est)
    return after[:n], after[n:], report
