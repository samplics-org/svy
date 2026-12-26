import jax.numpy as jnp
import numpy as np

from svy_sae.kernels.unit.lmm import (
    _fit_from_stats,
    _padded_design_stats,
    _padded_response_stats,
    lmm_loss_ml,
    lmm_loss_reml,
)


def _boxcox_np(y: np.ndarray, lmbda: float) -> np.ndarray:
    y_safe = np.maximum(y, 1e-6)
    if abs(lmbda) < 1e-6:
        return np.log(y_safe)
    return (np.power(y_safe, lmbda) - 1.0) / lmbda


def estimate_boxcox_lambda(
    X_mat: jnp.ndarray,  # Scaled Design Matrix (should include intercept)
    y_raw: jnp.ndarray,  # Original positive y (UNSCALED)
    area_indices: jnp.ndarray,
    n_areas: int,
    interval: tuple = (-2.0, 2.0),
    tol: float = 1e-5,
    max_iter: int = 100,
    method: str = "REML",
) -> float:
    """Box-Cox lambda maximizing the likelihood of the geometric-mean-scaled transform."""
    from scipy.optimize import minimize_scalar

    X_np = np.asarray(X_mat, dtype=np.float64)
    y_np = np.asarray(y_raw, dtype=np.float64)
    idx_np = np.asarray(area_indices)

    n_obs = len(y_np)
    df = n_obs - np.linalg.matrix_rank(X_np) if method == "REML" else n_obs
    log_gm = float(np.mean(np.log(y_np)))

    # Design sufficient stats do not depend on lambda; compute once outside the 1D search.
    design, p, pb, mb = _padded_design_stats(X_np, idx_np, n_areas)
    init_params = jnp.array([-0.5, -0.5])

    def neg_profile_loglike(lmbda):
        y_trans = _boxcox_np(y_np, float(lmbda))

        # Standardized: lambda changes the scale drastically, which destabilizes the fit.
        yt_mean = float(np.mean(y_trans))
        yt_std = float(np.std(y_trans))
        yt_std_safe = yt_std if yt_std > 1e-9 else 1.0
        y_trans_scaled = (y_trans - yt_mean) / yt_std_safe

        stats = design | _padded_response_stats(X_np, y_trans_scaled, idx_np, n_areas, mb, pb)
        # The search needs only the criterion value, so skip the Hessian.
        opt_result = _fit_from_stats(
            init_params,
            stats,
            n_obs,
            p,
            pb,
            lmm_loss_reml if method == "REML" else lmm_loss_ml,
            tol,
            max_iter,
            method,
            compute_hessian=False,
        )

        if not opt_result.success:
            return 1e12  # Soft penalty for convergence failure

        neg_2_ll_scaled = float(opt_result.fun)

        # Dividing the transform by gm^(lambda - 1) makes its Jacobian 1, so likelihoods
        # compare across lambda; scaling data by c lowers them by df log c.
        log_scale = np.log(yt_std_safe) - (lmbda - 1.0) * log_gm
        profile_ll = -0.5 * neg_2_ll_scaled - df * log_scale

        return -float(profile_ll)

    result = minimize_scalar(
        neg_profile_loglike, bounds=interval, method="bounded", options={"xatol": 1e-7}
    )

    return float(result.x)
