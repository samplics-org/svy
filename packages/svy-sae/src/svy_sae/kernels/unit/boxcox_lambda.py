import jax.numpy as jnp

from svy_sae.kernels.unit.boxcox import boxcox_log_jacobian, boxcox_transform
from svy_sae.kernels.unit.lmm import fit_lmm_reml


def estimate_boxcox_lambda(
    X_mat: jnp.ndarray,  # Scaled Design Matrix (should include intercept)
    y_raw: jnp.ndarray,  # Original positive y (UNSCALED)
    area_indices: jnp.ndarray,
    n_areas: int,
    interval: tuple = (-2.0, 2.0),
    tol: float = 1e-5,
    max_iter: int = 100,
) -> float:
    """Box-Cox lambda maximizing the REML profile log-likelihood."""
    from scipy.optimize import minimize_scalar

    X_mat = jnp.array(X_mat)
    y_raw = jnp.array(y_raw)
    area_indices = jnp.array(area_indices)

    n_obs = len(y_raw)

    def neg_profile_loglike(lmbda):
        y_trans = boxcox_transform(y_raw, lmbda)

        # Standardized: lambda changes the scale drastically, which destabilizes the fit.
        yt_mean = jnp.mean(y_trans)
        yt_std = jnp.std(y_trans)
        yt_std_safe = jnp.where(yt_std > 1e-9, yt_std, 1.0)
        y_trans_scaled = (y_trans - yt_mean) / yt_std_safe

        init_params = jnp.array([-0.5, -0.5])

        # The search needs only the criterion value, so skip the Hessian.
        opt_result = fit_lmm_reml(
            init_params,
            X_mat,
            y_trans_scaled,
            area_indices,
            n_areas,
            tol=tol,
            max_iter=max_iter,
            compute_hessian=False,
        )

        if not opt_result.success:
            return 1e12  # Soft penalty for convergence failure

        neg_2_ll_scaled = opt_result.fun

        ll_scaled = -0.5 * neg_2_ll_scaled

        # Undo the standardization: LL(y) = LL(y_scaled) - n * log(sd).
        ll_unscaled = ll_scaled - n_obs * jnp.log(yt_std_safe)

        jacobian = boxcox_log_jacobian(y_raw, lmbda)

        profile_ll = ll_unscaled + jacobian

        return -float(profile_ll)

    result = minimize_scalar(
        neg_profile_loglike, bounds=interval, method="bounded", options={"xatol": 1e-3}
    )

    return float(result.x)
