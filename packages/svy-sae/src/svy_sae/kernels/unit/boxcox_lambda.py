import jax.numpy as jnp
import numpy as np

from svy_sae.kernels.unit.boxcox import boxcox_transform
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
    """Box-Cox lambda maximizing the REML likelihood of the geometric-mean-scaled transform."""
    from scipy.optimize import minimize_scalar

    X_mat = jnp.array(X_mat)
    y_raw = jnp.array(y_raw)
    area_indices = jnp.array(area_indices)

    n_obs = len(y_raw)
    reml_df = n_obs - np.linalg.matrix_rank(np.asarray(X_mat))
    log_gm = jnp.mean(jnp.log(y_raw))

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

        # Dividing the transform by gm^(lambda - 1) makes its Jacobian 1, so REML values
        # compare across lambda; scaling data by c lowers REML by (n - rank X) log c.
        log_scale = jnp.log(yt_std_safe) - (lmbda - 1.0) * log_gm
        profile_ll = -0.5 * neg_2_ll_scaled - reml_df * log_scale

        return -float(profile_ll)

    result = minimize_scalar(
        neg_profile_loglike, bounds=interval, method="bounded", options={"xatol": 1e-7}
    )

    return float(result.x)
