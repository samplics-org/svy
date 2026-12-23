import jax.numpy as jnp
import numpy as np

from jax import Array


def variance_components_cov_bhf(sigma_u2: float, sigma_e2: float, n_i_sample: Array) -> Array:
    """Inverse Fisher information of [sigma_e^2, sigma_u^2] for the BHF model.

    `n_i_sample` holds the sample size of every area the model was fitted on.
    """
    n_i = jnp.asarray(n_i_sample, dtype=jnp.float64)
    Vi = sigma_u2 + sigma_e2 / n_i

    info_ee = 0.5 * jnp.sum((n_i - 1.0) / sigma_e2**2 + 1.0 / (n_i * Vi) ** 2)
    info_uu = 0.5 * jnp.sum(1.0 / Vi**2)
    info_eu = 0.5 * jnp.sum(1.0 / (n_i * Vi**2))

    return jnp.linalg.inv(jnp.array([[info_ee, info_eu], [info_eu, info_uu]]))


def variance_components_bias_ml(
    X: np.ndarray,
    area_index: np.ndarray,
    n_areas: int,
    sigma_e2: float,
    sigma_u2: float,
    beta_cov: np.ndarray,
    var_cov_params: Array,
) -> np.ndarray:
    """Second-order bias of the ML estimates of [sigma_e^2, sigma_u^2]; REML has none."""
    n_i = np.bincount(area_index, minlength=n_areas)
    X_sum = np.zeros((n_areas, X.shape[1]))
    np.add.at(X_sum, area_index, X)
    Vi_X_sum = X_sum / (sigma_e2 + n_i * sigma_u2)[:, None]
    Vi_X = (X - sigma_u2 * Vi_X_sum[area_index]) / sigma_e2
    # ML's score has mean -tr((X'V^-1 X)^-1 X'V^-1 V_k V^-1 X) / 2, not zero.
    score = [-0.5 * np.sum((a @ beta_cov) * a) for a in (Vi_X, Vi_X_sum)]
    return np.asarray(var_cov_params) @ np.array(score)


def analytical_mse_bhf(
    sigma_u2: float,
    sigma_e2: float,
    beta_cov: Array,
    X_pop_means: Array,
    n_i_sample: Array,
    var_cov_params: Array | None = None,
    X_smp_means: Array | None = None,
    var_bias: np.ndarray | None = None,
) -> Array:
    """Prasad-Rao MSE (g1 + g2 + 2*g3) of the BHF EBLUP.

    Without `X_smp_means`, g2 uses the population means; without `var_cov_params`, g3 is 0.
    `var_bias` is the bias of [sigma_e^2, sigma_u^2], which g1 carries into the MSE.
    """
    n_i = jnp.array(n_i_sample)

    ratio = sigma_e2 / jnp.maximum(n_i, 1e-6)
    gamma = sigma_u2 / (sigma_u2 + ratio)
    gamma = jnp.where(n_i > 0, gamma, 0.0)

    g1 = sigma_u2 * (1.0 - gamma)

    # Term: (X_i - gamma_i * X_s_i)' V_beta (X_i - gamma_i * X_s_i)
    if X_smp_means is not None:
        X_scaled = X_pop_means - gamma[:, None] * X_smp_means
    else:
        X_scaled = X_pop_means * (1.0 - gamma)[:, None]
    g2 = jnp.einsum("ij,jk,ik->i", X_scaled, beta_cov, X_scaled)

    if var_cov_params is not None:
        Vi = sigma_u2 + ratio

        # partial gamma / partial sigma_e^2 = -sigma_u^2 / (n_i * Vi^2)
        dg_dse2 = -sigma_u2 / (jnp.maximum(n_i, 1e-6) * Vi**2)

        # partial gamma / partial sigma_u^2 = (sigma_e^2 / n_i) / Vi^2
        dg_dsu2 = ratio / Vi**2

        # The V_i factor gives g3 the units of y^2, like g1 and g2; the result reduces
        # to the classic Prasad-Rao g3.
        var_ee = var_cov_params[0, 0]
        var_uu = var_cov_params[1, 1]
        cov_eu = var_cov_params[0, 1]

        g3 = Vi * (
            (dg_dse2**2 * var_ee) + (dg_dsu2**2 * var_uu) + 2.0 * (dg_dse2 * dg_dsu2 * cov_eu)
        )

        g3 = jnp.where(n_i > 0, g3, 0.0)

        mse = g1 + g2 + 2.0 * g3
    else:
        # Without the variance-parameter covariance the MSE is underestimated.
        mse = g1 + g2

    if var_bias is not None:
        dg1_dse2 = gamma**2 / jnp.maximum(n_i, 1e-6)
        dg1_dsu2 = (1.0 - gamma) ** 2
        mse = mse - (dg1_dse2 * var_bias[0] + dg1_dsu2 * var_bias[1])

    return mse
