import jax.numpy as jnp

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


def analytical_mse_bhf(
    sigma_u2: float,
    sigma_e2: float,
    beta_cov: Array,
    X_pop_means: Array,
    n_i_sample: Array,
    var_cov_params: Array | None = None,
    X_smp_means: Array | None = None,
) -> Array:
    """Prasad-Rao MSE (g1 + g2 + 2*g3) of the BHF EBLUP.

    Without `X_smp_means`, g2 uses the population means; without `var_cov_params`, g3 is 0.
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

    return mse
