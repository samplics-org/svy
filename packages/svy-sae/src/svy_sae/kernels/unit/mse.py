import numpy as np


def variance_components_cov_bhf(
    sigma_u2: float, sigma_e2: float, n_i_sample: np.ndarray
) -> np.ndarray:
    """Inverse Fisher information of [sigma_e^2, sigma_u^2] for the BHF model.

    `n_i_sample` holds the sample size of every area the model was fitted on.
    """
    n_i = np.asarray(n_i_sample, dtype=np.float64)
    Vi = sigma_u2 + sigma_e2 / n_i

    info_ee = 0.5 * np.sum((n_i - 1.0) / sigma_e2**2 + 1.0 / (n_i * Vi) ** 2)
    info_uu = 0.5 * np.sum(1.0 / Vi**2)
    info_eu = 0.5 * np.sum(1.0 / (n_i * Vi**2))

    return np.linalg.inv(np.array([[info_ee, info_eu], [info_eu, info_uu]]))


def variance_components_bias_ml(
    X: np.ndarray,
    area_index: np.ndarray,
    n_areas: int,
    sigma_e2: float,
    sigma_u2: float,
    beta_cov: np.ndarray,
    var_cov_params: np.ndarray,
) -> np.ndarray:
    """Second-order bias of the ML estimates of [sigma_e^2, sigma_u^2]; REML has none."""
    n_i = np.bincount(area_index, minlength=n_areas)
    X_sum = np.column_stack(
        [np.bincount(area_index, weights=X[:, j], minlength=n_areas) for j in range(X.shape[1])]
    )
    Vi_X_sum = X_sum / (sigma_e2 + n_i * sigma_u2)[:, None]
    Vi_X = (X - sigma_u2 * Vi_X_sum[area_index]) / sigma_e2
    # ML's score has mean -tr((X'V^-1 X)^-1 X'V^-1 V_k V^-1 X) / 2, not zero.
    score = [-0.5 * np.sum((a @ beta_cov) * a) for a in (Vi_X, Vi_X_sum)]
    return np.asarray(var_cov_params) @ np.array(score)


def analytical_mse_bhf(
    sigma_u2: float,
    sigma_e2: float,
    beta_cov: np.ndarray,
    X_pop_means: np.ndarray,
    n_i_sample: np.ndarray,
    var_cov_params: np.ndarray | None = None,
    X_smp_means: np.ndarray | None = None,
    var_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Prasad-Rao MSE (g1 + g2 + 2*g3) of the BHF EBLUP.

    Without `X_smp_means`, g2 uses the population means; without `var_cov_params`, g3 is 0.
    `var_bias` is the bias of [sigma_e^2, sigma_u^2], which g1 carries into the MSE.
    """
    n_i = np.asarray(n_i_sample, dtype=np.float64)
    beta_cov = np.asarray(beta_cov, dtype=np.float64)
    X_pop_means = np.asarray(X_pop_means, dtype=np.float64)

    ratio = sigma_e2 / np.maximum(n_i, 1e-6)
    gamma = sigma_u2 / (sigma_u2 + ratio)
    gamma = np.where(n_i > 0, gamma, 0.0)

    g1 = sigma_u2 * (1.0 - gamma)

    # Term: (X_i - gamma_i * X_s_i)' V_beta (X_i - gamma_i * X_s_i)
    if X_smp_means is not None:
        X_scaled = X_pop_means - gamma[:, None] * np.asarray(X_smp_means, dtype=np.float64)
    else:
        X_scaled = X_pop_means * (1.0 - gamma)[:, None]
    g2 = np.sum((X_scaled @ beta_cov) * X_scaled, axis=1)

    if var_cov_params is not None:
        vc = np.asarray(var_cov_params, dtype=np.float64)
        Vi = sigma_u2 + ratio

        dg_dse2 = -sigma_u2 / (np.maximum(n_i, 1e-6) * Vi**2)
        dg_dsu2 = ratio / Vi**2

        # The V_i factor gives g3 the units of y^2, like g1 and g2; the result reduces
        # to the classic Prasad-Rao g3.
        g3 = Vi * (
            (dg_dse2**2 * vc[0, 0]) + (dg_dsu2**2 * vc[1, 1]) + 2.0 * (dg_dse2 * dg_dsu2 * vc[0, 1])
        )
        g3 = np.where(n_i > 0, g3, 0.0)
        mse = g1 + g2 + 2.0 * g3
    else:
        # Without the variance-parameter covariance the MSE is underestimated.
        mse = g1 + g2

    if var_bias is not None:
        dg1_dse2 = gamma**2 / np.maximum(n_i, 1e-6)
        dg1_dsu2 = (1.0 - gamma) ** 2
        mse = mse - (dg1_dse2 * var_bias[0] + dg1_dsu2 * var_bias[1])

    return mse
