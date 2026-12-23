import numpy as np


def estimate_mse_prasad_rao(
    X: np.ndarray,
    y: np.ndarray,
    D: np.ndarray,
    beta_hat: np.ndarray,
    sigma_u2: float,
    beta_cov: np.ndarray,
    method: str = "REML",
    w: np.ndarray | float = 1.0,
    xp=np,
) -> tuple[np.ndarray, np.ndarray]:
    """EBLUPs and their Prasad-Rao MSE, with the Datta-Lahiri (2000) bias term under ML.

    The bootstrap passes xp=jnp, and w = 0 on padded areas.
    """
    V = sigma_u2 + D
    gamma = sigma_u2 / V
    B = D / V
    estimates = gamma * y + (1 - gamma) * (X @ beta_hat)

    g1 = gamma * D
    g2 = B**2 * xp.sum((X @ beta_cov) * X, axis=1)
    var_sigma2 = 2.0 / xp.sum(w * (1.0 / V) ** 2)
    g3 = B**2 * var_sigma2 / V
    mse = g1 + g2 + 2 * g3
    if method == "ML":
        mse = mse - _ml_sigma2_bias(X, D, sigma_u2, beta_cov, w, xp) * B**2
    return estimates, mse


def _ml_sigma2_bias(X, D, sigma_u2, beta_cov, w=1.0, xp=np):
    """Second-order bias of the ML estimate of sigma_u^2 (Datta and Lahiri 2000); negative."""
    V_inv = 1.0 / (sigma_u2 + D)
    Xt_Vi2_X = (X.T * (V_inv**2)) @ X
    return -xp.trace(beta_cov @ Xt_Vi2_X) / xp.sum(w * V_inv**2)


def estimate_mse_synthetic(
    X_out: np.ndarray,
    X: np.ndarray,
    D: np.ndarray,
    sigma_u2: float,
    beta_cov: np.ndarray,
    method: str = "REML",
    w: np.ndarray | float = 1.0,
    xp=np,
) -> np.ndarray:
    """MSE of the synthetic estimate x'beta for areas outside the sample."""
    mse = sigma_u2 + xp.sum((X_out @ beta_cov) * X_out, axis=1)
    if method == "ML":
        # g1 = sigma_u^2 has unit derivative, so its plug-in bias is b itself and the
        # correction is -b, the B_d -> 1 limit of the in-sample -b * B_d^2. Not +b.
        mse = mse - _ml_sigma2_bias(X, D, sigma_u2, beta_cov, w, xp)
    return mse
