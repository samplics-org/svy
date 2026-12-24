"""Pseudo-EBLUP with survey weights (You and Rao 2002; Guadarrama, Molina and Rao 2018)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


def pseudo_design_stats(X, mask, w):
    """Replicate-invariant weighted design quantities for `pseudo_eblup_from_stats`."""
    w = w * mask
    W = jnp.sum(w, axis=1)
    W_safe = jnp.where(W > 0, W, 1.0)
    wx = w[:, :, None] * X
    sum_wx = jnp.sum(wx, axis=1)
    x_bar = sum_wx / W_safe[:, None]
    delta2 = jnp.sum(w**2, axis=1) / W_safe**2
    Xt_WX = jnp.einsum("ijk,ijl->kl", wx, X)
    return w, W, W_safe, wx, sum_wx, x_bar, delta2, Xt_WX


def pseudo_eblup_from_stats(y, stats, sigma_e2, sigma_u2):
    """Weighted beta, area effects and shrinkage from precomputed design stats."""
    w, W, W_safe, wx, sum_wx, x_bar, delta2, Xt_WX = stats
    y_bar = jnp.sum(w * y, axis=1) / W_safe
    gamma = jnp.where(W > 0, sigma_u2 / (sigma_u2 + sigma_e2 * delta2), 0.0)

    num = jnp.einsum("ijk,ij->k", wx, y) - jnp.einsum("i,i,ik->k", gamma, y_bar, sum_wx)
    den = Xt_WX - jnp.einsum("i,ik,il->kl", gamma, sum_wx, x_bar)
    padded = jnp.diag(den) == 0
    beta = jnp.linalg.solve(den + jnp.diag(jnp.where(padded, 1.0, 0.0)), num)
    u = gamma * (y_bar - x_bar @ beta)
    return beta, u, gamma


@jax.jit
def pseudo_eblup(y, X, mask, w, sigma_e2, sigma_u2):
    """Weighted beta, area effects and shrinkage, on padded (areas, units) arrays.

    The variance components come from the unweighted fit. Areas without units get
    gamma 0; all-zero (padded) covariate columns get beta 0.
    """
    return pseudo_eblup_from_stats(y, pseudo_design_stats(X, mask, w), sigma_e2, sigma_u2)


class PseudoMoments(NamedTuple):
    """What the pseudo-EBLUP's MSE needs from the sample, one row per fitted area."""

    n: np.ndarray
    delta2: np.ndarray  # sum of squared weights over the squared sum of weights
    gamma: np.ndarray
    x_bar: np.ndarray
    A_inv: np.ndarray  # beta = A_inv @ sum(z y)
    z_sum: np.ndarray
    cross: np.ndarray  # A_inv @ cross: covariance of beta with the area's own error
    beta_cov: np.ndarray


def pseudo_moments(
    X: np.ndarray,
    w: np.ndarray,
    area_index: np.ndarray,
    n_areas: int,
    sigma_e2: float,
    sigma_u2: float,
) -> PseudoMoments:
    # NumPy, not JAX: run eagerly, each jnp op would compile per sample shape.
    def by_area(values: np.ndarray) -> np.ndarray:
        out = np.zeros((n_areas,) + values.shape[1:])
        np.add.at(out, area_index, values)
        return out

    share = w / by_area(w)[area_index]
    delta2 = by_area(share**2)
    gamma = sigma_u2 / (sigma_u2 + sigma_e2 * delta2)
    x_bar = by_area(share[:, None] * X)
    z = w[:, None] * (X - (gamma[:, None] * x_bar)[area_index])
    z_sum = by_area(z)
    A_inv = np.linalg.inv(X.T @ z)
    return PseudoMoments(
        n=np.bincount(area_index, minlength=n_areas),
        delta2=delta2,
        gamma=gamma,
        x_bar=x_bar,
        A_inv=A_inv,
        z_sum=z_sum,
        cross=sigma_e2 * gamma[:, None] * by_area(share[:, None] * z)
        - sigma_u2 * (1.0 - gamma)[:, None] * z_sum,
        beta_cov=A_inv @ (sigma_e2 * z.T @ z + sigma_u2 * z_sum.T @ z_sum) @ A_inv.T,
    )


def analytical_mse_pseudo(
    moments: PseudoMoments,
    sigma_e2: float,
    sigma_u2: float,
    var_cov_params: jax.Array,
    X_target: np.ndarray,
    area_of: np.ndarray,
    N: np.ndarray | None = None,
    var_bias: np.ndarray | None = None,
) -> np.ndarray:
    """MSE of the pseudo-EBLUP at the covariate means `X_target`.

    - You and Rao (2002), plus the two covariances they leave out: of beta (Torabi and
      Rao 2010) and of the variance components with the error at known parameters.
    - `area_of` is each row's fitted area, -1 if unsampled. With sizes `N` the target is
      the finite population mean. `var_bias` is the bias of the variance components.
    """
    s = moments
    c = np.array([sigma_u2, -sigma_e2])
    g3 = s.delta2**2 / (sigma_u2 + sigma_e2 * s.delta2) ** 3 * (c @ np.asarray(var_cov_params) @ c)
    # Only the BLUP's error is independent of the variance estimates. The covariance is
    # -2 g3 (1 - ratio), and the ratio is 1 with equal weights.
    ratio = (sigma_e2 / s.n) / (sigma_u2 + sigma_e2 / s.n) / (1.0 - s.gamma)

    def at(values: np.ndarray) -> np.ndarray:
        unsampled = np.zeros((1,) + values.shape[1:])
        return np.concatenate((values, unsampled))[area_of]

    gamma = at(s.gamma)
    r = X_target - gamma[:, None] * at(s.x_bar)
    g2 = np.einsum("ij,jk,ik->i", r, s.beta_cov, r)
    cross = np.einsum("ij,jk,ik->i", r, s.A_inv, at(s.cross))
    mse = (1.0 - gamma) * sigma_u2 + g2 + 2.0 * cross + 2.0 * at(g3 * ratio)

    if var_bias is not None:
        mse = mse - (gamma**2 * at(s.delta2) * var_bias[0] + (1.0 - gamma) ** 2 * var_bias[1])
    if N is not None:
        shared = np.einsum("ij,jk,ik->i", r, s.A_inv, at(s.z_sum))
        mse = mse + (1.0 - 2.0 * gamma - 2.0 * shared) * sigma_e2 / N
    return mse
