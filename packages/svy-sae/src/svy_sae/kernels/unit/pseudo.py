"""Pseudo-EBLUP with survey weights (You and Rao 2002; Guadarrama, Molina and Rao 2018)."""

import jax
import jax.numpy as jnp


@jax.jit
def pseudo_eblup(y, X, mask, w, sigma_e2, sigma_u2):
    """Weighted beta, area effects and shrinkage, on padded (areas, units) arrays.

    The variance components come from the unweighted fit. Areas without units get
    gamma 0; all-zero (padded) covariate columns get beta 0.
    """
    w = w * mask
    W = jnp.sum(w, axis=1)
    W_safe = jnp.where(W > 0, W, 1.0)
    y_bar = jnp.sum(w * y, axis=1) / W_safe
    wx = w[:, :, None] * X
    sum_wx = jnp.sum(wx, axis=1)
    x_bar = sum_wx / W_safe[:, None]
    delta2 = jnp.sum(w**2, axis=1) / W_safe**2
    gamma = jnp.where(W > 0, sigma_u2 / (sigma_u2 + sigma_e2 * delta2), 0.0)

    num = jnp.einsum("ijk,ij->k", wx, y) - jnp.einsum("i,i,ik->k", gamma, y_bar, sum_wx)
    den = jnp.einsum("ijk,ijl->kl", wx, X) - jnp.einsum("i,ik,il->kl", gamma, sum_wx, x_bar)
    padded = jnp.diag(den) == 0
    beta = jnp.linalg.solve(den + jnp.diag(jnp.where(padded, 1.0, 0.0)), num)
    u = gamma * (y_bar - x_bar @ beta)
    return beta, u, gamma
