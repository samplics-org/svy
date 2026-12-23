"""Forward and inverse Fay-Herriot transformations, and E[g^-1(T)] for T ~ N(m, s2)."""

import jax.numpy as jnp
import numpy as np

from jax.scipy.special import expit


# Trapezoid on z in [-10, 10], not Gauss-Hermite: expit's poles at +-i*pi stall
# Gauss-Hermite once sd > 2; this stays within 1e-13 of quadrature for sd up to 20.
_Z = np.linspace(-10.0, 10.0, 801)
_Z_NODES = jnp.asarray(_Z)
_Z_WEIGHTS = jnp.asarray(np.exp(-0.5 * _Z**2) / np.exp(-0.5 * _Z**2).sum())


def forward(kind: str, y):
    if kind == "log":
        return jnp.log(y)
    if kind == "arcsin":
        return jnp.arcsin(jnp.sqrt(y))
    if kind == "logit":
        return jnp.log(y) - jnp.log1p(-y)
    raise ValueError(f"unknown transformation {kind!r}")


def inverse(kind: str, t):
    if kind == "log":
        return jnp.exp(t)
    if kind == "arcsin":
        return jnp.sin(t) ** 2
    if kind == "logit":
        return expit(t)
    raise ValueError(f"unknown transformation {kind!r}")


def naive(kind: str, t):
    # sin^2 folds back past the ends of [0, pi/2], so a naive estimate there is clipped.
    if kind == "arcsin":
        t = jnp.clip(t, 0.0, jnp.pi / 2)
    return inverse(kind, t)


def expected_inverse(kind: str, m, s2):
    """E[g^-1(T)] for T ~ N(m, s2), over the real line."""
    if kind == "log":
        return jnp.exp(m + s2 / 2)
    if kind == "arcsin":
        return 0.5 * (1.0 - jnp.cos(2 * m) * jnp.exp(-2 * s2))
    if kind == "logit":
        t = m[..., None] + jnp.sqrt(s2)[..., None] * _Z_NODES
        return jnp.sum(_Z_WEIGHTS * expit(t), axis=-1)
    raise ValueError(f"unknown transformation {kind!r}")


def backtransform(kind: str, method: str, m, s2):
    """Point estimate on the original scale; for `crude`, `s2` is the analytical MSE."""
    if method == "naive":
        return naive(kind, m)
    return expected_inverse(kind, m, s2)
