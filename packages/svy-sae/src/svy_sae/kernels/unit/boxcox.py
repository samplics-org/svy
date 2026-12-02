"""Box-Cox transform and its inverse, guarded for simulation."""

from functools import partial
from typing import cast

import jax.numpy as jnp

from jax import Array, jit


@partial(jit, static_argnames=["inverse"])
def boxcox_transform(y: Array, lmbda: float, inverse: bool = False) -> Array:
    """Box-Cox transform, or its inverse, which is NaN past its pole."""
    # lmbda_safe avoids dividing by 0; the looser is_zero picks the log branch.
    lmbda_safe = jnp.where(jnp.abs(lmbda) < 1e-6, 1e-6, lmbda)
    is_zero = jnp.abs(lmbda) < 1e-4

    if inverse:
        inner = lmbda_safe * y + 1.0

        # NaN past the pole (inner <= 0): clipping instead gives astronomically large
        # values for lambda < 0. Callers map non-finite draws to 0.
        inner_safe = jnp.where(inner > 0.0, inner, jnp.nan)

        result = jnp.where(
            is_zero,
            jnp.exp(y),
            jnp.power(inner_safe, 1.0 / lmbda_safe),
        )
        return cast(Array, result)

    y_safe = jnp.maximum(y, 1e-6)

    result = jnp.where(
        is_zero,
        jnp.log(y_safe),
        (jnp.power(y_safe, lmbda) - 1.0) / lmbda_safe,
    )
    return cast(Array, result)


#: The transforms UnitLevel.ebp exposes. "log" is Box-Cox at lambda 0 — the same
#: log forward and exp inverse — so it needs no separate branch below; "none" does,
#: since no lambda makes Box-Cox the identity without also shifting by one.
TRANSFORMS = ("boxcox", "log", "none")


@partial(jit, static_argnames=["kind"])
def inverse_transform(y_trans: Array, lmbda: float, kind: str = "boxcox") -> Array:
    """Invert the transform `kind`; `lmbda` must be a float even when unused, as it is traced."""
    if kind == "boxcox":
        return boxcox_transform(y_trans, lmbda, inverse=True)
    if kind == "log":
        return cast(Array, jnp.exp(y_trans))
    if kind == "none":
        return y_trans
    raise ValueError(f"unknown transformation {kind!r}; expected one of {TRANSFORMS}")


@jit
def boxcox_log_jacobian(y: Array, lmbda: float) -> Array:
    """Log-Jacobian (lambda - 1) * sum(log(y)) of the Box-Cox transform."""
    y_safe = jnp.maximum(y, 1e-6)
    return (lmbda - 1.0) * jnp.sum(jnp.log(y_safe))
