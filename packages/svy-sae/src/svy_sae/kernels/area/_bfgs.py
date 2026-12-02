"""BFGS with the restarts the area-level fits share; traceable under jit and vmap."""

import jax.numpy as jnp

from jax import grad, lax
from jax.scipy.optimize import minimize

from svy_sae.kernels.area.fit import _GRAD_ATOL, _MAX_RESTARTS


def minimize_restarted(loss, init, args, n, tol, max_iter):
    """Minimise loss(x, *args) / n with restarts; returns (x, converged by the gradient)."""

    def scaled(params, *a):
        return loss(params, *a) / n

    def grad_norm(x):
        return jnp.linalg.norm(grad(scaled)(x, *args))

    def run(x):
        r = minimize(
            scaled, x, method="BFGS", options={"maxiter": max_iter, "gtol": tol}, args=args
        )
        return r.x, r.status

    x, status = run(init)

    def stalled(state):
        return jnp.logical_and(grad_norm(state[0]) >= _GRAD_ATOL, state[1] < _MAX_RESTARTS)

    def restart(state):
        x, s = run(state[0])
        return x, state[1] + 1, s

    x, _, status = lax.while_loop(stalled, restart, (x, 1, status))
    return x, jnp.logical_or(status == 0, grad_norm(x) < _GRAD_ATOL)
