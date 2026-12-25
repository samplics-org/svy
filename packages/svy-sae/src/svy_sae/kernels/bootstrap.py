"""Parametric bootstrap MSE: simulate from the fitted model, refit, compare with the truth.

- The double bootstrap repeats this once from each refit, to correct the first level's bias.
"""

import os

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from svy_sae.kernels._progress import progress_iterator


class BootstrapModel(NamedTuple):
    """What a model supplies: module-level functions, as one built per call would recompile."""

    simulate: Callable  # (params, key, data, options) -> (truth, y)
    # (y, data, options) -> (estimate, converged), then for the double bootstrap the
    # refitted params, as `simulate` takes them.
    refit: Callable
    # False runs replicates one by one, on threads: vmap runs an optimizer to the slowest
    # replicate, and holds every simulated census at once.
    vectorize: bool


class BootstrapResult(NamedTuple):
    mse: np.ndarray
    n_failed: int  # refits that did not converge, at any level, averaged in all the same
    # Largest share a single replicate has of the MSE summed over its last axis, the areas.
    top_share: np.ndarray


@partial(jax.jit, static_argnames=("model", "options"))
def _run_batch(keys, valid, params, data, model, options, inner_keys=None):
    """Summed squared errors of the `valid` replicates, the largest over areas, and the failures.

    The first axis of the errors is the level; `inner_keys` adds the second one.
    """
    levels = (keys,) if inner_keys is None else (keys, inner_keys)

    def replicate(level_keys):
        level_params, errors, converged = params, [], []
        for key in level_keys:
            truth, y = model.simulate(level_params, key, data, options)
            estimate, ok, *refitted = model.refit(y, data, options)
            errors.append((estimate - truth) ** 2)
            converged.append(ok)
            level_params = refitted[0] if refitted else None
        return jnp.stack(errors), jnp.array(converged)

    if model.vectorize:
        errors, converged = jax.vmap(replicate)(levels)
    else:
        shapes = jax.eval_shape(replicate, tuple(k[0] for k in levels))
        skipped = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), shapes)
        # Padding skips the refit: under lax.map only the taken branch runs.
        errors, converged = jax.lax.map(
            lambda slot: jax.lax.cond(slot[1], replicate, lambda _: skipped, slot[0]),
            (levels, valid),
        )
    counted = jnp.expand_dims(valid, tuple(range(1, errors.ndim)))
    errors = jnp.where(counted, errors, 0.0)
    largest = jnp.max(jnp.sum(errors, axis=-1), axis=0)
    return jnp.sum(errors, axis=0), largest, jnp.sum(valid[:, None] & ~converged)


def _in_order(run, n_batches, threads):
    if threads == 1:
        yield from map(run, range(n_batches))
        return
    with ThreadPoolExecutor(threads) as pool:
        yield from pool.map(run, range(n_batches))


def bootstrap_mse(
    model: BootstrapModel,
    params,
    data,
    options,
    keys,
    *,
    batch_size: int,
    max_threads: int | None = None,  # None takes every CPU; vectorized models use one thread
    progress=None,
    double: bool = False,
) -> BootstrapResult:
    """MSE over one replicate per row of `keys`.

    `params` and `data` are pytrees of arrays, `options` the hashable choices that select
    code. `progress` names the bar; None shows none. `double` corrects the MSE's bias with
    one replicate from each refit, whose failures count too.
    """
    n_reps = len(keys)
    # The inner level reuses the next replicate's draws: both levels then share most of
    # their Monte Carlo noise, which cancels in the ratio below.
    levels = [keys, np.roll(keys, -1, axis=0)] if double else [keys]
    # At least one, all padding, so that no replicates gives NaN rather than an error.
    n_batches = max(1, -(-n_reps // batch_size))
    # A fixed batch shape compiles once for any number of replicates.
    n_padding = n_batches * batch_size - n_reps
    padding = np.zeros((n_padding, *keys.shape[1:]), keys.dtype)
    levels = [np.concatenate([k, padding]) for k in levels]
    valid = np.arange(n_reps + n_padding) < n_reps

    def run(i):
        batch = slice(i * batch_size, (i + 1) * batch_size)
        sum_sq, largest, failed = _run_batch(
            levels[0][batch],
            valid[batch],
            params,
            data,
            model,
            options,
            levels[1][batch] if double else None,
        )
        return np.asarray(sum_sq), np.asarray(largest), int(failed)

    # process_cpu_count honours CPU affinity, but only exists from Python 3.13.
    n_cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    threads = 1 if model.vectorize else max(1, min(n_cpus, n_batches, max_threads or n_cpus))
    batches = progress_iterator(
        n_batches=n_batches,
        batch_size=batch_size,
        n_reps=n_reps,
        enabled=progress is not None,
        desc=progress,
    )
    total, top, n_failed = 0.0, 0.0, 0
    # Summed in batch order, so the result does not depend on which thread finishes first.
    for _, (sum_sq, largest, failed) in zip(batches, _in_order(run, n_batches, threads)):
        total = total + sum_sq
        top = np.maximum(top, largest)
        n_failed += failed
    pooled = np.sum(total[0], axis=-1)
    top_share = np.divide(top[0], pooled, out=np.zeros_like(pooled), where=pooled > 0)
    mse = total[0] / n_reps
    if double:
        inner = total[1] / n_reps
        # A ratio, unlike 2 mse - inner, cannot go negative.
        mse = np.divide(mse**2, inner, out=np.zeros_like(mse), where=inner != 0)
    return BootstrapResult(mse, n_failed, top_share)
