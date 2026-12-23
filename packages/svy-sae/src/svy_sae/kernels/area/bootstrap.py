from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from svy_sae.kernels._progress import progress_iterator
from svy_sae.kernels._shapes import bucket, pad
from svy_sae.kernels.area.fit import (
    _MIN_AREAS,
    _MIN_COVARIATES,
    _fit_fay_herriot_base,
    _ml_loss,
    _reml_loss,
)
from svy_sae.kernels.area.mse import estimate_mse_prasad_rao, estimate_mse_synthetic
from svy_sae.kernels.area.scale import backtransform as _backtransform
from svy_sae.kernels.area.scale import inverse as _inverse
from svy_sae.kernels.area.scale import naive as _naive
from svy_sae.kernels.benchmark import apply_benchmark


@partial(jax.jit, static_argnames=["method", "kind", "bt", "bench", "direct"])
def _run_bootstrap_fh_batch(
    keys: jnp.ndarray,
    valid: jnp.ndarray,
    X: jnp.ndarray,
    D: jnp.ndarray,
    w: jnp.ndarray,
    cmask: jnp.ndarray,
    beta_hat: jnp.ndarray,
    sigma_u: float,
    method: str,
    tol: float,
    max_iter: int,
    X_out: jnp.ndarray,
    w_out: jnp.ndarray,
    y_scale: float,
    kind: str,
    bt: str,
    bench: str,
    group_index: jnp.ndarray,
    weights: jnp.ndarray,
    targets: jnp.ndarray,
    direct: bool,
    direct_weights: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Summed squared errors and the number of non-converged refits of one batch.

    `w`, `w_out` mark real areas, `valid` real replicates. Errors are on the scaled
    model scale when neither transformed nor benchmarked, else the original.
    """
    N = X.shape[0]
    M = X_out.shape[0]
    mu_out = X_out @ beta_hat

    mu_hat = X @ beta_hat
    sqrt_D = jnp.sqrt(D)
    # Start where the point fit starts: below the optimum the surface is too flat for BFGS,
    # which then stops at a small sigma_u hat with a gradient that passes as converged.
    init_log_sigma = 0.0
    loss_fn = _reml_loss if method == "REML" else _ml_loss
    rows = jnp.concatenate([w, w_out]) > 0

    def bootstrap_step(key):
        k1, k2 = jax.random.split(key)
        # Separate stream so a seed reproduces the same in-sample draws with or without OOS areas.
        k3 = jax.random.fold_in(key, 1)

        u_star = jax.random.normal(k1, (N,)) * sigma_u
        e_star = jax.random.normal(k2, (N,)) * sqrt_D
        theta_star = mu_hat + u_star
        y_star = theta_star + e_star

        opt = _fit_fay_herriot_base(init_log_sigma, X, y_star, D, w, cmask, loss_fn, tol, max_iter)

        beta_star = opt.params[:-1]
        log_sigma_u_star = jnp.clip(opt.params[-1], -10, 10)
        sigma_u_star = jnp.exp(log_sigma_u_star)

        var_u_star = sigma_u_star**2
        gamma_star = var_u_star / (var_u_star + D)
        mu_star = X @ beta_star
        pred_star = gamma_star * y_star + (1.0 - gamma_star) * mu_star

        # Out-of-sample areas have a true value but no direct estimate.
        theta_out = mu_out + jax.random.normal(k3, (M,)) * sigma_u
        pred_out = X_out @ beta_star

        if kind == "none" and bench == "none":
            sq = jnp.concatenate([(pred_star - theta_star) ** 2, (pred_out - theta_out) ** 2])
            return jnp.where(rows, sq, 0.0), opt.success

        # Truth and estimate both on the original scale, as the user reads them.
        if kind == "none":
            pred = jnp.concatenate([pred_star, pred_out]) * y_scale
            truth = jnp.concatenate([theta_star, theta_out]) * y_scale
        else:

            def point(m, s2):
                return _backtransform(kind, bt, m * y_scale, s2 * y_scale**2)

            s2, s2_out = gamma_star * D, jnp.full(M, var_u_star)
            if bt == "crude":
                fit = (var_u_star, opt.hessian_inv[:-1, :-1], method, w, jnp)
                _, s2 = estimate_mse_prasad_rao(X, y_star, D, beta_star, *fit)
                s2_out = estimate_mse_synthetic(X_out, X, D, *fit)
            pred = jnp.concatenate([point(pred_star, s2), point(pred_out, s2_out)])
            truth = _inverse(kind, jnp.concatenate([theta_star, theta_out]) * y_scale)
        # Padded rows carry weight 0, but a non-finite value would still poison the group sums.
        pred, truth = jnp.where(rows, pred, 0.0), jnp.where(rows, truth, 0.0)
        if bench != "none":
            # Known totals stay fixed; direct targets are re-estimated from y_star, with
            # `targets` holding T - sum(a y) so that T itself is met when T = sum(a y).
            t = targets
            if direct:
                y_direct = y_star * y_scale if kind == "none" else _naive(kind, y_star * y_scale)
                y_all = jnp.where(rows, jnp.concatenate([y_direct, jnp.zeros(M)]), 0.0)
                t = targets + jax.ops.segment_sum(
                    direct_weights * y_all, group_index, num_segments=targets.shape[0]
                )
            pred = apply_benchmark(pred, group_index, weights, t, bench)
        return jnp.where(rows, (pred - truth) ** 2, 0.0), opt.success

    batch_errors, converged = jax.vmap(bootstrap_step)(keys)

    sum_sq = jnp.sum(jnp.where(valid[:, None], batch_errors, 0.0), axis=0)
    return sum_sq, jnp.sum(valid & ~converged)


def mse_bootstrap_area_fh(
    X: jnp.ndarray,
    D: jnp.ndarray,
    beta_hat: jnp.ndarray,
    sigma_u: float,
    method: str,
    B: int,
    rng_key: jax.random.PRNGKey,
    batch_size: int | None = None,
    progress_bar: bool = True,
    X_out: jnp.ndarray | None = None,
    y_scale: float = 1.0,
    kind: str = "none",
    bt: str = "naive",
    benchmark=None,
    tol: float = 1e-5,
    max_iter: int = 100,
) -> tuple[np.ndarray, int]:
    """Parametric bootstrap MSE and the number of refits that did not converge.

    The MSE lists sampled areas first, then the rows of `X_out`. With a transformation (`kind`) or a `benchmark`, the MSE comes back on the
    original scale; otherwise on the model scale divided by `y_scale`.
    """
    m, p = np.shape(X)
    M = 0 if X_out is None else np.shape(X_out)[0]
    mb, Mb, pb = bucket(m, _MIN_AREAS), bucket(M, _MIN_AREAS), bucket(p, _MIN_COVARIATES)
    X_out = np.zeros((0, p)) if X_out is None else X_out

    # Sampled areas fill rows [0, m) and out-of-sample ones [mb, mb + M).
    def _rows(a, fill=0):
        a = np.asarray(a)
        return np.concatenate([pad(a[:m], (mb,), fill), pad(a[m:], (Mb,), fill)])

    direct = benchmark is not None and benchmark.direct_weights is not None
    direct_weights = np.zeros(mb + Mb)
    if benchmark is None:
        bench = "none"
        group_index, weights, targets = (
            np.zeros(mb + Mb, dtype=int),
            np.zeros(mb + Mb),
            np.zeros(1),
        )
    else:
        bench = benchmark.method
        group_index = _rows(benchmark.group_index)
        weights = _rows(benchmark.weights)
        if direct:
            direct_weights = _rows(benchmark.direct_weights)
        targets = np.asarray(benchmark.targets)
        targets = pad(targets, (bucket(targets.shape[0], 4),), fill=1.0)

    # A fixed batch shape compiles once for any B; replicates past B are masked out,
    # which on area-level data costs less than compiling a smaller last batch.
    if batch_size is None:
        batch_size = 100

    keys = jax.random.split(rng_key, B)

    n_batches = int(np.ceil(B / batch_size))

    pad_len = (batch_size - (B % batch_size)) % batch_size
    if pad_len > 0:
        padding = jnp.zeros((pad_len, 2), dtype=keys.dtype)
        keys = jnp.concatenate([keys, padding], axis=0)
    valid = np.arange(n_batches * batch_size) < B

    arrays = dict(
        X=pad(X, (mb, pb)),
        D=pad(D, (mb,), fill=1.0),
        w=pad(np.ones(m), (mb,)),
        cmask=np.arange(pb) < p,
        beta_hat=pad(beta_hat, (pb,)),
        X_out=pad(X_out, (Mb, pb)),
        w_out=pad(np.ones(M), (Mb,)),
    )

    sum_sq_errors = jnp.zeros(mb + Mb)
    n_failed = 0

    iterator = progress_iterator(
        n_batches=n_batches,
        batch_size=batch_size,
        n_reps=B,
        enabled=progress_bar,
        desc="FH bootstrap",
    )

    for i in iterator:
        batch_idx = i * batch_size
        batch = slice(batch_idx, batch_idx + batch_size)

        batch_sum, batch_failed = _run_bootstrap_fh_batch(
            keys[batch],
            valid[batch],
            sigma_u=sigma_u,
            method=method,
            tol=tol,
            max_iter=max_iter,
            y_scale=y_scale,
            **arrays,
            kind=kind,
            bt=bt,
            bench=bench,
            group_index=group_index,
            weights=weights,
            targets=targets,
            direct=direct,
            direct_weights=direct_weights,
        )

        # Wait for the device so the progress bar tracks real work.
        batch_sum = batch_sum.block_until_ready()

        sum_sq_errors += batch_sum
        n_failed += int(batch_failed)

    mse_boot = np.asarray(sum_sq_errors) / B

    return np.concatenate([mse_boot[:m], mse_boot[mb : mb + M]]), n_failed
