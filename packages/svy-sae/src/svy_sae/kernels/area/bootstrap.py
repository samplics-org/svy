import jax
import jax.numpy as jnp
import numpy as np

from svy_sae.kernels._shapes import bucket, pad
from svy_sae.kernels.area._reporting import (
    AreaOptions,
    benchmark_arrays,
    reported_estimate,
    reported_truth,
)
from svy_sae.kernels.area.fit import (
    _MIN_AREAS,
    _MIN_COVARIATES,
    _fit_fay_herriot_base,
    _ml_loss,
    _reml_loss,
)
from svy_sae.kernels.area.mse import estimate_mse_prasad_rao, estimate_mse_synthetic
from svy_sae.kernels.bootstrap import BootstrapModel, bootstrap_mse


def _simulate(params, key, data, options):
    beta, sigma_u = params
    D, X_out = data["D"], data["X_out"]
    k1, k2, k3 = jax.random.split(key, 3)
    theta = data["X"] @ beta + jax.random.normal(k1, D.shape) * sigma_u
    y = theta + jax.random.normal(k2, D.shape) * jnp.sqrt(D)
    # Out-of-sample areas have a true value but no direct estimate.
    theta_out = X_out @ beta + jax.random.normal(k3, X_out.shape[:1]) * sigma_u
    return reported_truth(jnp.concatenate([theta, theta_out]), data, options), y


def _refit(y, data, options):
    X, D, w, X_out = data["X"], data["D"], data["w"], data["X_out"]
    loss = _reml_loss if options.reml else _ml_loss
    # Start where the point fit starts: below the optimum the surface is too flat for BFGS,
    # which then stops at a small sigma_u hat with a gradient that passes as converged.
    opt = _fit_fay_herriot_base(
        0.0, X, y, D, w, data["cmask"], loss, data["tol"], data["max_iter"]
    )
    beta = opt.params[:-1]
    sigma_u2 = jnp.exp(jnp.clip(opt.params[-1], -10, 10)) ** 2
    gamma = sigma_u2 / (sigma_u2 + D)
    pred = gamma * y + (1.0 - gamma) * (X @ beta)

    s2, s2_out = gamma * D, jnp.full(X_out.shape[0], sigma_u2)
    if options.bt == "crude":
        fit = (sigma_u2, opt.hessian_inv[:-1, :-1], "REML" if options.reml else "ML", w, jnp)
        _, s2 = estimate_mse_prasad_rao(X, y, D, beta, *fit)
        s2_out = estimate_mse_synthetic(X_out, X, D, *fit)
    pred, s2 = jnp.concatenate([pred, X_out @ beta]), jnp.concatenate([s2, s2_out])
    return reported_estimate(pred, s2, y, data, options), opt.success, (beta, jnp.sqrt(sigma_u2))


_MODEL = BootstrapModel(_simulate, _refit, vectorize=True)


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
    double: bool = False,
) -> tuple[np.ndarray, int]:
    """Parametric bootstrap MSE and the number of refits that did not converge.

    The MSE lists sampled areas first, then the rows of `X_out`. With a transformation
    (`kind`) or a `benchmark`, the MSE comes back on the original scale; otherwise on the
    model scale divided by `y_scale`.
    """
    m, p = np.shape(X)
    M = 0 if X_out is None else np.shape(X_out)[0]
    mb, Mb, pb = bucket(m, _MIN_AREAS), bucket(M, _MIN_AREAS), bucket(p, _MIN_COVARIATES)
    X_out = np.zeros((0, p)) if X_out is None else X_out

    # Sampled areas fill rows [0, m) and out-of-sample ones [mb, mb + M).
    def _rows(a):
        a = np.asarray(a)
        return np.concatenate([pad(a[:m], (mb,)), pad(a[m:], (Mb,))])

    bench, direct, arrays = benchmark_arrays(benchmark, mb + Mb, _rows)
    data = dict(
        X=pad(X, (mb, pb)),
        D=pad(D, (mb,), fill=1.0),
        w=pad(np.ones(m), (mb,)),
        cmask=np.arange(pb) < p,
        X_out=pad(X_out, (Mb, pb)),
        rows=_rows(np.ones(m + M)) > 0,
        y_scale=y_scale,
        tol=tol,
        max_iter=max_iter,
        **arrays,
    )
    mse, n_failed, *_ = bootstrap_mse(
        _MODEL,
        (pad(beta_hat, (pb,)), sigma_u),
        data,
        AreaOptions(method == "REML", kind, bt, bench, direct),
        jax.random.split(rng_key, B),
        batch_size=100 if batch_size is None else batch_size,
        progress="FH bootstrap" if progress_bar else None,
        double=double,
    )
    return np.concatenate([mse[:m], mse[mb : mb + M]]), n_failed
