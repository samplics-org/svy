import logging

from typing import Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jla
import numpy as np

from svy_sae.kernels.bootstrap import BootstrapModel, bootstrap_mse, dominant_share
from svy_sae.kernels.unit.boxcox import inverse_transform
from svy_sae.kernels.unit.ebp import (
    _SIM_BYTES_BUDGET,
    _mc_batch_size,
    eval_indicators,
    simulate_ebp_padded,
)
from svy_sae.kernels.unit.pseudo import pseudo_design_stats, pseudo_eblup_from_stats


log = logging.getLogger(__name__)


#: Replicates per vmapped batch: a cap, as larger batches are slower.
_BOOTSTRAP_BATCH_CAP = 100
_BOOTSTRAP_BYTES_BUDGET = 64 * 1024 * 1024


#: Bytes of draws per EBP replicate, as replicates share `_SIM_BYTES_BUDGET`. Not divided by
#: the CPUs, so that results do not depend on the machine.
_EBP_REPLICATE_BYTES = _SIM_BYTES_BUDGET // 8


def _bootstrap_batch_size(n_areas: int, max_n: int, n_reps: int) -> int:
    """Replicates of the EBLUP to hold at once."""
    fits = max(1, _BOOTSTRAP_BYTES_BUDGET // max(n_areas * max_n * 8, 1))
    # n_reps can be 0 when the caller wants point estimates without a bootstrap
    # MSE; the batch size still divides into a batch count, so it must not be.
    return max(1, int(min(n_reps, _BOOTSTRAP_BATCH_CAP, fits)))


def _ebp_threads(bucket_shapes, n_mc: int) -> int:
    """Replicates of the EBP whose simulated populations fit in the budget together."""
    draws = max(
        4 * m * N * _mc_batch_size(m, N, n_mc, _EBP_REPLICATE_BYTES) for m, N in bucket_shapes
    )
    census = sum(8 * m * N for m, N in bucket_shapes)  # the truth, in float64
    return max(1, _SIM_BYTES_BUDGET // max(draws, census))


def precompute_design_stats(X_smp_padded, mask_smp):
    # NumPy, not JAX: run eagerly, each jnp op would compile per sample shape.
    X, mask = np.asarray(X_smp_padded), np.asarray(mask_smp)
    Xt_X = np.einsum("ijk,ijl->kl", X * mask[:, :, None], X)
    sum_X = np.sum(X * mask[:, :, None], axis=1)
    n_i = np.sum(mask, axis=1)
    return Xt_X, sum_X, n_i


def _gls(theta, Xt_y, Xt_X, sum_X, sum_y, n_i):
    sigma_e = jnp.exp(jnp.clip(theta[0], -10, 10))
    sigma_u = jnp.exp(jnp.clip(theta[1], -10, 10))
    var_e, var_u = sigma_e**2, sigma_u**2
    denom = var_e + n_i * var_u
    factor = var_u / (var_e * denom)

    # Padded covariates are all-zero columns: a unit diagonal there keeps the
    # Cholesky defined, their beta 0 and the log-determinant unchanged.
    pad_diag = jnp.diag(jnp.where(jnp.diag(Xt_X) > 0, 0.0, 1.0))
    scaled_sum_X = sum_X * factor[:, None]
    Xt_Vinv_y = (Xt_y / var_e) - (scaled_sum_X.T @ sum_y)
    Xt_Vinv_X = (Xt_X / var_e) - (scaled_sum_X.T @ sum_X) + pad_diag
    return var_e, denom, factor, Xt_Vinv_y, jla.cho_factor(Xt_Vinv_X)


def _nll(theta, Xt_y, Xt_X, sum_X, sum_y, y_sq_sum, n_i, method="REML"):
    var_e, denom, factor, Xt_Vinv_y, L = _gls(theta, Xt_y, Xt_X, sum_X, sum_y, n_i)
    log_dets = jnp.sum(jnp.where(n_i > 0, (n_i - 1.0) * jnp.log(var_e) + jnp.log(denom), 0.0))
    if method == "REML":
        log_dets = log_dets + 2.0 * jnp.sum(jnp.log(jnp.diag(L[0])))

    # y'Py: without it the criterion ignores y and every replicate gets the same
    # variance components. Same criterion as lmm_core_calc in kernels/unit/lmm.py.
    yPy = (y_sq_sum / var_e) - jnp.sum(factor * sum_y**2)
    rss = yPy - Xt_Vinv_y @ jla.cho_solve(L, Xt_Vinv_y)
    return 0.5 * (log_dets + rss)


def _fit_lmm_newton(init_params, Xt_y, Xt_X, sum_X, sum_y, y_sq_sum, n_i, method, max_iter=8):
    """beta, sigma_e and sigma_u after `max_iter` damped Newton steps on (log sigma_e, log sigma_u)."""
    stats = (Xt_y, Xt_X, sum_X, sum_y, y_sq_sum, n_i, method)

    def step(theta, _):
        # Single linearized pass gives both g and H without computing grad twice.
        g, jvp_fn = jax.linearize(lambda t: jax.grad(_nll)(t, *stats), theta)
        H = jax.vmap(jvp_fn)(jnp.eye(2))
        delta = jnp.linalg.solve(H + 1e-3 * jnp.eye(2), g)
        return theta - jnp.minimum(1.0, 1.0 / (jnp.max(jnp.abs(delta)) + 1e-6)) * delta, None

    theta, _ = jax.lax.scan(step, init_params, None, length=max_iter)
    *_, Xt_Vinv_y, L = _gls(theta, Xt_y, Xt_X, sum_X, sum_y, n_i)
    return jla.cho_solve(L, Xt_Vinv_y), jnp.exp(theta[0]), jnp.exp(theta[1])


def fit_lmm_reml_newton(init_params, *stats):
    return _fit_lmm_newton(init_params, *stats, method="REML")


def fit_lmm_ml_newton(init_params, *stats):
    return _fit_lmm_newton(init_params, *stats, method="ML")


#: Log-likelihood a refit may lose to the generating values: stopping early near sigma_u = 0 costs less.
_LOGLIK_SLACK = 0.1


def _standardize(y, data, has_intercept=True):
    """Mean and standard deviation of y, and the sufficient statistics of its standardized values."""
    X, mask = data["X_smp"], data["mask_smp"]
    n_total = jnp.sum(mask)
    # Centering the outcome is only reversible through an intercept column; a
    # model without one can still be scale-standardized, so only the mean shift
    # is conditional.
    y_mean = jnp.sum(y * mask) / n_total if has_intercept else 0.0
    y_sd = jnp.sqrt(jnp.maximum(jnp.sum(y**2 * mask) / n_total - y_mean**2, 1e-10))
    y_s = (y - y_mean) / (y_sd + 1e-6) * mask
    stats = (
        jnp.einsum("ijk,ij->k", X, y_s),
        data["Xt_X"],
        data["sum_X"],
        jnp.sum(y_s, axis=1),
        jnp.sum(y_s**2),
        data["n_i"],
    )
    return y_mean, y_sd, stats


def _fit_standardized(generating, stats, method):
    # A fixed start sends Newton astray when either variance is a small share of y's. Not
    # sigma_u below sigma_e, though: the surface flattens towards 0 and Newton stalls there.
    sigma_e, sigma_u = generating
    start = jnp.log(jnp.array([sigma_e, jnp.maximum(sigma_u, sigma_e)]))
    fit = fit_lmm_reml_newton if method == "REML" else fit_lmm_ml_newton
    return fit(start, *stats)


def _refit_lmm(y, generating, data, has_intercept=True, method="REML"):
    """Refit of one replicate: beta, sigma_u, sigma_e, and whether it converged."""
    y_mean, y_sd, stats = _standardize(y, data, has_intercept)
    beta, sigma_e, sigma_u = _fit_standardized(jnp.array(generating) / y_sd, stats, method)

    # The gradient does not tell a failed refit from a sound one: it is flat where sigma_u
    # is wrongly near 0. A maximum, though, cannot be less likely than what generated the data.
    fitted = _nll(jnp.log(jnp.array([sigma_e, sigma_u])), *stats, method=method)
    reference = _nll(jnp.log(jnp.array(generating) / y_sd), *stats, method=method)
    converged = fitted <= reference + _LOGLIK_SLACK

    beta = beta * y_sd
    if has_intercept:
        beta = beta.at[0].add(y_mean)
    return beta, sigma_u * y_sd, sigma_e * y_sd, converged


#: Golden-section steps for lambda: 25 shrink the default bounds to 2e-5, far below its sampling error.
_LAMBDA_STEPS = 25


def _boxcox_of_log(log_y, lmbda):
    is_zero = jnp.abs(lmbda) < 1e-6
    safe = jnp.where(is_zero, 1.0, lmbda)
    return jnp.where(is_zero, log_y, jnp.expm1(safe * log_y) / safe)


def _golden_section(fn, lower, upper, n_steps):
    """Minimizer of `fn` on an interval, and its value."""
    ratio = (5**0.5 - 1) / 2

    def value(x):
        f = fn(x)
        return jnp.where(jnp.isfinite(f), f, jnp.inf)

    def step(state, _):
        lower, upper, x1, x2, f1, f2 = state
        left = f1 < f2
        lower, upper = jnp.where(left, lower, x1), jnp.where(left, x2, upper)
        kept, f_kept = jnp.where(left, x1, x2), jnp.where(left, f1, f2)
        width = ratio * (upper - lower)
        new = jnp.where(left, upper - width, lower + width)
        f_new = value(new)
        x1, x2 = jnp.where(left, new, kept), jnp.where(left, kept, new)
        f1, f2 = jnp.where(left, f_new, f_kept), jnp.where(left, f_kept, f_new)
        return (lower, upper, x1, x2, f1, f2), None

    x1, x2 = upper - ratio * (upper - lower), lower + ratio * (upper - lower)
    state = (lower, upper, x1, x2, value(x1), value(x2))
    (_, _, x1, x2, f1, f2), _ = jax.lax.scan(step, state, None, length=n_steps)
    return jnp.where(f1 < f2, x1, x2), jnp.minimum(f1, f2)


def _refit_lambda(y, generating, data, method="REML"):
    """Re-estimate lambda: y on its scale, starting values there, lambda, and whether it converged."""
    mask, lmbda = data["mask_smp"], data["lmbda"]
    is_zero = jnp.abs(lmbda) < 1e-4
    safe = jnp.where(is_zero, 1.0, lmbda)
    # A draw past the pole has no outcome; its mirror image does.
    log_y = jnp.where(is_zero, y, jnp.log(jnp.abs(safe * y + 1.0)) / safe) * mask
    # Dividing y by its geometric mean makes the Jacobian 1, so likelihoods compare across lambda.
    centered = (log_y - jnp.sum(log_y) / jnp.sum(mask)) * mask
    df = jnp.sum(mask)
    if method == "REML":
        df = df - jnp.sum(jnp.diag(data["Xt_X"]) > 0)
    shares = jnp.array(generating) / _standardize(y, data)[1]

    def nll(value, refit=True):
        _, sd, stats = _standardize(_boxcox_of_log(centered, value), data)
        sigmas = jnp.array(_fit_standardized(shares, stats, method)[1:]) if refit else shares
        return _nll(jnp.log(sigmas), *stats, method=method) + df * jnp.log(sd)

    estimate, fitted = _golden_section(nll, *data["lmbda_bounds"], _LAMBDA_STEPS)
    converged = fitted <= nll(lmbda, refit=False) + _LOGLIK_SLACK
    y = _boxcox_of_log(log_y, estimate)
    return y, shares * _standardize(y, data)[1], estimate, converged


def _predict_effects(y, beta, sigma_u, sigma_e, data):
    """beta to predict with, sampled areas' effects and gamma; the pseudo-EBLUP's under weights."""
    if data["w_smp"] is not None:
        p_stats = pseudo_design_stats(data["X_smp"], data["mask_smp"], data["w_smp"])
        return pseudo_eblup_from_stats(y, p_stats, sigma_e**2, sigma_u**2)
    n_safe = jnp.maximum(data["n_i"], 1.0)
    resid = (y - jnp.einsum("ijk,k->ij", data["X_smp"], beta)) * data["mask_smp"]
    gamma = sigma_u**2 / (sigma_u**2 + sigma_e**2 / n_safe)
    return beta, gamma * (jnp.sum(resid, axis=1) / n_safe), gamma


def _to_population(values, data, n_pop):
    # Sample areas missing from the census, and padded ones, index past it: "drop" discards them.
    shape = (n_pop, *values.shape[1:])
    return jnp.zeros(shape).at[data["smp_area_idx"]].set(values, mode="drop")


class _BhfOptions(NamedTuple):
    has_intercept: bool
    exact: bool
    method: str


def _simulate_bhf(params, keys, data, options):
    beta, sigma_u, sigma_e = params
    k_gen_u, k_gen_e, _ = keys
    N_i, n_i, mask, idx = data["N_i"], data["n_i"], data["mask_smp"], data["smp_area_idx"]
    n_pop = N_i.shape[0]
    u = jax.random.normal(k_gen_u, (n_pop,)) * sigma_u
    k_e_smp, k_e_rest = jax.random.split(k_gen_e)
    e_smp = jax.random.normal(k_e_smp, mask.shape) * sigma_e

    # Sample areas missing from the census have no effect there, yet the refit needs them.
    u_own = jax.random.normal(jax.random.fold_in(k_gen_u, 1), idx.shape) * sigma_u
    u_smp = jnp.where(idx < n_pop, u[idx], u_own)
    y = jnp.einsum("ijk,k->ij", data["X_smp"], beta) + u_smp[:, None] + e_smp

    n_pop_smp = _to_population(n_i, data, n_pop)
    N_minus_n = jnp.maximum(N_i - n_pop_smp, 0.0)
    sigma_rest = sigma_e / jnp.sqrt(jnp.maximum(N_minus_n, 1e-6))
    f_i = n_pop_smp / jnp.maximum(N_i, 1.0)
    e_bar_smp = _to_population(jnp.sum(e_smp * mask, axis=1) / jnp.maximum(n_i, 1.0), data, n_pop)
    e_bar_rest = jax.random.normal(k_e_rest, (n_pop,)) * sigma_rest
    e_bar_rest = jnp.where(N_minus_n > 0, e_bar_rest, 0.0)

    infinite_mean = data["X_pop_means"] @ beta + u
    finite_mean = infinite_mean + (f_i * e_bar_smp + (1.0 - f_i) * e_bar_rest)
    truth = jnp.where(data["infinite_pop"], infinite_mean, finite_mean)
    return truth, (y, (sigma_e, sigma_u))


def _refit_bhf(sample, data, options):
    y, generating = sample
    beta, sigma_u, sigma_e, converged = _refit_lmm(
        y, generating, data, options.has_intercept, options.method
    )
    beta, u_hat, _ = _predict_effects(y, beta, sigma_u, sigma_e, data)
    refitted = beta, sigma_u, sigma_e

    X_pop_means, N_i, n_i = data["X_pop_means"], data["N_i"], data["n_i"]
    n_pop = N_i.shape[0]
    u_hat = _to_population(u_hat, data, n_pop)
    if not options.exact:
        return X_pop_means @ beta + u_hat, converged, refitted
    n_safe = jnp.maximum(n_i, 1.0)
    f_i = _to_population(n_i, data, n_pop) / jnp.maximum(N_i, 1.0)
    y_bar = _to_population(jnp.sum(y * data["mask_smp"], axis=1) / n_safe, data, n_pop)
    X_bar = _to_population(data["sum_X"] / n_safe[:, None], data, n_pop)
    estimate = f_i * y_bar + (X_pop_means - f_i[:, None] * X_bar) @ beta + (1.0 - f_i) * u_hat
    return estimate, converged, refitted


_BHF = BootstrapModel(_simulate_bhf, _refit_bhf, vectorize=True)


class _EbpOptions(NamedTuple):
    n_mc: int
    indicator_fns: tuple[Callable, ...]
    transformation: str
    method: str


def _simulate_ebp(params, keys, data, options):
    beta, sigma_u, sigma_e, lmbda = params
    k_gen_u, k_gen_e, k_sim = keys
    N_i, idx = data["N_i"], data["smp_area_idx"]
    n_pop, (n_smp, width) = N_i.shape[0], data["mask_smp"].shape

    u = jax.random.normal(k_gen_u, (n_pop,)) * sigma_u
    # Per-area error keys: normal(k, (width,)) is an exact prefix of normal(k, (b_max,)),
    # so sample errors match the population draws without building an unbucketed tensor.
    e_keys = jax.random.split(k_gen_e, n_pop)

    def errors(area_keys, size):
        return jax.vmap(lambda k: jax.random.normal(k, (size,)) * sigma_e)(area_keys)

    # Sample areas missing from the census have no draws there, yet the refit needs them.
    in_pop = idx < n_pop
    u_own = jax.random.normal(jax.random.fold_in(k_gen_u, 1), (n_smp,)) * sigma_u
    e_own = jax.random.normal(jax.random.fold_in(k_gen_e, 2), (n_smp, width)) * sigma_e
    u_smp = jnp.where(in_pop, u[idx], u_own)
    e_smp = jnp.where(in_pop[:, None], errors(e_keys[idx], width), e_own)
    y = jnp.einsum("ijk,k->ij", data["X_smp"], beta) + u_smp[:, None] + e_smp

    truth = jnp.zeros((len(options.indicator_fns), n_pop))
    observed = []
    for (b_idx, b_X, b_mask), b_obs in zip(data["pop_buckets"], data["obs_buckets"]):
        y_pop = jnp.einsum("ijk,k->ij", b_X, beta) + u[b_idx, None]
        y_pop = y_pop + errors(e_keys[b_idx], b_X.shape[1])
        y_pop = inverse_transform(y_pop, lmbda, options.transformation) - data["shift"]
        y_pop = jnp.where(jnp.isfinite(y_pop), y_pop, 0.0)
        values = eval_indicators(y_pop, b_mask, N_i[b_idx], data["lines"], options.indicator_fns)
        truth = truth.at[:, b_idx].set(jnp.stack(values))
        observed.append(None if b_obs is None else y_pop)
    return truth, (y, (sigma_e, sigma_u), lmbda, k_sim, observed)


def _refit_ebp(sample, data, options):
    y, generating, lmbda, k_sim, observed = sample
    lambda_converged = True
    if data["lmbda_bounds"] is not None:
        y, generating, lmbda, lambda_converged = _refit_lambda(
            y, generating, data | {"lmbda": lmbda}, options.method
        )
    beta, sigma_u, sigma_e, converged = _refit_lmm(y, generating, data, method=options.method)
    beta, u_hat, gamma = _predict_effects(y, beta, sigma_u, sigma_e, data)

    n_pop = data["N_i"].shape[0]
    u_pop, g_pop = _to_population(u_hat, data, n_pop), _to_population(gamma, data, n_pop)
    estimate = jnp.zeros((len(options.indicator_fns), n_pop))
    for (b_idx, _, b_mask), b_X, b_obs, y_obs in zip(
        data["pop_buckets"], data["X_sim"], data["obs_buckets"], observed
    ):
        values = simulate_ebp_padded(
            k_sim,
            options.n_mc,
            b_X,
            b_mask,
            beta,
            u_pop[b_idx],
            g_pop[b_idx],
            sigma_u,
            sigma_e,
            lmbda,
            data["shift"],
            data["lines"],
            indicator_fns=options.indicator_fns,
            transformation=options.transformation,
            area_idx=b_idx,
            n_areas_total=n_pop,
            y_obs=y_obs,
            obs_mask=b_obs,
            bytes_budget=_EBP_REPLICATE_BYTES,
        )
        estimate = estimate.at[:, b_idx].set(jnp.stack(values))
    return estimate, converged & lambda_converged, (beta, sigma_u, sigma_e, lmbda)


_EBP = BootstrapModel(_simulate_ebp, _refit_ebp, vectorize=False)


def _sample_arrays(X_smp_padded, mask_smp, smp_area_idx_in_pop, w_smp):
    Xt_X, sum_X, n_i = precompute_design_stats(X_smp_padded, mask_smp)
    return dict(
        X_smp=X_smp_padded,
        mask_smp=mask_smp,
        smp_area_idx=smp_area_idx_in_pop,
        w_smp=w_smp,
        Xt_X=Xt_X,
        sum_X=sum_X,
        n_i=n_i,
    )


def _replicate_keys(rng_key, n_reps):
    return jax.random.split(rng_key, n_reps * 3).reshape(n_reps, 3, 2)


def mse_bootstrap_bhf(
    rng_key,
    n_reps,
    X_smp_padded,
    mask_smp,
    X_pop_means,
    N_i,
    smp_area_idx_in_pop,
    beta_hat,
    sigma_u,
    sigma_e,
    batch_size=None,
    progress_bar=True,
    has_intercept=True,
    exact=False,
    w_smp=None,  # survey weights in the sample layout: the pseudo-EBLUP
    double=False,
    method="REML",  # of the refits
) -> tuple[np.ndarray, int]:
    """Parametric bootstrap MSE of the EBLUP, and the number of refits that did not converge."""
    if batch_size is None:
        batch_size = _bootstrap_batch_size(*mask_smp.shape, n_reps)

    infinite_pop = jnp.max(N_i) <= 1.0
    if infinite_pop:
        log.info("BHF Bootstrap: Using Infinite Population Assumption.")
    else:
        log.info("BHF Bootstrap: Using Finite Population Correction.")

    data = dict(
        X_pop_means=X_pop_means,
        N_i=N_i,
        infinite_pop=infinite_pop,
        **_sample_arrays(X_smp_padded, mask_smp, smp_area_idx_in_pop, w_smp),
    )
    mse, n_failed, *_ = bootstrap_mse(
        _BHF,
        (beta_hat, sigma_u, sigma_e),
        data,
        _BhfOptions(has_intercept, exact, method),
        _replicate_keys(rng_key, n_reps),
        batch_size=batch_size,
        progress="BHF bootstrap" if progress_bar else None,
        double=double,
    )
    return mse, n_failed


def mse_bootstrap_ebp(
    rng_key,
    n_reps,
    n_mc,
    X_smp_padded,
    mask_smp,
    X_pop_padded,
    mask_pop,
    smp_area_idx_in_pop,
    beta_hat,
    sigma_u,
    sigma_e,
    lambda_param,
    shift,
    indicators: Sequence[tuple[str, Callable, float | None]],  # name, function and poverty line
    batch_size=1,
    progress_bar=True,
    transformation: str = "boxcox",
    pop_buckets=None,
    w_smp=None,  # survey weights in the sample layout: the pseudo-EB bootstrap
    obs_pop=None,  # 1 on sampled units, which lead each area: the EB
    N_i=None,
    obs_buckets=None,
    lambda_bounds=None,  # where each replicate re-estimates lambda; None takes it as known
    double=False,
    method="REML",  # of the refits
) -> tuple[dict[str, np.ndarray], int, dict[str, float], list[str]]:
    """Parametric bootstrap MSE of each indicator, how many refits failed, and each top share.

    Last come the indicators that `double` leaves uncorrected.
    """
    if N_i is None:
        N_i = jnp.sum(mask_pop, axis=1)
    if pop_buckets is None:
        pop_buckets = ((jnp.arange(mask_pop.shape[0]), X_pop_padded, mask_pop),)
        obs_buckets = None if obs_pop is None else (obs_pop,)
    if not indicators:
        return {}, 0, {}, []

    names, fns, lines = zip(*indicators)
    data = dict(
        N_i=N_i,
        lmbda_bounds=lambda_bounds,
        shift=shift,
        lines=lines,
        pop_buckets=pop_buckets,
        # The simulation's float32 design, cast once: each replicate would hold its own copy.
        X_sim=tuple(jnp.asarray(np.asarray(b_X, np.float32)) for _, b_X, _ in pop_buckets),
        obs_buckets=(None,) * len(pop_buckets) if obs_buckets is None else obs_buckets,
        **_sample_arrays(X_smp_padded, mask_smp, smp_area_idx_in_pop, w_smp),
    )
    result = bootstrap_mse(
        _EBP,
        (beta_hat, sigma_u, sigma_e, lambda_param),
        data,
        _EbpOptions(n_mc, fns, transformation, method),
        _replicate_keys(rng_key, n_reps),
        batch_size=batch_size,
        max_threads=_ebp_threads([b_mask.shape for _, _, b_mask in pop_buckets], n_mc),
        progress="EBP bootstrap" if progress_bar else None,
        double=double,
    )
    mse, skipped = result.mse, np.zeros(len(names), bool)
    if double:
        # One huge replicate at the first level would inflate the ratio, at the second shrink it.
        top = np.maximum(result.top_share, result.inner_top_share)
        skipped = top > dominant_share(n_reps)
        mse = np.where(skipped[:, None], result.uncorrected, mse)
    top_share = dict(zip(names, result.top_share.tolist()))
    uncorrected = [name for name, skip in zip(names, skipped) if skip]
    return dict(zip(names, mse)), result.n_failed, top_share, uncorrected
