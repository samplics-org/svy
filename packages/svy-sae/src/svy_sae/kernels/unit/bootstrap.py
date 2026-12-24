import logging

from functools import partial
from typing import Callable, Dict, Sequence

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jla
import numpy as np

from svy_sae.kernels._progress import progress_iterator
from svy_sae.kernels.unit.boxcox import inverse_transform
from svy_sae.kernels.unit.ebp import eval_indicators, simulate_ebp_padded
from svy_sae.kernels.unit.pseudo import pseudo_design_stats, pseudo_eblup_from_stats


log = logging.getLogger(__name__)


#: Replicates per vmapped batch: a cap, as larger batches are slower. For the EBP,
#: whose replicates each simulate n_mc populations, the byte budget binds first.
_BOOTSTRAP_BATCH_CAP = 100
_BOOTSTRAP_BYTES_BUDGET = 64 * 1024 * 1024


def _bootstrap_batch_size(n_areas: int, max_n: int, n_reps: int, n_mc: int = 1) -> int:
    """Replicates to hold at once; `n_mc` is the EBP's inner draws per replicate (1 for BHF)."""
    cells = max(n_areas * max_n, 1)
    # EBP's inner simulation already chunks n_mc in float32; cap the per-rep multiplier
    # so large n_mc does not collapse batch_size to 1 on modest censuses.
    per_rep = max(cells * 4 * min(max(n_mc, 1), 8), cells * 8)
    fits = max(1, _BOOTSTRAP_BYTES_BUDGET // per_rep)
    # n_reps can be 0 when the caller wants point estimates without a bootstrap
    # MSE; the batch size still divides into a batch count, so it must not be.
    return max(1, int(min(n_reps, _BOOTSTRAP_BATCH_CAP, fits)))


def precompute_design_stats(X_smp_padded, mask_smp):
    # NumPy, not JAX: run eagerly, each jnp op would compile per sample shape.
    X, mask = np.asarray(X_smp_padded), np.asarray(mask_smp)
    Xt_X = np.einsum("ijk,ijl->kl", X * mask[:, :, None], X)
    sum_X = np.sum(X * mask[:, :, None], axis=1)
    n_i = np.sum(mask, axis=1)
    return Xt_X, sum_X, n_i


def fit_lmm_reml_newton_batched(init_params, Xt_y, Xt_X, sum_X, sum_y, y_sq_sum, n_i, max_iter=8):
    # Padded covariates are all-zero columns: a unit diagonal there keeps the
    # Cholesky defined, their beta 0 and the log-determinant unchanged.
    pad_diag = jnp.diag(jnp.where(jnp.diag(Xt_X) > 0, 0.0, 1.0))

    def gls(theta, Xt_y_i, Xt_X_i, sum_X_i, sum_y_i, n_i_counts):
        sigma_e = jnp.exp(jnp.clip(theta[0], -10, 10))
        sigma_u = jnp.exp(jnp.clip(theta[1], -10, 10))
        var_e, var_u = sigma_e**2, sigma_u**2
        denom = var_e + n_i_counts * var_u
        factor = var_u / (var_e * denom + 1e-10)

        scaled_sum_X = sum_X_i * factor[:, None]
        Xt_Vinv_y = (Xt_y_i / var_e) - (scaled_sum_X.T @ sum_y_i)
        Xt_Vinv_X = (Xt_X_i / var_e) - (scaled_sum_X.T @ sum_X_i) + pad_diag
        return var_e, denom, factor, Xt_Vinv_y, jla.cho_factor(Xt_Vinv_X)

    def single_nll(theta, Xt_y_i, Xt_X_i, sum_X_i, sum_y_i, n_i_counts, y_sq_sum_i):
        var_e, denom, factor, Xt_Vinv_y, L = gls(
            theta, Xt_y_i, Xt_X_i, sum_X_i, sum_y_i, n_i_counts
        )
        valid_mask = n_i_counts > 0
        log_det_V = jnp.sum(
            jnp.where(valid_mask, (n_i_counts - 1.0) * jnp.log(var_e) + jnp.log(denom), 0.0)
        )
        log_det_XtVinvX = 2.0 * jnp.sum(jnp.log(jnp.diag(L[0])))

        # y'Py: without it the criterion ignores y and every replicate gets the same
        # variance components. Same REML criterion as lmm_core_calc in kernels/unit/lmm.py.
        yPy = (y_sq_sum_i / var_e) - jnp.sum(factor * sum_y_i**2)
        rss = yPy - Xt_Vinv_y @ jla.cho_solve(L, Xt_Vinv_y)

        return 0.5 * (log_det_V + log_det_XtVinvX + rss)

    grad_fn = jax.grad(single_nll)
    e0, e1 = jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0])

    def grad_and_hess(theta, Xt_y_i, Xt_X_i, sum_X_i, sum_y_i, n_i_counts, y_sq_sum_i):
        # Single linearized pass gives both g and H without computing grad twice.
        g, jvp_fn = jax.linearize(
            lambda t: grad_fn(t, Xt_y_i, Xt_X_i, sum_X_i, sum_y_i, n_i_counts, y_sq_sum_i),
            theta,
        )
        return g, jnp.stack([jvp_fn(e0), jvp_fn(e1)], axis=0)

    batch_gh = jax.vmap(grad_and_hess, in_axes=(0, 0, None, None, 0, None, 0))

    def step(curr_params, _):
        g, H = batch_gh(curr_params, Xt_y, Xt_X, sum_X, sum_y, n_i, y_sq_sum)
        H_damped = H + 1e-3 * jnp.eye(2)[None, :, :]
        delta = jnp.linalg.solve(H_damped, g[..., None]).squeeze(-1)
        # Damp per replicate: a batch-wide max lets one ill-conditioned replicate
        # stall the rest within the fixed iteration count.
        step_size = jnp.minimum(1.0, 1.0 / (jnp.max(jnp.abs(delta), axis=1, keepdims=True) + 1e-6))
        return curr_params - step_size * delta, None

    final_params, _ = jax.lax.scan(step, init_params, None, length=max_iter)
    sigma_e = jnp.exp(final_params[:, 0])
    sigma_u = jnp.exp(final_params[:, 1])

    def get_beta(*args):
        *_, Xt_Vinv_y, L = gls(*args)
        return jla.cho_solve(L, Xt_Vinv_y)

    final_betas = jax.vmap(get_beta, in_axes=(0, 0, None, None, 0, None))(
        final_params, Xt_y, Xt_X, sum_X, sum_y, n_i
    )
    return final_betas, sigma_e, sigma_u


@partial(jax.jit, static_argnames=("has_intercept", "exact"))
def _run_bootstrap_bhf_batch(
    keys,
    X_smp_padded,
    mask_smp,
    X_pop_means,
    N_i,
    smp_area_idx_in_pop,
    beta_hat,
    sigma_u,
    sigma_e,
    Xt_X_const,
    sum_X_const,
    n_i_const,
    infinite_pop,
    has_intercept=True,
    exact=False,
    w_smp=None,
):
    batch_size = keys.shape[0]
    n_pop_areas = X_pop_means.shape[0]
    n_smp_areas, max_n_smp, _ = X_smp_padded.shape

    # Hoist replicate-invariant design quantities outside vmap.
    pred_smp = jnp.einsum("ijk,k->ij", X_smp_padded, beta_hat)
    fixed_part = jnp.einsum("ij,j->i", X_pop_means, beta_hat)
    n_safe = jnp.maximum(n_i_const, 1.0)
    X_bar_s = sum_X_const / n_safe[:, None]
    n_i_pop_aligned = jnp.zeros(n_pop_areas).at[smp_area_idx_in_pop].set(n_i_const, mode="drop")
    N_minus_n = jnp.maximum(N_i - n_i_pop_aligned, 0.0)
    sigma_rest = sigma_e / jnp.sqrt(jnp.maximum(N_minus_n, 1e-6))
    f_i = n_i_pop_aligned / jnp.maximum(N_i, 1.0)
    X_bar_pop = (
        jnp.zeros_like(X_pop_means).at[smp_area_idx_in_pop].set(X_bar_s, mode="drop")
        if exact
        else None
    )
    p_stats = None if w_smp is None else pseudo_design_stats(X_smp_padded, mask_smp, w_smp)

    def gen_data_bhf(key_tuple):
        k_gen_u, k_gen_e, _ = key_tuple
        u_star = jax.random.normal(k_gen_u, (n_pop_areas,)) * sigma_u
        k_e_smp, k_e_rest = jax.random.split(k_gen_e)
        e_smp = jax.random.normal(k_e_smp, (n_smp_areas, max_n_smp)) * sigma_e

        # Sample areas missing from the census have no effect there, yet the refit needs them.
        u_own = jax.random.normal(jax.random.fold_in(k_gen_u, 1), (n_smp_areas,)) * sigma_u
        u_smp_star = jnp.where(
            smp_area_idx_in_pop < n_pop_areas, u_star[smp_area_idx_in_pop], u_own
        )
        y_smp = pred_smp + u_smp_star[:, None] + e_smp

        e_bar_smp = jnp.sum(e_smp * mask_smp, axis=1) / n_safe
        e_bar_smp_pop = jnp.zeros(n_pop_areas).at[smp_area_idx_in_pop].set(e_bar_smp, mode="drop")

        e_bar_rest = jax.random.normal(k_e_rest, (n_pop_areas,)) * sigma_rest
        e_bar_rest = jnp.where(N_minus_n > 0, e_bar_rest, 0.0)

        finite_mean = fixed_part + u_star + (f_i * e_bar_smp_pop + (1.0 - f_i) * e_bar_rest)
        infinite_mean = fixed_part + u_star

        true_mean = jnp.where(infinite_pop, infinite_mean, finite_mean)

        return true_mean, y_smp

    batch_true_means, batch_y_smp = jax.vmap(gen_data_bhf)(keys)

    n_total = jnp.sum(mask_smp)
    y_sums = jnp.sum(batch_y_smp * mask_smp[None, ...], axis=(1, 2))
    # Centering the outcome is only reversible through an intercept column; a
    # model without one can still be scale-standardized, so only the mean shift
    # is conditional.
    y_means = y_sums / n_total if has_intercept else jnp.zeros(batch_size)
    y_sq_sums = jnp.sum((batch_y_smp**2) * mask_smp[None, ...], axis=(1, 2))
    y_stds = jnp.sqrt(jnp.maximum(y_sq_sums / n_total - y_means**2, 1e-10))
    batch_y_smp_s = (batch_y_smp - y_means[:, None, None]) / (y_stds[:, None, None] + 1e-6)
    batch_y_smp_s = batch_y_smp_s * mask_smp[None, ...]

    # X is the same for every replicate; contract against it directly instead of
    # naming batch_size identical copies of it.
    batch_Xt_y = jnp.einsum("ijk,bij->bk", X_smp_padded, batch_y_smp_s)
    batch_sum_y = jnp.sum(batch_y_smp_s, axis=2)
    # y'y on the standardized scale the fit works in (padding is already zeroed).
    batch_y_sq_s = jnp.sum(batch_y_smp_s**2, axis=(1, 2))

    init_params = jnp.zeros((batch_size, 2)) - 0.5
    beta_boot, sig_e_boot_s, sig_u_boot_s = fit_lmm_reml_newton_batched(
        init_params,
        batch_Xt_y,
        Xt_X_const,
        sum_X_const,
        batch_sum_y,
        batch_y_sq_s,
        n_i_const,
        max_iter=8,
    )

    sig_e_boot = sig_e_boot_s * y_stds
    sig_u_boot = sig_u_boot_s * y_stds
    beta_boot = beta_boot * y_stds[:, None]
    if has_intercept:
        beta_boot = beta_boot.at[:, 0].add(y_means)

    def calc_eblup(i_y_smp, i_beta, i_su, i_se):
        y_bar_s = jnp.sum(i_y_smp * mask_smp, axis=1) / n_safe
        if p_stats is None:
            gamma_i = i_su**2 / (i_su**2 + i_se**2 / n_safe)
            u_hat_s = gamma_i * (y_bar_s - X_bar_s @ i_beta)
        else:
            i_beta, u_hat_s, _ = pseudo_eblup_from_stats(i_y_smp, p_stats, i_se**2, i_su**2)
        u_hat_pop = jnp.zeros(n_pop_areas).at[smp_area_idx_in_pop].set(u_hat_s, mode="drop")
        if not exact:
            return (X_pop_means @ i_beta) + u_hat_pop
        y_bar_pop = jnp.zeros(n_pop_areas).at[smp_area_idx_in_pop].set(y_bar_s, mode="drop")
        return (
            f_i * y_bar_pop
            + (X_pop_means - f_i[:, None] * X_bar_pop) @ i_beta
            + (1.0 - f_i) * u_hat_pop
        )

    batch_eblups = jax.vmap(calc_eblup)(batch_y_smp, beta_boot, sig_u_boot, sig_e_boot)
    return (batch_eblups - batch_true_means) ** 2


@partial(jax.jit, static_argnames=("n_mc", "indicator_fns", "transformation"))
def _run_bootstrap_ebp_batch(
    keys,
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
    z,
    N_i,
    Xt_X_const,
    sum_X_const,
    n_i_const,
    indicator_fns,
    transformation: str = "boxcox",
    pop_buckets=None,
    w_smp=None,
    obs_pop=None,
    obs_buckets=None,
):
    batch_size = keys.shape[0]
    n_pop = N_i.shape[0]
    n_smp, max_n, _ = X_smp_padded.shape
    pred_smp = jnp.einsum("ijk,k->ij", X_smp_padded, beta_hat)
    in_pop = smp_area_idx_in_pop < n_pop

    if pop_buckets is None:
        max_N = X_pop_padded.shape[1]
        pred_pop = jnp.einsum("ijk,k->ij", X_pop_padded, beta_hat)
        bucket_preds = None
    else:
        bucket_preds = tuple(jnp.einsum("ijk,k->ij", b_X, beta_hat) for _, b_X, _ in pop_buckets)

    def gen_sample(key_tuple):
        k_gen_u, k_gen_e, _ = key_tuple
        u_star = jax.random.normal(k_gen_u, (n_pop,)) * sigma_u
        # Per-area error keys: normal(k, (max_n,)) is an exact prefix of normal(k, (b_max,)),
        # so sample errors match the population draws without building an unbucketed tensor.
        e_keys = jax.random.split(k_gen_e, n_pop)
        u_smp = u_star[smp_area_idx_in_pop]
        e_smp = jax.vmap(lambda k: jax.random.normal(k, (max_n,)) * sigma_e)(
            e_keys[smp_area_idx_in_pop]
        )
        u_own = jax.random.normal(jax.random.fold_in(k_gen_u, 1), (n_smp,)) * sigma_u
        e_own = jax.random.normal(jax.random.fold_in(k_gen_e, 2), (n_smp, max_n)) * sigma_e
        u_smp = jnp.where(in_pop, u_smp, u_own)
        e_smp = jnp.where(in_pop[:, None], e_smp, e_own)
        y_smp = pred_smp + u_smp[:, None] + e_smp
        return u_star, e_keys, y_smp

    batch_u_star, batch_e_keys, batch_y_smp = jax.vmap(gen_sample)(keys)

    n_total = jnp.sum(mask_smp)
    y_sums = jnp.sum(batch_y_smp * mask_smp[None, ...], axis=(1, 2))
    y_means = y_sums / n_total
    y_sq_sums = jnp.sum((batch_y_smp**2) * mask_smp[None, ...], axis=(1, 2))
    y_stds = jnp.sqrt(jnp.maximum(y_sq_sums / n_total - y_means**2, 1e-10))
    batch_y_smp_s = (batch_y_smp - y_means[:, None, None]) / (y_stds[:, None, None] + 1e-6)
    batch_y_smp_s = batch_y_smp_s * mask_smp[None, ...]
    # X is the same for every replicate; contract against it directly instead of
    # naming batch_size identical copies of it.
    batch_Xt_y = jnp.einsum("ijk,bij->bk", X_smp_padded, batch_y_smp_s)
    batch_sum_y = jnp.sum(batch_y_smp_s, axis=2)
    # y'y on the standardized scale the fit works in (padding is already zeroed).
    batch_y_sq_s = jnp.sum(batch_y_smp_s**2, axis=(1, 2))

    init_params = jnp.zeros((batch_size, 2)) - 0.5
    beta_boot, sig_e_boot_s, sig_u_boot_s = fit_lmm_reml_newton_batched(
        init_params,
        batch_Xt_y,
        Xt_X_const,
        sum_X_const,
        batch_sum_y,
        batch_y_sq_s,
        n_i_const,
        max_iter=8,
    )
    sig_e_boot = sig_e_boot_s * y_stds
    sig_u_boot = sig_u_boot_s * y_stds
    beta_boot = beta_boot * y_stds[:, None]
    beta_boot = beta_boot.at[:, 0].add(y_means)

    sim_keys = keys[:, 2]
    n_safe = jnp.maximum(n_i_const, 1.0)

    def unweighted(i_y_smp, i_beta, i_su, i_se):
        resid = (i_y_smp - jnp.einsum("ijk,k->ij", X_smp_padded, i_beta)) * mask_smp
        gam = i_su**2 / (i_su**2 + i_se**2 / n_safe)
        return i_beta, gam * (jnp.sum(resid, axis=1) / n_safe), gam

    if w_smp is None:
        beta_pred, u_boot, gam_boot = jax.vmap(unweighted)(
            batch_y_smp, beta_boot, sig_u_boot, sig_e_boot
        )
    else:
        p_stats = pseudo_design_stats(X_smp_padded, mask_smp, w_smp)
        beta_pred, u_boot, gam_boot = jax.vmap(
            lambda y, se2, su2: pseudo_eblup_from_stats(y, p_stats, se2, su2)
        )(batch_y_smp, sig_e_boot**2, sig_u_boot**2)

    def run_sim(i_k, i_u_star, i_e_keys, i_beta, i_su, i_se, u_hat, gam):
        # Padded sample areas index past the population; "drop" discards them.
        u_pop = jnp.zeros(n_pop).at[smp_area_idx_in_pop].set(u_hat, mode="drop")
        g_pop = jnp.zeros(n_pop).at[smp_area_idx_in_pop].set(gam, mode="drop")

        if pop_buckets is None:
            e_pop = jax.vmap(lambda k: jax.random.normal(k, (max_N,)) * sigma_e)(i_e_keys)
            i_y_pop = pred_pop + i_u_star[:, None] + e_pop
            y_true_orig = inverse_transform(i_y_pop, lambda_param, transformation) - shift
            y_true_orig = jnp.where(jnp.isfinite(y_true_orig), y_true_orig, 0.0)
            estimates = simulate_ebp_padded(
                i_k,
                n_mc,
                X_pop_padded,
                mask_pop,
                i_beta,
                u_pop,
                g_pop,
                i_su,
                i_se,
                lambda_param,
                shift,
                z,
                indicator_fns=indicator_fns,
                transformation=transformation,
                y_obs=None if obs_pop is None else y_true_orig,
                obs_mask=obs_pop,
            )
            truths = eval_indicators(y_true_orig, mask_pop, N_i, z, indicator_fns)
        else:
            est_acc = [jnp.zeros(n_pop) for _ in indicator_fns]
            truth_acc = [jnp.zeros(n_pop) for _ in indicator_fns]
            for b_i, ((b_idx, b_X, b_mask), b_pred) in enumerate(zip(pop_buckets, bucket_preds)):
                b_max = b_X.shape[1]
                e_b = jax.vmap(lambda k: jax.random.normal(k, (b_max,)) * sigma_e)(i_e_keys[b_idx])
                y_b = b_pred + i_u_star[b_idx, None] + e_b
                y_true_b = inverse_transform(y_b, lambda_param, transformation) - shift
                y_true_b = jnp.where(jnp.isfinite(y_true_b), y_true_b, 0.0)
                b_obs = None if obs_buckets is None else obs_buckets[b_i]
                b_est = simulate_ebp_padded(
                    i_k,
                    n_mc,
                    b_X,
                    b_mask,
                    i_beta,
                    u_pop[b_idx],
                    g_pop[b_idx],
                    i_su,
                    i_se,
                    lambda_param,
                    shift,
                    z,
                    indicator_fns=indicator_fns,
                    transformation=transformation,
                    area_idx=b_idx,
                    n_areas_total=n_pop,
                    y_obs=None if b_obs is None else y_true_b,
                    obs_mask=b_obs,
                )
                b_truth = eval_indicators(y_true_b, b_mask, N_i[b_idx], z, indicator_fns)
                est_acc = [a.at[b_idx].set(r) for a, r in zip(est_acc, b_est)]
                truth_acc = [a.at[b_idx].set(t) for a, t in zip(truth_acc, b_truth)]
            estimates, truths = tuple(est_acc), tuple(truth_acc)

        return jnp.stack([(e - t) ** 2 for e, t in zip(estimates, truths)])

    return jax.vmap(run_sim)(
        sim_keys, batch_u_star, batch_e_keys, beta_pred, sig_u_boot, sig_e_boot, u_boot, gam_boot
    )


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
) -> jnp.ndarray:
    if batch_size is None:
        batch_size = _bootstrap_batch_size(*mask_smp.shape, n_reps)
    n_pop_areas = X_pop_means.shape[0]

    is_dummy_N = jnp.max(N_i) <= 1.0
    infinite_pop = is_dummy_N

    if infinite_pop:
        log.info("BHF Bootstrap: Using Infinite Population Assumption.")
    else:
        log.info("BHF Bootstrap: Using Finite Population Correction.")

    log.info("Pre-computing constant design statistics (BHF)...")
    Xt_X_const, sum_X_const, n_i_const = precompute_design_stats(X_smp_padded, mask_smp)

    keys = jax.random.split(rng_key, n_reps * 3).reshape(n_reps, 3, 2)
    n_batches = int(np.ceil(n_reps / batch_size))
    pad_len = (batch_size - (n_reps % batch_size)) % batch_size
    if pad_len > 0:
        keys = jnp.concatenate([keys, jnp.zeros((pad_len, 3, 2), dtype=keys.dtype)])

    sum_sq_errors = jnp.zeros(n_pop_areas)

    iterator = progress_iterator(
        n_batches=n_batches,
        batch_size=batch_size,
        n_reps=n_reps,
        enabled=progress_bar,
        desc="BHF bootstrap",
    )

    for i in iterator:
        batch_idx = i * batch_size
        batch_keys = keys[batch_idx : batch_idx + batch_size]

        batch_res = _run_bootstrap_bhf_batch(
            batch_keys,
            X_smp_padded,
            mask_smp,
            X_pop_means,
            N_i,
            smp_area_idx_in_pop,
            beta_hat,
            sigma_u,
            sigma_e,
            Xt_X_const,
            sum_X_const,
            n_i_const,
            infinite_pop=infinite_pop,
            has_intercept=has_intercept,
            exact=exact,
            w_smp=w_smp,
        )
        if progress_bar:
            batch_res = batch_res.block_until_ready()

        if i == n_batches - 1 and pad_len > 0:
            valid_count = batch_size - pad_len
            mask_vec = jnp.arange(batch_size) < valid_count
            mask_b = mask_vec[:, None].astype(jnp.float32)
            batch_res = batch_res * mask_b

        sum_sq_errors += jnp.sum(batch_res, axis=0)

    return sum_sq_errors / n_reps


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
    z,
    indicators: Sequence[tuple[str, Callable]],  # (name, function), resolved by the caller
    batch_size=None,
    progress_bar=True,
    transformation: str = "boxcox",
    pop_buckets=None,
    w_smp=None,  # survey weights in the sample layout: the pseudo-EB bootstrap
    obs_pop=None,  # 1 on sampled units, which lead each area: the EB
    N_i=None,
    obs_buckets=None,
) -> Dict[str, jnp.ndarray]:
    if N_i is None:
        N_i = jnp.sum(mask_pop, axis=1)
    if batch_size is None:
        if pop_buckets is not None:
            total_cells = sum(int(b_mask.size) for _, _, b_mask in pop_buckets)
            batch_size = _bootstrap_batch_size(1, total_cells, n_reps, n_mc)
        else:
            batch_size = _bootstrap_batch_size(*mask_pop.shape, n_reps, n_mc)

    resolved_names = [name for name, _ in indicators]
    resolved_fns = [fn for _, fn in indicators]

    if not resolved_fns:
        return {}
    indicator_fns_tuple = tuple(resolved_fns)

    log.info("Pre-computing constant design statistics (EBP)...")
    Xt_X_const, sum_X_const, n_i_const = precompute_design_stats(X_smp_padded, mask_smp)

    keys = jax.random.split(rng_key, n_reps * 3).reshape(n_reps, 3, 2)
    n_batches = int(np.ceil(n_reps / batch_size))
    pad_len = (batch_size - (n_reps % batch_size)) % batch_size
    if pad_len > 0:
        keys = jnp.concatenate([keys, jnp.zeros((pad_len, 3, 2), dtype=keys.dtype)])

    n_pop_areas = int(N_i.shape[0])
    n_inds = len(resolved_fns)
    sum_sq_errors = jnp.zeros((n_inds, n_pop_areas))

    iterator = progress_iterator(
        n_batches=n_batches,
        batch_size=batch_size,
        n_reps=n_reps,
        enabled=progress_bar,
        desc="EBP bootstrap",
    )

    for i in iterator:
        batch_idx = i * batch_size
        batch_keys = keys[batch_idx : batch_idx + batch_size]
        batch_res = _run_bootstrap_ebp_batch(
            batch_keys,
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
            z,
            N_i,
            Xt_X_const,
            sum_X_const,
            n_i_const,
            indicator_fns=indicator_fns_tuple,
            transformation=transformation,
            pop_buckets=pop_buckets,
            w_smp=w_smp,
            obs_pop=obs_pop,
            obs_buckets=obs_buckets,
        )
        if progress_bar:
            batch_res = batch_res.block_until_ready()

        if i == n_batches - 1 and pad_len > 0:
            valid_count = batch_size - pad_len
            mask_vec = jnp.arange(batch_size) < valid_count
            # batch_res is (batch, n_inds, n_pop); the mask broadcasts over the
            # trailing two axes exactly as written — any extra indexing here
            # promotes the product to rank 4 and corrupts the accumulator.
            mask_b = mask_vec[:, None, None].astype(jnp.float32)
            batch_res = batch_res * mask_b

        sum_sq_errors += jnp.sum(batch_res, axis=0)

    mse_matrix = sum_sq_errors / n_reps
    final_mse = {}
    for i, name in enumerate(resolved_names):
        final_mse[name] = mse_matrix[i]

    return final_mse
