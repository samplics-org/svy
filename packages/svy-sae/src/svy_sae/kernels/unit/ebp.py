"""Monte Carlo simulation and area indicators for the EBP."""

from functools import lru_cache, partial
from typing import Callable, Sequence

import jax
import jax.numpy as jnp

from svy_sae.kernels.unit.boxcox import inverse_transform


def calc_mean(y, mask, N_i):
    """Mean over each area's units."""
    return jnp.sum(y * mask, axis=1) / jnp.maximum(N_i, 1.0)


def _median_sorted(y_sorted, N_i):
    n = jnp.maximum(N_i, 1.0).astype(jnp.int32)
    lo = jnp.take_along_axis(y_sorted, ((n - 1) // 2)[:, None], axis=1)[:, 0]
    hi = jnp.take_along_axis(y_sorted, (n // 2)[:, None], axis=1)[:, 0]
    return jnp.where(N_i > 0, 0.5 * (lo + hi), 0.0)


def calc_median(y, mask, N_i):
    """Median of the valid units; even counts average the two middle values."""
    y_safe = jnp.where(mask > 0, y, jnp.inf)
    return _median_sorted(jnp.sort(y_safe, axis=1), N_i)


def calc_headcount(y, mask, N_i, line):
    """Poverty Headcount (FGT0)."""
    is_poor = (y < line) * mask
    return jnp.sum(is_poor, axis=1) / jnp.maximum(N_i, 1.0)


def calc_poverty_gap(y, mask, N_i, line):
    """Poverty Gap (FGT1)."""
    gap = jnp.clip(1.0 - y / line, 0.0, None) * mask
    return jnp.sum(gap, axis=1) / jnp.maximum(N_i, 1.0)


def calc_poverty_severity(y, mask, N_i, line):
    """Poverty Severity (FGT2)."""
    gap = jnp.clip(1.0 - y / line, 0.0, None)
    gap_sq = gap * gap * mask
    return jnp.sum(gap_sq, axis=1) / jnp.maximum(N_i, 1.0)


@lru_cache  # the compiled simulation is reused only for the same function object
def fgt_measure(alpha: float) -> Callable:
    """The Foster-Greer-Thorbecke measure with this alpha."""
    named = {0.0: calc_headcount, 1.0: calc_poverty_gap, 2.0: calc_poverty_severity}
    if alpha in named:
        return named[alpha]

    def calc_fgt(y, mask, N_i, line):
        gap = jnp.clip(1.0 - y / line, 0.0, None)
        return jnp.sum((y < line) * gap**alpha * mask, axis=1) / jnp.maximum(N_i, 1.0)

    return calc_fgt


@lru_cache  # as for fgt_measure
def select_value(fn: Callable, i: int) -> Callable:
    """The i-th array of a function that returns a tuple; XLA computes their shared part once."""

    def selected(y, mask, N_i):
        out = fn(y, mask, N_i)
        return out[i] if isinstance(out, tuple) else out

    return selected


def _gini_sorted(y_sorted, N_i):
    max_N = y_sorted.shape[1]
    ranks = jnp.arange(1, max_N + 1, dtype=jnp.float32)
    valid_rank_mask = ranks[None, :] <= N_i[:, None]
    y_s = jnp.where(valid_rank_mask, y_sorted, 0.0)

    weighted_sum = jnp.sum(ranks[None, :] * y_s, axis=1)
    total_sum = jnp.sum(y_s, axis=1)
    denominator = N_i * total_sum
    return jnp.where(denominator > 1e-10, 2.0 * weighted_sum / denominator - (N_i + 1.0) / N_i, 0.0)


def calc_gini(y, mask, N_i):
    """Gini coefficient of each area's units."""
    y_safe = jnp.where(mask > 0, y, jnp.inf)
    return _gini_sorted(jnp.sort(y_safe, axis=1), N_i)


def _qsr_sorted(y_sorted, N_i):
    max_N = y_sorted.shape[1]
    ranks = jnp.arange(1, max_N + 1, dtype=y_sorted.dtype)[None, :]
    valid = ranks <= N_i[:, None]
    y_s = jnp.where(valid, y_sorted, 0.0)

    # The quintiles are the first order statistics with rank / N >= 0.2 and 0.8; the groups
    # then differ in size by a unit or so, hence a ratio of means rather than of totals.
    frac = ranks / N_i[:, None]
    n_bot = jnp.sum(valid & (frac < 0.2), axis=1) + 1.0
    q_80 = jnp.sum(valid & (frac < 0.8), axis=1) + 1.0
    n_top = N_i - q_80

    mean_bot = jnp.sum(y_s * (ranks <= n_bot[:, None]), axis=1) / n_bot
    mean_top = jnp.sum(y_s * ((ranks > q_80[:, None]) & valid), axis=1) / jnp.maximum(n_top, 1.0)
    return jnp.where((mean_bot > 1e-6) & (n_top > 0), mean_top / mean_bot, 0.0)


def calc_qsr(y, mask, N_i):
    """Quintile share ratio (S80/S20) of each area's units."""
    y_safe = jnp.where(mask > 0, y, jnp.inf)
    return _qsr_sorted(jnp.sort(y_safe, axis=1), N_i)


_SORTED_INDICATORS = {
    calc_median: _median_sorted,
    calc_gini: _gini_sorted,
    calc_qsr: _qsr_sorted,
}


def eval_indicators(y, mask, N_i, lines, indicator_fns):
    """Evaluate all indicators, sorting `y` at most once when rank indicators are present.

    `lines` has one entry per indicator: its poverty line, or None if it takes none.
    """
    y_sorted = None
    if any(fn in _SORTED_INDICATORS for fn in indicator_fns):
        y_sorted = jnp.sort(jnp.where(mask > 0, y, jnp.inf), axis=1)
    return tuple(
        _SORTED_INDICATORS[fn](y_sorted, N_i)
        if fn in _SORTED_INDICATORS
        else fn(y, mask, N_i)
        if line is None
        else fn(y, mask, N_i, line)
        for fn, line in zip(indicator_fns, lines, strict=True)
    )


def _generate_synthetic_population(
    k1_areas,
    k2_areas,
    xb_padded,
    u_eblup,
    sigma_u_cond,
    sigma_e,
    lmbda,
    shift,
    max_N,
    transformation,
):
    """Simulate one population from per-area keys, so draws do not depend on bucketing.

    `max_N` may differ between buckets: `normal(k, (n,))` is a prefix of `normal(k, (m,))`.
    """

    def generate_area(k_u, k_e, xb_i, u_i, u_cond_scale):
        # Draw in the design's dtype (float32; see simulate_ebp_padded).
        u_sim = u_i + jax.random.normal(k_u, dtype=xb_i.dtype) * u_cond_scale
        e_sim = jax.random.normal(k_e, (max_N,), dtype=xb_i.dtype) * sigma_e
        y_star = xb_i + u_sim + e_sim

        y_trans = inverse_transform(y_star, lmbda, transformation)
        y_out = y_trans - shift
        # Draws past the Box-Cox pole (lambda * y + 1 <= 0) map to 0, keeping
        # built-in indicators finite.
        return jnp.where(jnp.isfinite(y_out), y_out, 0.0)

    return jax.vmap(generate_area)(k1_areas, k2_areas, xb_padded, u_eblup, sigma_u_cond)


#: Bytes per batch of simulated draws. Batch size barely affects speed, while peak
#: memory (about ten times this) tracks it, so it is kept low.
_SIM_BYTES_BUDGET = 64 * 1024 * 1024


def _mc_batch_size(
    n_areas: int, max_N: int, n_mc: int, bytes_budget: int = _SIM_BYTES_BUDGET
) -> int:
    """Monte Carlo draws to hold at once; 4 bytes per cell, as the simulation is float32."""
    per_draw = max(n_areas * max_N * 4, 1)
    cap = int(min(n_mc, max(1, bytes_budget // per_draw)))
    if cap >= n_mc:
        return cap
    # Even batches: the scan pads the last one with draws it simulates and discards.
    n_batches = -(-n_mc // cap)
    return -(-n_mc // n_batches)


@partial(
    jax.jit,
    static_argnames=["n_mc", "indicator_fns", "transformation", "n_areas_total", "bytes_budget"],
)
def simulate_ebp_padded(
    rng_key,
    n_mc: int,
    X_pop_padded: jnp.ndarray,
    mask_pop: jnp.ndarray,
    beta: jnp.ndarray,
    u_eblup: jnp.ndarray,
    gamma: jnp.ndarray,
    sigma_u: float,
    sigma_e: float,
    lmbda: float,
    shift: float,
    lines: tuple[float | None, ...],  # traced, so a new line does not recompile
    indicator_fns: Sequence[Callable],
    transformation: str = "boxcox",
    area_idx=None,
    n_areas_total: int | None = None,
    y_obs=None,  # observed outcomes on the original scale, in the population layout
    obs_mask=None,  # 1 where y_obs replaces the draw
    bytes_budget: int = _SIM_BYTES_BUDGET,
):
    """EBP Monte Carlo simulation, batched so memory does not grow with n_mc.

    Padded keys in the last batch get weight 0, so they stay out of the average.
    """
    n_areas, max_N, _ = X_pop_padded.shape

    # Draws run in float32 (Monte Carlo error dwarfs its rounding). Every input is cast,
    # scalars too, since one float64 operand promotes the draw back under x64.
    f32 = jnp.float32
    X_pop_padded = X_pop_padded.astype(f32)
    mask_pop = mask_pop.astype(f32)
    beta = beta.astype(f32)
    u_eblup = u_eblup.astype(f32)
    gamma = gamma.astype(f32)
    sigma_u = jnp.asarray(sigma_u, f32)
    sigma_e = jnp.asarray(sigma_e, f32)
    lmbda = jnp.asarray(lmbda, f32)
    shift = jnp.asarray(shift, f32)
    lines = tuple(None if line is None else jnp.asarray(line, f32) for line in lines)
    if obs_mask is not None:
        y_obs = y_obs.astype(f32)
        obs_mask = obs_mask.astype(f32)

    N_i = jnp.sum(mask_pop, axis=1)
    sigma_u_cond = jnp.sqrt(sigma_u**2 * (1.0 - gamma))
    # Fixed part does not change across MC draws; hoist out of vmap/scan.
    xb_padded = jnp.einsum("ijk,k->ij", X_pop_padded, beta)

    keys = jax.random.split(rng_key, n_mc)

    # Split keys over every area, then index, so an area's draws ignore its bucket.
    n_split = n_areas_total if n_areas_total is not None else n_areas

    def _area_keys(k):
        keys_all = jax.random.split(k, n_split)
        return keys_all if area_idx is None else keys_all[area_idx]

    def single_iteration(key):
        k1, k2 = jax.random.split(key, 2)
        y_sim = _generate_synthetic_population(
            _area_keys(k1),
            _area_keys(k2),
            xb_padded,
            u_eblup,
            sigma_u_cond,
            sigma_e,
            lmbda,
            shift,
            max_N,
            transformation,
        )
        if obs_mask is not None:
            # Sampled units keep their draws but discard them, so every other unit
            # draws the same numbers as when the whole census is simulated.
            y_sim = jnp.where(obs_mask > 0, y_obs, y_sim)
        return eval_indicators(y_sim, mask_pop, N_i, lines, indicator_fns)

    batch = _mc_batch_size(n_areas, max_N, n_mc, bytes_budget)
    if batch >= n_mc:
        # Small enough to do in one pass; keep the direct vmap. The mean over
        # draws is taken in float64, like the scan accumulator below.
        results_batch = jax.vmap(single_iteration)(keys)
        return tuple(jnp.mean(res.astype(jnp.float64), axis=0) for res in results_batch)

    n_batches = -(-n_mc // batch)  # ceil
    pad = n_batches * batch - n_mc
    keys_padded = jnp.concatenate([keys, jnp.zeros((pad, 2), dtype=keys.dtype)], axis=0)
    weights = jnp.concatenate([jnp.ones(n_mc), jnp.zeros(pad)]).reshape(n_batches, batch)
    keys_batched = keys_padded.reshape(n_batches, batch, 2)

    def scan_step(carry, xs):
        batch_keys, batch_weights = xs
        res = jax.vmap(single_iteration)(batch_keys)
        sums = tuple(jnp.sum(r * batch_weights[:, None], axis=0) for r in res)
        return tuple(c + t for c, t in zip(carry, sums)), None

    init = tuple(jnp.zeros(n_areas) for _ in indicator_fns)
    totals, _ = jax.lax.scan(scan_step, init, (keys_batched, weights))
    return tuple(t / n_mc for t in totals)


# Keys are the names results report; callers map user spellings onto them.
INDICATOR_REGISTRY = {
    "Mean": calc_mean,
    "Median": calc_median,
    "Poverty Headcount": calc_headcount,
    "Poverty Gap": calc_poverty_gap,
    "Poverty Severity": calc_poverty_severity,
    "Gini Coefficient": calc_gini,
    "Quintile Share Ratio": calc_qsr,
}
