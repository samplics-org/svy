"""The EBP bootstrap's replicates share one memory budget."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from svy_sae import Indicator, UnitLevel
from svy_sae.kernels.bootstrap import _run_batch
from svy_sae.kernels.unit import bootstrap
from svy_sae.kernels.unit.ebp import (
    INDICATOR_REGISTRY,
    calc_headcount,
    calc_poverty_gap,
    simulate_ebp_padded,
)


def _ebp(sizes, n_sampled=5, n_covariates=1, **kwargs):
    rng = np.random.default_rng(0)
    area, n = np.repeat(np.arange(len(sizes)), sizes), sum(sizes)
    position = np.arange(n) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    X, u = rng.normal(size=(n, n_covariates)), rng.normal(size=len(sizes)) * 0.2
    y = np.exp(3 + 0.3 * X[:, 0] + u[area] + rng.normal(size=n) * 0.4)
    x = [f"x{k}" for k in range(n_covariates)]
    census = pl.DataFrame({"id": np.arange(n), "area": area}).hstack(pl.DataFrame(X, schema=x))
    sample = census.with_columns(y=pl.Series(y)).filter(position < n_sampled)
    options = dict(indicators=Indicator.FGT(line=15.0), transformation="log", rng=1)
    return UnitLevel(sample).ebp(y="y", x=x, area="area", pop_data=census, **(options | kwargs))


class _Measured(Exception):
    pass


@pytest.mark.parametrize(
    ("sizes", "options"),
    [
        ([400] * 50, {"n_mc": 200}),
        ([400] * 50, {"n_mc": 200, "transformation": "boxcox"}),
        ([400] * 50, {"n_mc": 200, "predictor": "eb", "unit_id": "id"}),
        ([20] * 40 + [20_000, 9_000, 3_000], {"n_mc": 200}),
        ([4_000] * 50, {"n_mc": 1}),  # the census outweighs the draws
        ([40_000] * 10, {"n_mc": 20}),
        # The design outweighs both.
        ([4_000] * 10, {"n_mc": 1, "n_sampled": 20, "n_covariates": 60}),
    ],
    ids=["even", "boxcox", "eb", "uneven", "one-draw", "large", "many-covariates"],
)
def test_replicates_held_at_once_need_under_a_gigabyte(monkeypatch, sizes, options):
    def measure(
        model, params, data, options, keys, *, batch_size, max_threads=None, progress=None, double
    ):
        batch = keys[:batch_size]
        lowered = _run_batch.lower(batch, np.ones(len(batch), bool), params, data, model, options)
        per_batch = lowered.compile().memory_analysis().temp_size_in_bytes
        raise _Measured(per_batch * min(max_threads or 1, len(keys)))

    monkeypatch.setattr(bootstrap, "bootstrap_mse", measure)
    with pytest.raises(_Measured) as measured:
        _ebp(sizes, n_reps=100, **options)
    # 64 MB of draws, and XLA's temporaries take up to 11 times the draws.
    assert measured.value.args[0] < 2**30


def test_mse_is_the_same_on_one_cpu_or_many(monkeypatch):
    def mse(n_cpus):
        monkeypatch.setattr(os, "process_cpu_count", lambda: n_cpus, raising=False)
        res = _ebp([30, 60, 45, 80, 25, 50], n_mc=20, n_reps=9)
        return res.to_polars("predictions")["mse"].to_numpy()

    one = mse(1)
    assert np.all(one > 0)
    np.testing.assert_array_equal(mse(8), one)


@pytest.mark.parametrize("n_mc", [1, 7, 30])
@pytest.mark.parametrize("draws_held", [1, 4, 30])
def test_simulated_indicators_do_not_depend_on_the_memory_budget(n_mc, draws_held):
    n_areas, width = 6, 40
    counts = np.array([40, 1, 12, 25, 33, 8])
    mask = (np.arange(width) < counts[:, None]).astype(float)
    X = np.random.default_rng(2).normal(size=(n_areas, width, 2)) * mask[:, :, None]

    def simulate(**budget):
        values = simulate_ebp_padded(
            jax.random.PRNGKey(4),
            n_mc,
            jnp.array(X),
            jnp.array(mask),
            jnp.array([0.5, -0.3]),
            jnp.linspace(-0.4, 0.4, n_areas),
            jnp.full(n_areas, 0.6),
            0.4,
            0.8,
            0.0,
            0.0,
            (1.0, 1.0, None),
            indicator_fns=(calc_headcount, calc_poverty_gap, INDICATOR_REGISTRY["Median"]),
            transformation="log",
            **budget,
        )
        return np.stack(values)

    held = simulate(bytes_budget=draws_held * n_areas * width * 4)
    np.testing.assert_allclose(held, simulate(), rtol=1e-6)
