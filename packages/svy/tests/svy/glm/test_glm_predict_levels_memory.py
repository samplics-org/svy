# tests/svy/glm/test_glm_predict_levels_memory.py
"""predict() on ordinal and multinomial fits over many rows: same numbers, bounded memory."""

from __future__ import annotations

import tracemalloc

import numpy as np
import polars as pl
import pytest

import svy


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

N_FIT = 3000
K = 30
PROFILES = 7
REPEATS = 6000  # 42,000 rows: several chunks, their edges inside a block of profiles
XS = [f"x{j}" for j in range(K)]


def _frame() -> pl.DataFrame:
    rng = np.random.default_rng(20261210)
    x = rng.normal(size=(N_FIT, K))
    latent = x[:, :3] @ np.array([0.6, -0.4, 0.3]) + rng.logistic(size=N_FIT)
    y = 1 + np.searchsorted([-1.5, -0.5, 0.3, 1.0, 2.0], latent)
    return pl.DataFrame(
        {
            "y": y,
            **{name: x[:, j] for j, name in enumerate(XS)},
            "off": rng.uniform(-0.5, 0.5, N_FIT),
            "psu": np.arange(N_FIT) // 10,
            "w": rng.uniform(1, 3, N_FIT),
        }
    )


@pytest.fixture(scope="module")
def fits() -> dict:
    df = _frame()
    sample = svy.Sample(df, svy.Design(psu="psu", wgt="w"))
    return {
        "ordinal": sample.glm.ordinal("y", x=XS, offset="off"),
        "multinomial": sample.glm.multinomial("y", x=XS),
        "profiles": df.head(PROFILES),
    }


def _tiled(profiles: pl.DataFrame) -> pl.DataFrame:
    return pl.concat([profiles] * REPEATS)


@pytest.mark.parametrize("model", ["ordinal", "multinomial"])
def test_many_rows_repeat_the_profiles_predictions(fits, model):
    fit, profiles = fits[model], fits["profiles"]
    small = fit.predict(profiles)
    big = fit.predict(_tiled(profiles))

    assert len(big) == REPEATS * len(small)
    np.testing.assert_array_equal(big.level, np.tile(small.level, REPEATS))
    for field in ("est", "se", "lci", "uci"):
        got = getattr(big, field).reshape(REPEATS, -1)
        want = getattr(small, field)
        # The same arithmetic per row; matrix products may round differently by block size.
        np.testing.assert_allclose(got, np.broadcast_to(want, got.shape), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("model", ["ordinal", "multinomial"])
def test_memory_stays_under_one_dense_gradient_array(fits, model):
    fit = fits[model]
    new_data = _tiled(fits["profiles"])
    n_levels = len(fit.levels)
    n_params = len(fit.covariance)
    dense_gradients = new_data.height * n_levels * n_params * 8

    tracemalloc.start()
    try:
        fit.predict(new_data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < dense_gradients


def test_no_rows(fits):
    for model in ("ordinal", "multinomial"):
        pred = fits[model].predict(fits["profiles"].head(0))
        assert len(pred) == 0
        assert pred.se.shape == (0,)
