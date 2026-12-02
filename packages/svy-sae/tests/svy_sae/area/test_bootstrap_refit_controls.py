from pathlib import Path

import jax
import numpy as np
import polars as pl
import pytest

from svy_sae.kernels.area.bootstrap import mse_bootstrap_area_fh
from svy_sae.kernels.area.spatial import fit_sar, mse_bootstrap_sar


DATA_DIR = Path(__file__).parents[1] / "data"


def _fh_mse(**controls):
    rng = np.random.default_rng(7)
    X = np.column_stack([np.ones(23), rng.normal(size=(23, 2))])
    D = rng.uniform(0.5, 2.0, 23)
    mse, _ = mse_bootstrap_area_fh(
        X=X,
        D=D,
        beta_hat=np.array([0.5, 1.0, -1.0]),
        sigma_u=0.9,
        method="REML",
        B=200,
        rng_key=jax.random.PRNGKey(0),
        progress_bar=False,
        **controls,
    )
    return mse


def _sar_mse(**controls):
    grapes = pl.read_csv(DATA_DIR / "grapes.csv")
    pairs = pl.read_csv(DATA_DIR / "grapes_W.csv")
    W = np.zeros((grapes.height, grapes.height))
    W[pairs["from"].to_numpy() - 1, pairs["to"].to_numpy() - 1] = pairs["weight"].to_numpy()
    X = np.column_stack([np.ones(grapes.height), grapes["area"], grapes["workdays"]])
    y, D = grapes["grapehect"].to_numpy(), grapes["var"].to_numpy()
    mse, _ = mse_bootstrap_sar(X, D, W, fit_sar(X, y, D, W), 5, jax.random.PRNGKey(0), **controls)
    return mse


@pytest.mark.parametrize("mse", [_fh_mse, _sar_mse], ids=["fh", "sar"])
def test_refits_follow_max_iter(mse):
    # max_iter=0 leaves every refit at its starting value.
    assert not np.allclose(mse(max_iter=0), mse(max_iter=100))


@pytest.mark.parametrize("mse", [_fh_mse, _sar_mse], ids=["fh", "sar"])
def test_default_controls_are_the_public_defaults(mse):
    np.testing.assert_array_equal(mse(), mse(tol=1e-5, max_iter=100))


def test_sar_mse_does_not_depend_on_the_batch_size():
    # Same draws summed in another order: only rounding differs.
    np.testing.assert_allclose(_sar_mse(batch_size=2), _sar_mse(), rtol=1e-12)
