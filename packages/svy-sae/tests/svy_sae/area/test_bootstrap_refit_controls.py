import jax
import numpy as np
import pytest

from svy_sae.kernels.area.bootstrap import mse_bootstrap_area_fh
from svy_sae.kernels.area.spatial import fit_sar, mse_bootstrap_sar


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
    m = 20
    rng = np.random.default_rng(7)
    W = np.zeros((m, m))
    W[np.arange(m), (np.arange(m) + 1) % m] = W[np.arange(m), (np.arange(m) - 1) % m] = 0.5
    X = np.column_stack([np.ones(m), rng.normal(size=m)])
    D = rng.uniform(0.5, 2.0, m)
    y = X @ [1.0, 1.0] + np.linalg.solve(np.eye(m) - 0.5 * W, rng.normal(size=m))
    y = y + rng.normal(size=m) * np.sqrt(D)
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


def _sar_bootstrap(n_reps, **controls):
    m = 20
    rng = np.random.default_rng(7)
    W = np.zeros((m, m))
    W[np.arange(m), (np.arange(m) + 1) % m] = W[np.arange(m), (np.arange(m) - 1) % m] = 0.5
    X = np.column_stack([np.ones(m), rng.normal(size=m)])
    D = rng.uniform(0.5, 2.0, m)
    y = X @ [1.0, 1.0] + np.linalg.solve(np.eye(m) - 0.5 * W, rng.normal(size=m))
    y = y + rng.normal(size=m) * np.sqrt(D)
    fit = fit_sar(X, y, D, W)
    return mse_bootstrap_sar(X, D, W, fit, n_reps, jax.random.PRNGKey(0), **controls)


@pytest.mark.parametrize("batch_size", [1, 2, 3, 7, 8])
def test_sar_mse_is_the_same_on_one_thread_or_many(batch_size):
    # 7 replicates in one batch run on one thread; smaller batches run side by side.
    one_thread, _ = _sar_bootstrap(7, batch_size=7)
    mse, n_failed = _sar_bootstrap(7, batch_size=batch_size)
    np.testing.assert_allclose(mse, one_thread, rtol=1e-12)
    assert n_failed == 0


def test_sar_bootstrap_is_reproducible_across_threads():
    first, _ = _sar_bootstrap(12, batch_size=1)
    for _ in range(3):
        np.testing.assert_array_equal(_sar_bootstrap(12, batch_size=1)[0], first)


@pytest.mark.parametrize("batch_size", [1, 2, 5, 50])
def test_sar_bootstrap_counts_each_failed_refit_once(batch_size):
    # max_iter=0 converges no refit; batches of 2 leave a padded slot that must not count.
    _, n_failed = _sar_bootstrap(5, batch_size=batch_size, max_iter=0)
    assert n_failed == 5
