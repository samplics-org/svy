import os
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from svy_sae.kernels.bootstrap import BootstrapModel, _run_batch, bootstrap_mse


# Replicate i has key (i, 0) and errors (i + 1, -2 (i + 1)); every third one fails.
def _simulate(params, key, data, options):
    return jnp.array([-1.0, 2.0]), key[0] * params


def _refit(y, data, options):
    return data["slope"] * y, y % 3 != 0


VECTORIZED = BootstrapModel(_simulate, _refit, vectorize=True)
ONE_BY_ONE = BootstrapModel(_simulate, _refit, vectorize=False)
MODELS = pytest.mark.parametrize("model", [VECTORIZED, ONE_BY_ONE], ids=["vmap", "threads"])


def _run(model, n_reps, batch_size, **kwargs):
    keys = np.zeros((n_reps, 2), dtype=np.uint32)
    keys[:, 0] = np.arange(1, n_reps + 1)
    data = {"slope": np.array([1.0, -2.0])}
    return bootstrap_mse(model, 1.0, data, None, keys, batch_size=batch_size, **kwargs)[:2]


@MODELS
@pytest.mark.parametrize("batch_size", [1, 4, 100])
@pytest.mark.parametrize("n_reps", [1, 3, 4, 5, 12])
def test_mean_squared_error_and_failures_match_the_hand_calculation(model, n_reps, batch_size):
    mse, n_failed = _run(model, n_reps, batch_size)
    mean_sq = sum((i + 1) ** 2 for i in range(1, n_reps + 1)) / n_reps
    np.testing.assert_allclose(mse, [mean_sq, 4 * mean_sq], rtol=1e-14)
    assert n_failed == n_reps // 3


@pytest.mark.parametrize("vectorize", [True, False])
def test_errors_with_several_axes_are_averaged_over_replicates_only(vectorize):
    def simulate(params, key, data, options):
        return jnp.full((2, 3), -1.0), key[0] * jnp.array([[1.0], [2.0]]) * jnp.ones(3)

    def refit(y, data, options):
        return y, True

    model = BootstrapModel(simulate, refit, vectorize)
    mse, _ = _run(model, 5, 4)
    rows = [[sum((c * i + 1) ** 2 for i in range(1, 6)) / 5] * 3 for c in (1, 2)]
    np.testing.assert_allclose(mse, rows, rtol=1e-14)


@MODELS
@pytest.mark.parametrize("batch_size", [1, 4, 100])
def test_top_share_is_the_largest_replicate_over_the_sum_across_areas(model, batch_size):
    keys = np.zeros((5, 2), dtype=np.uint32)
    keys[:, 0] = [3, 9, 1, 2, 4]
    data = {"slope": np.array([1.0, -2.0])}
    result = bootstrap_mse(model, 1.0, data, None, keys, batch_size=batch_size)
    # Replicate i adds 5 (i + 1)^2 over the two areas.
    assert result.top_share == pytest.approx(100 / (16 + 100 + 4 + 9 + 25), rel=1e-14)


@pytest.mark.filterwarnings("error")
def test_errors_of_zero_have_a_top_share_of_zero():
    def simulate(params, key, data, options):
        return jnp.zeros((2, 3)), jnp.array([[0.0], [1.0]]) * jnp.ones(3)

    def refit(y, data, options):
        return y, True

    keys = np.zeros((4, 2), dtype=np.uint32)
    model = BootstrapModel(simulate, refit, vectorize=True)
    result = bootstrap_mse(model, 1.0, {}, None, keys, batch_size=4)
    np.testing.assert_allclose(result.top_share, [0.0, 0.25], rtol=1e-14)


@MODELS
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_no_replicates_gives_nan_not_zero(model):
    mse, n_failed = _run(model, 0, 4)
    np.testing.assert_array_equal(mse, [np.nan, np.nan])
    assert n_failed == 0


@MODELS
def test_any_number_of_replicates_shares_one_compilation(model):
    _run(model, 4, 4)
    compiled = _run_batch._cache_size()
    for n_reps in (1, 5, 11):
        _run(model, n_reps, 4)
    assert _run_batch._cache_size() == compiled


def test_padding_is_not_refitted_when_replicates_run_one_by_one():
    refits = []

    def refit(y, data, options):
        jax.debug.callback(lambda value: refits.append(float(value)), y)
        return _refit(y, data, options)

    _run(BootstrapModel(_simulate, refit, vectorize=False), 5, 4)
    jax.effects_barrier()
    assert sorted(refits) == [1.0, 2.0, 3.0, 4.0, 5.0]


@pytest.mark.parametrize("max_threads", [1, 3])
def test_no_more_replicates_run_at_once_than_max_threads(max_threads, monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 8, raising=False)
    lock, running, peak = threading.Lock(), 0, 0

    def hold(y):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.02)
        with lock:
            running -= 1
        return y

    def refit(y, data, options):
        return _refit(jax.pure_callback(hold, y, y), data, options)

    model = BootstrapModel(_simulate, refit, vectorize=False)
    mse, _ = _run(model, 16, 1, max_threads=max_threads)
    mean_sq = sum((i + 1) ** 2 for i in range(1, 17)) / 16
    np.testing.assert_allclose(mse, [mean_sq, 4 * mean_sq], rtol=1e-14)
    assert 1 <= peak <= max_threads


@MODELS
def test_progress_counts_replicates_not_padding(model, monkeypatch, capsys):
    monkeypatch.setattr("svy_sae.kernels._progress._DELAY", 0.0)
    _run(model, 5, 4, progress="toy bootstrap")
    err = capsys.readouterr().err
    assert "toy bootstrap" in err
    assert "5/5" in err


# The refitted parameter is y, so replicate i has y = i, then y = i j on the draws of the next.
def _refit_with_params(y, data, options):
    return *_refit(y, data, options), y


DOUBLE = pytest.mark.parametrize(
    "model",
    [BootstrapModel(_simulate, _refit_with_params, vectorize=v) for v in (True, False)],
    ids=["vmap", "threads"],
)


@DOUBLE
@pytest.mark.parametrize("batch_size", [1, 4, 100])
@pytest.mark.parametrize("n_reps", [2, 4, 5])
def test_double_bootstrap_matches_the_hand_calculation(model, n_reps, batch_size):
    mse, n_failed = _run(model, n_reps, batch_size, double=True)
    pairs = [(i, i % n_reps + 1) for i in range(1, n_reps + 1)]
    u = sum((i + 1) ** 2 for i, _ in pairs) / n_reps
    v = sum((i * j + 1) ** 2 for i, j in pairs) / n_reps
    np.testing.assert_allclose(mse, [u**2 / v, 4 * u**2 / v], rtol=1e-14)
    assert n_failed == sum((i % 3 == 0) + (i * j % 3 == 0) for i, j in pairs)


@pytest.mark.filterwarnings("error")
def test_double_bootstrap_of_an_area_without_error_is_zero():
    def simulate(params, key, data, options):
        return jnp.zeros(2), jnp.array([0.0, 1.0]) * params

    def refit(y, data, options):
        return y, True, 2.0

    model = BootstrapModel(simulate, refit, vectorize=True)
    mse, _ = _run(model, 3, 4, double=True)
    # Squared errors 1, then 4 from the refitted parameter 2.
    np.testing.assert_allclose(mse, [0.0, 1 / 4], rtol=1e-14)


@DOUBLE
def test_double_bootstrap_shares_one_compilation_and_leaves_the_single_one_alone(model):
    single, _ = _run(model, 5, 4)
    _run(model, 4, 4, double=True)
    compiled = _run_batch._cache_size()
    _run(model, 11, 4, double=True)
    np.testing.assert_array_equal(_run(model, 5, 4)[0], single)
    assert _run_batch._cache_size() == compiled
