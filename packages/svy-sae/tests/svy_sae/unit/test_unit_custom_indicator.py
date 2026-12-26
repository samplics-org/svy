"""Custom indicator validation and execution in UnitLevel.ebp."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from svy.errors import UsageError
from svy_sae import UnitLevel


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(23)
    sizes = [18, 22, 26, 20, 24, 30]
    uid = np.arange(sum(sizes))
    area = [f"A{i}" for i, n in enumerate(sizes) for _ in range(n)]
    x = rng.normal(size=len(uid))
    y = np.exp(2.0 + 0.3 * x + rng.normal(scale=0.35, size=len(uid)))
    census = pl.DataFrame({"uid": uid, "area": area, "x": x, "y": y})
    sample = census.filter(pl.col("uid") % 2 == 0)
    return sample, census


def _ebp(sample, pop, indicators, **kw):
    args = dict(
        x="x",
        area="area",
        pop_data=pop,
        transformation="log",
        indicators=indicators,
        n_mc=5,
        n_reps=0,
        rng=1,
    )
    return UnitLevel(sample).ebp("y", **(args | kw))


def _np_decile_ratio(y, mask, N_i):
    masked = np.where(mask > 0, y, np.nan)
    return np.nanquantile(masked, 0.9, axis=1) / np.nanquantile(masked, 0.1, axis=1)


def _np_log_mean(y, mask, N_i):
    return np.log(y).sum(axis=1) / N_i


def _np_median(y, mask, N_i):
    return np.median(y, axis=1)


@pytest.mark.parametrize("bad_fn", [_np_decile_ratio, _np_log_mean, _np_median])
def test_numpy_indicator_raises_clear_usage_error(data, bad_fn):
    sample, census = data
    with pytest.raises(UsageError, match="not compatible with JAX") as err:
        _ebp(sample, census, indicators=["mean", bad_fn])
    assert err.value.param == "indicators"
    assert bad_fn.__name__ in str(err.value)
    assert "Mean" not in str(err.value)
    assert "jax.numpy" in err.value.hint


def test_boolean_indexing_indicator_raises_clear_usage_error(data):
    sample, census = data

    def bad_mask_index(y, mask, N_i):
        return y[mask > 0].sum() / N_i

    with pytest.raises(UsageError, match="boolean indexing") as err:
        _ebp(sample, census, indicators=bad_mask_index)
    assert err.value.param == "indicators"
    assert "bad_mask_index" in str(err.value)
    assert "jnp.where" in err.value.hint


def _branch_on_mask(y, mask, N_i):
    return y.sum(axis=1) / N_i if (mask > 0).any() else N_i


def _cast_to_int(y, mask, N_i):
    return jnp.ones(int(N_i[0]))


def _cast_to_float(y, mask, N_i):
    return float(y[0, 0]) * N_i


@pytest.mark.parametrize("bad_fn", [_branch_on_mask, _cast_to_int, _cast_to_float])
def test_concretization_in_indicator_raises_clear_usage_error(data, bad_fn):
    sample, census = data
    with pytest.raises(UsageError, match="concrete array values") as err:
        _ebp(sample, census, indicators=bad_fn)
    assert err.value.param == "indicators"
    assert bad_fn.__name__ in str(err.value)
    assert "jnp.where" in err.value.hint


def _too_few_args(y, mask):
    return (y * mask).sum(axis=1)


def _legacy_four_args(y, mask, N_i, threshold):
    return ((y < threshold) * mask).sum(axis=1) / N_i


@pytest.mark.parametrize("bad_fn", [_too_few_args, _legacy_four_args])
def test_wrong_signature_indicator_raises_usage_error(data, bad_fn):
    sample, census = data
    with pytest.raises(UsageError, match="wrong signature") as err:
        _ebp(sample, census, indicators=bad_fn)
    assert err.value.param == "indicators"
    assert bad_fn.__name__ in str(err.value)
    assert "(y, mask, N_i)" in str(err.value)


def _returns_2d(y, mask, N_i):
    return y * mask


def _returns_scalar(y, mask, N_i):
    return jnp.sum(y * mask)


def _wrong_axis(y, mask, N_i):
    return jnp.sum(y * mask, axis=0)


def _returns_list(y, mask, N_i):
    return [1.0, 2.0, 3.0]


def _returns_none(y, mask, N_i):
    return None


@pytest.mark.parametrize(
    "bad_fn", [_returns_2d, _returns_scalar, _wrong_axis, _returns_list, _returns_none]
)
def test_wrong_return_shape_or_type_raises_usage_error(data, bad_fn):
    sample, census = data
    with pytest.raises(UsageError, match="wrong shape") as err:
        _ebp(sample, census, indicators=bad_fn)
    assert err.value.param == "indicators"
    assert err.value.expected == "(n_areas,)"
    assert bad_fn.__name__ in str(err.value)
    assert "axis=1" in err.value.hint


def test_valid_custom_indicators_match_direct_values_when_all_units_observed(data):
    _, census = data

    def decile_ratio(y, mask, N_i):
        vals = jnp.where(mask > 0, y, jnp.nan)
        return jnp.nanquantile(vals, 0.9, axis=1) / jnp.nanquantile(vals, 0.1, axis=1)

    def ops_only_share(y, mask, N_i):
        return ((y < 8.0) * mask).sum(axis=1) / N_i

    def share_below(y, mask, N_i, *, cutoff):
        return ((y < cutoff) * mask).sum(axis=1) / N_i

    @jax.jit
    def jitted_mean(y, mask, N_i):
        return jnp.sum(y * mask, axis=1) / N_i

    bound_share = partial(share_below, cutoff=8.0)

    # Every unit in the census is observed under predictor='eb', so EBP equals the direct value.
    res = _ebp(
        census,
        census.select("uid", "area", "x"),
        indicators=[decile_ratio, ops_only_share, bound_share, jitted_mean],
        predictor="eb",
        unit_id="uid",
    )
    preds = res.to_polars("predictions")

    for area_id, group in census.group_by("area"):
        y_a = group["y"].to_numpy()
        expected = {
            "decile_ratio": float(np.quantile(y_a, 0.9) / np.quantile(y_a, 0.1)),
            "ops_only_share": float(np.mean(y_a < 8.0)),
            "custom_2": float(np.mean(y_a < 8.0)),
            "jitted_mean": float(np.mean(y_a)),
        }
        got = dict(preds.filter(pl.col("area") == area_id[0])["indicator", "pred"].iter_rows())
        for name, val in expected.items():
            assert got[name] == pytest.approx(val, rel=1e-5)
