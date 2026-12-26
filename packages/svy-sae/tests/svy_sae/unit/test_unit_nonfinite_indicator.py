"""ebp warns when an indicator produces NaN or infinite estimates or MSEs."""

import warnings

import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from svy.errors import ModelWarning
from svy_sae import UnitLevel
from svy_sae._common.utils import warn_nonfinite_indicators


TITLE = "Non-finite indicator values"


def test_finite_estimates_and_mse_do_not_warn():
    est = {"Mean": np.array([1.0, 2.0]), "theil": np.array([0.2, 0.3])}
    mse = {"Mean": np.array([0.1, 0.2]), "theil": np.array([0.01, 0.02])}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_nonfinite_indicators(est, {}, ["A", "B"], hint="")
        warn_nonfinite_indicators(est, mse, ["A", "B"], hint="")
    assert caught == []


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_nonfinite_estimates_only_names_indicator_and_areas(bad_val):
    est = {"Mean": np.array([1.0, 2.0, 3.0]), "theil": np.array([0.2, bad_val, 0.4])}
    with pytest.warns(ModelWarning, match=TITLE) as caught:
        warn_nonfinite_indicators(est, {}, ["A", "B", "C"], hint="use jnp.where")
    msg = str(caught[0].message)
    assert "theil (estimates in area ['B'])" in msg
    assert "Mean" not in msg
    assert "MSE" not in msg.split("theil")[1].split(")")[0]
    assert caught[0].message.hint == "use jnp.where"


def test_nonfinite_mse_only_and_combined_reporting():
    areas = np.array([10, 20, 30])
    est = {
        "a": np.array([1.0, 2.0, 3.0]),
        "b": np.array([np.nan, 2.0, 3.0]),
        "c": np.array([np.nan, 2.0, 3.0]),
    }
    mse = {
        "a": np.array([0.1, np.nan, np.inf]),
        "b": np.array([np.nan, 0.2, 0.3]),
        "c": np.array([np.nan, np.nan, 0.3]),
    }
    with pytest.warns(ModelWarning, match=TITLE) as caught:
        warn_nonfinite_indicators(est, mse, areas, hint="")
    msg = str(caught[0].message)
    assert "a (MSE in areas [20, 30])" in msg
    assert "b (estimates and MSE in area [10])" in msg
    assert "c (estimates in area [10]; MSE in areas [10, 20])" in msg


def test_more_than_five_affected_areas_are_truncated():
    areas = [f"D{i}" for i in range(8)]
    est = {"theil": np.array([np.nan] * 7 + [0.1])}
    with pytest.warns(ModelWarning, match=TITLE) as caught:
        warn_nonfinite_indicators(est, {}, areas, hint="")
    assert "areas ['D0', 'D1', 'D2', 'D3', 'D4'] and 2 more" in str(caught[0].message)


@pytest.fixture(scope="module")
def skewed_data():
    """Low-mean areas cross the Box-Cox pole during simulation; high-mean areas do not."""
    rng = np.random.default_rng(7)
    n_areas, per_area = 6, 40
    areas = np.repeat([f"D{i}" for i in range(n_areas)], per_area)
    # Area D0 sits near zero so Box-Cox(lambda=0.5) draws cross -1/lambda and map to 0.
    x = np.concatenate(
        [np.full(per_area, -2.5), np.repeat(np.linspace(2.0, 5.0, n_areas - 1), per_area)]
    )
    y = np.maximum(0.5, (0.5 * (2.0 + 1.2 * x + rng.normal(scale=1.2, size=len(x))) + 1.0) ** 2)
    census = pl.DataFrame({"area": areas, "x": x})
    sample = census.with_columns(y=pl.Series(y)).filter(np.arange(len(x)) % 4 == 0)
    return sample, census


def _unguarded_theil(y, mask, N_i):
    mean = jnp.sum(y * mask, axis=1) / jnp.maximum(N_i, 1.0)
    ratio = y / mean[:, None]
    # 0 * log(0) is NaN whenever a real unit simulates to 0.
    term = jnp.where(mask > 0, ratio * jnp.log(ratio), 0.0)
    return jnp.sum(term, axis=1) / jnp.maximum(N_i, 1.0)


def _guarded_theil(y, mask, N_i):
    mean = jnp.sum(y * mask, axis=1) / jnp.maximum(N_i, 1.0)
    ratio = jnp.where((mask > 0) & (y > 0), y / mean[:, None], 1.0)
    term = jnp.where((mask > 0) & (y > 0), ratio * jnp.log(ratio), 0.0)
    return jnp.sum(term, axis=1) / jnp.maximum(N_i, 1.0)


def test_ebp_warns_for_boxcox_zero_draw_in_custom_indicator(skewed_data):
    sample, census = skewed_data
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = UnitLevel(sample).ebp(
            y="y",
            x="x",
            area="area",
            pop_data=census,
            transformation="boxcox",
            boxcox_param=0.5,
            indicators=["mean", _unguarded_theil],
            n_mc=50,
            n_reps=0,
            rng=11,
        )
    nonfinite = [
        w for w in caught if isinstance(w.message, ModelWarning) and TITLE in str(w.message)
    ]
    assert len(nonfinite) == 1
    w = nonfinite[0]
    assert w.filename == __file__

    preds = res.to_polars("predictions")
    mean_preds = preds.filter(pl.col("indicator") == "Mean")["pred"].to_numpy()
    assert np.isfinite(mean_preds).all()

    theil = preds.filter(pl.col("indicator") == "_unguarded_theil")
    bad_areas = theil.filter(~pl.col("pred").is_finite())["area"].to_list()
    assert "D0" in bad_areas
    assert theil.filter(pl.col("pred").is_finite()).height > 0

    msg = str(w.message)
    assert "_unguarded_theil" in msg
    assert "Mean" not in msg
    assert "'D0'" in msg
    assert "Box-Cox pole" in w.message.hint
    assert "jnp.where" in w.message.hint


def test_ebp_does_not_warn_when_custom_indicator_guards_zeros(skewed_data):
    sample, census = skewed_data
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = UnitLevel(sample).ebp(
            y="y",
            x="x",
            area="area",
            pop_data=census,
            transformation="boxcox",
            boxcox_param=0.5,
            indicators=["mean", _guarded_theil],
            n_mc=50,
            n_reps=0,
            rng=11,
        )
    assert not [w for w in caught if TITLE in str(w.message)]
    preds = res.to_polars("predictions")["pred"].to_numpy()
    assert np.isfinite(preds).all()


def test_ebp_warns_for_infinite_from_unguarded_padding(caplog):
    rng = np.random.default_rng(13)
    # More areas than size buckets (4) with distinct sizes guarantees padded cells.
    sizes = [10, 12, 15, 20, 24, 30]
    areas = [a for i, n in enumerate(sizes) for a in [f"P{i}"] * n]
    x = rng.normal(size=len(areas))
    y = 20.0 + x + rng.normal(scale=0.5, size=len(areas))
    census = pl.DataFrame({"area": areas, "x": x})
    sample = census.with_columns(y=pl.Series(y)).filter(np.arange(len(areas)) % 2 == 0)

    def unguarded_inverse_mean(y, mask, N_i):
        # Zeroing padded cells before dividing yields inf in every padded area.
        return jnp.sum(1.0 / (y * mask), axis=1) / jnp.maximum(N_i, 1.0)

    with caplog.at_level("WARNING"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = UnitLevel(sample).ebp(
            y="y",
            x="x",
            area="area",
            pop_data=census,
            transformation="none",
            indicators=["mean", unguarded_inverse_mean],
            n_mc=5,
            n_reps=0,
            rng=3,
        )
    nonfinite = [
        w for w in caught if isinstance(w.message, ModelWarning) and TITLE in str(w.message)
    ]
    assert len(nonfinite) == 1
    msg = str(nonfinite[0].message)
    assert "unguarded_inverse_mean" in msg
    assert "Mean" not in msg
    assert "mask == 0" in nonfinite[0].message.hint
    assert "Box-Cox" not in nonfinite[0].message.hint
    assert "exceed 10x" not in caplog.text

    inv = res.to_polars("predictions").filter(pl.col("indicator") == "unguarded_inverse_mean")
    bad = inv.filter(~pl.col("pred").is_finite())["area"].to_list()
    assert bad
    assert all(repr(a) in msg for a in bad[:5])


def test_ebp_warns_when_only_bootstrap_mse_is_nonfinite():
    rng = np.random.default_rng(19)
    n_areas, per_area = 8, 25
    areas = np.repeat([f"A{i}" for i in range(n_areas)], per_area)
    x = rng.normal(size=len(areas))
    u = rng.normal(scale=0.6, size=n_areas)
    y = 10.0 + 0.5 * x + u[np.repeat(np.arange(n_areas), per_area)] + rng.normal(size=len(areas))
    census = pl.DataFrame({"area": areas, "x": x})
    sample = census.with_columns(y=pl.Series(y)).filter(np.arange(len(areas)) % 5 == 0)

    # First check the minimum simulated value is comfortably above 6.5 for 3 MC draws,
    # while 30 bootstrap replicates (simulating both truth and refits) hit a tail draw < 6.0.
    def tail_sensitive(y, mask, N_i):
        valid_min = jnp.min(jnp.where(mask > 0, y, jnp.inf), axis=1)
        mean = jnp.sum(y * mask, axis=1) / jnp.maximum(N_i, 1.0)
        return jnp.where(valid_min < 6.2, jnp.nan, mean)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = UnitLevel(sample).ebp(
            y="y",
            x="x",
            area="area",
            pop_data=census,
            transformation="none",
            indicators=["mean", tail_sensitive],
            n_mc=3,
            n_reps=25,
            rng=2,
            progress_bar=False,
        )

    preds = res.to_polars("predictions").filter(pl.col("indicator") == "tail_sensitive")
    assert np.isfinite(preds["pred"].to_numpy()).all()
    bad_mse_areas = preds.filter(~pl.col("mse").is_finite())["area"].to_list()
    assert bad_mse_areas

    nonfinite = [
        w for w in caught if isinstance(w.message, ModelWarning) and TITLE in str(w.message)
    ]
    assert len(nonfinite) == 1
    msg = str(nonfinite[0].message)
    assert "tail_sensitive (MSE in " in msg
    assert "estimates in" not in msg
    assert all(repr(a) in msg for a in bad_mse_areas[:5])
