"""`Indicator.Custom`: labels, and functions that return several values."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from svy.errors import ModelWarning, UsageError
from svy_sae import Indicator, UnitLevel
from svy_sae.kernels.unit.ebp import eval_indicators, select_value, simulate_ebp_padded


KW = dict(y="y", x="x", area="area", rng=1, progress_bar=False)

# With every unit sampled, the EB returns the indicators of the observed outcomes.
OBSERVED = {"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 5.0, 9.0], "c": [6.0, 7.0, 8.0, 9.0, 10.0]}


def extremes(y, mask, n):
    low = jnp.min(jnp.where(mask > 0, y, jnp.inf), axis=1)
    return low, jnp.max(jnp.where(mask > 0, y, -jnp.inf), axis=1)


def lowest(y, mask, n):
    return extremes(y, mask, n)[0]


def highest(y, mask, n):
    return extremes(y, mask, n)[1]


def share_below(y, mask, n, *, cutoff):
    return ((y < cutoff) * mask).sum(axis=1) / n


def _observed(indicators):
    rows = [(a, v) for a, values in OBSERVED.items() for v in values]
    df = pl.DataFrame(rows, schema=["area", "y"], orient="row").with_row_index("id")
    df = df.with_columns(x=pl.Series(np.random.default_rng(1).normal(size=df.height)))
    fit = UnitLevel(df).ebp(
        **KW,
        pop_data=df.drop("y"),
        predictor="eb",
        unit_id="id",
        transformation="none",
        n_mc=5,
        n_reps=0,
        indicators=indicators,
    )
    out = {}
    for p in fit.prediction:
        out.setdefault(p.indicator, {})[p.area] = p.pred
    return out


@pytest.fixture(scope="module")
def survey():
    rng = np.random.default_rng(3)
    area, x = np.repeat(np.arange(8), 30), rng.normal(size=240)
    y = np.exp(3 + 0.3 * x + (rng.normal(size=8) * 0.3)[area] + rng.normal(size=240) * 0.4)
    census = pl.DataFrame({"area": area, "x": x})
    return census.with_columns(y=pl.Series(y)).filter(np.arange(240) % 30 < 6), census


def _fit(survey, indicators, **kw):
    sample, census = survey
    options = dict(transformation="log", n_mc=5, n_reps=6) | kw
    return UnitLevel(sample).ebp(**KW, **options, pop_data=census, indicators=indicators)


def _table(fit):
    return fit.to_polars("predictions").sort("indicator", "area")


def test_each_value_of_a_tuple_gets_its_label():
    got = _observed(
        ["mean", Indicator.Custom(extremes, ["Lowest", "Highest"]), Indicator.FGT(4.0, 0)]
    )
    assert got == {
        "Mean": pytest.approx({"a": 2.5, "b": 5.0, "c": 8.0}),
        "Lowest": pytest.approx({"a": 1.0, "b": 1.0, "c": 6.0}),
        "Highest": pytest.approx({"a": 4.0, "b": 9.0, "c": 10.0}),
        "Poverty Headcount": pytest.approx({"a": 3 / 4, "b": 1 / 3, "c": 0.0}),
    }


@pytest.mark.parametrize(
    "fn, label",
    [
        (lambda y, mask, n: ((y < 4.0) * mask).sum(axis=1) / n, "Share"),
        (partial(share_below, cutoff=4.0), ["Share"]),
        (lambda y, mask, n: (share_below(y, mask, n, cutoff=4.0),), "Share"),
    ],
    ids=["lambda", "partial", "tuple of one"],
)
def test_a_label_names_a_function_that_returns_one_value(fn, label):
    got = _observed(Indicator.Custom(fn, label))
    assert got == {"Share": pytest.approx({"a": 3 / 4, "b": 1 / 3, "c": 0.0})}


@pytest.mark.parametrize("mse", ["bootstrap", "double_bootstrap"])
def test_a_tuple_gives_the_estimates_and_mses_of_separate_functions(survey, mse):
    together = _table(_fit(survey, Indicator.Custom(extremes, ["lowest", "highest"]), mse=mse))
    apart = _table(_fit(survey, [lowest, highest], mse=mse))
    assert (together["mse"] > 0).all()
    assert together["indicator"].to_list() == apart["indicator"].to_list()
    np.testing.assert_allclose(together["pred"], apart["pred"], rtol=1e-6)
    np.testing.assert_allclose(together["mse"], apart["mse"], rtol=1e-6)


def test_refit_takes_a_custom_indicator(survey):
    both = Indicator.Custom(extremes, ["lowest", "highest"])
    changed = _fit(survey, "mean").refit(indicators=both)
    assert _table(changed).equals(_table(_fit(survey, both)))


def test_the_values_of_a_tuple_share_their_computation():
    def quantiles(y, mask, n):
        p = jnp.nanquantile(jnp.where(mask > 0, y, jnp.nan), jnp.array([0.1, 0.5, 0.9]), axis=1)
        return p[0], p[1], p[2]

    def sorts(k):
        fns = tuple(select_value(quantiles, i) for i in range(k))
        run = jax.jit(lambda y, mask, n: eval_indicators(y, mask, n, (None,) * k, fns))
        args = jnp.ones((4, 50)), jnp.ones((4, 50)), jnp.full(4, 50.0)
        return run.lower(*args).compile().as_text().count(" sort(")

    assert sorts(3) == sorts(1) > 0


def test_the_same_function_reuses_the_compiled_simulation(survey):
    _fit(survey, Indicator.Custom(extremes, ["a", "b"]), n_reps=0)
    compiled = simulate_ebp_padded._cache_size()
    _fit(survey, Indicator.Custom(extremes, ["c", "d"]), n_reps=0)
    assert simulate_ebp_padded._cache_size() == compiled


def test_the_warning_on_nan_names_the_value_concerned(survey):
    def mean_and_nan(y, mask, n):
        return (y * mask).sum(axis=1) / n, jnp.full(n.shape, jnp.nan)

    with pytest.warns(ModelWarning, match="Non-finite") as rec:
        _fit(survey, Indicator.Custom(mean_and_nan, ["fine", "broken"]), n_reps=0)
    said = [str(w.message) for w in rec if "Non-finite" in str(w.message)]
    assert len(said) == 1 and "broken" in said[0] and "fine" not in said[0]


@pytest.mark.parametrize("label", ["low", ["low"], ["low", "mid", "high"]])
def test_a_number_of_labels_that_does_not_match_raises(survey, label):
    with pytest.raises(UsageError, match="one label per value") as err:
        _fit(survey, Indicator.Custom(extremes, label))
    assert "'extremes' returns 2 value(s)" in str(err.value)
    assert err.value.expected == "2 name(s)"


def test_a_tuple_without_labels_points_to_custom_indicator(survey):
    with pytest.raises(UsageError, match="wrong shape") as err:
        _fit(survey, ["mean", extremes])
    assert "Indicator.Custom(fn, label=[...])" in err.value.hint


def _stacked(y, mask, n):
    return jnp.stack(extremes(y, mask, n))


def _one_value_per_unit(y, mask, n):
    return lowest(y, mask, n), y * mask


def _list(y, mask, n):
    return list(extremes(y, mask, n))


@pytest.mark.parametrize("fn", [_stacked, _one_value_per_unit, _list])
def test_values_that_are_not_one_number_per_area_raise(survey, fn):
    with pytest.raises(UsageError, match="wrong shape") as err:
        _fit(survey, Indicator.Custom(fn, ["low", "high"]))
    assert "tuple of such arrays" in err.value.hint
    assert fn.__name__ in str(err.value)


def test_a_numpy_function_raises_the_error_of_custom_indicators(survey):
    def by_numpy(y, mask, n):
        return np.nanmin(y, axis=1), np.nanmax(y, axis=1)

    with pytest.raises(UsageError, match="not compatible with JAX"):
        _fit(survey, Indicator.Custom(by_numpy, ["low", "high"]))


@pytest.mark.parametrize(
    "indicators",
    [
        Indicator.Custom(extremes, ["low", "low"]),
        ["mean", Indicator.Custom(extremes, ["Mean", "high"])],
        [lowest, Indicator.Custom(extremes, ["lowest", "high"])],
    ],
    ids=["same label", "built-in", "function"],
)
def test_a_label_already_used_raises(survey, indicators):
    with pytest.raises(UsageError, match="must be unique"):
        _fit(survey, indicators)


@pytest.mark.parametrize("label", ["", [], [""], ["low", None], [1, 2]])
def test_labels_that_are_not_names_raise(label):
    with pytest.raises(UsageError, match="needs a label"):
        Indicator.Custom(extremes, label)


@pytest.mark.parametrize("fn", ["gini", None, Indicator.FGT(1.0)])
def test_something_that_is_not_a_function_raises(fn):
    with pytest.raises(UsageError, match="needs a function"):
        Indicator.Custom(fn, "low")
