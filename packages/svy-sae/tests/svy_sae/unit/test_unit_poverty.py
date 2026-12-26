"""Poverty measures and their lines in `UnitLevel.ebp`."""

import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from svy.errors import UsageError
from svy_sae import Indicator, UnitLevel
from svy_sae.kernels.unit.ebp import simulate_ebp_padded


KW = dict(y="y", x="x", area="area", transformation="none", n_mc=5, n_reps=0, rng=1)

# With every unit sampled, the EB returns the indicators of the observed outcomes.
OBSERVED = {"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, 5.0, 9.0], "c": [6.0, 7.0, 8.0, 9.0, 10.0]}


@pytest.fixture(scope="module")
def observed():
    rows = [(a, v) for a, values in OBSERVED.items() for v in values]
    df = pl.DataFrame(rows, schema=["area", "y"], orient="row").with_row_index("id")
    return df.with_columns(x=pl.Series(np.random.default_rng(1).normal(size=df.height)))


def _observed_indicators(df, indicators):
    fit = UnitLevel(df).ebp(
        **KW, pop_data=df.drop("y"), predictor="eb", unit_id="id", indicators=indicators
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
    fit = UnitLevel(sample).ebp(
        **(KW | dict(transformation="log", n_reps=6, progress_bar=False) | kw),
        pop_data=census,
        indicators=indicators,
    )
    return fit, fit.to_polars("predictions").sort("indicator", "area")


def test_the_default_measures_match_hand_calculation(observed):
    got = _observed_indicators(observed, Indicator.FGT(4.0))
    # Shortfalls from a line of 4: a has 3/4, 2/4, 1/4 and 0; b has 3/4; c has none.
    assert got == {
        "Poverty Headcount": pytest.approx({"a": 3 / 4, "b": 1 / 3, "c": 0.0}),
        "Poverty Gap": pytest.approx({"a": 1.5 / 4, "b": 0.75 / 3, "c": 0.0}),
        "Poverty Severity": pytest.approx({"a": 0.875 / 4, "b": 0.5625 / 3, "c": 0.0}),
    }


@pytest.mark.parametrize(
    "alpha, name, a, b",
    [
        (0.5, "FGT(0.5)", (0.75**0.5 + 0.5**0.5 + 0.5) / 4, 0.75**0.5 / 3),
        (1.5, "FGT(1.5)", (0.75**1.5 + 0.5**1.5 + 0.125) / 4, 0.75**1.5 / 3),
        (3, "FGT(3)", (27 + 8 + 1) / 64 / 4, 27 / 64 / 3),
        (1e-50, "FGT(1e-50)", 3 / 4, 1 / 3),  # 0 in single precision: the headcount
    ],
)
def test_another_alpha_matches_hand_calculation(observed, alpha, name, a, b):
    got = _observed_indicators(observed, Indicator.FGT(4.0, alpha))
    assert got == {name: pytest.approx({"a": a, "b": b, "c": 0.0})}


def test_each_line_has_its_own_measures_in_one_fit(observed):
    extreme = Indicator.FGT(2.0, (1, 0), label=["Extreme gap", "Extreme poverty"])
    got = _observed_indicators(observed, ["mean", Indicator.FGT(8.5, 0), extreme])
    assert got == {
        "Mean": pytest.approx({"a": 2.5, "b": 5.0, "c": 8.0}),
        "Poverty Headcount": pytest.approx({"a": 1.0, "b": 2 / 3, "c": 3 / 5}),
        "Extreme gap": pytest.approx({"a": 0.5 / 4, "b": 0.5 / 3, "c": 0.0}),
        "Extreme poverty": pytest.approx({"a": 1 / 4, "b": 1 / 3, "c": 0.0}),
    }


def test_a_user_function_gets_the_outcomes_mask_and_sizes_only(observed):
    def spread(y, mask, n):
        top = jnp.max(jnp.where(mask > 0, y, -jnp.inf), axis=1)
        return (top - jnp.min(jnp.where(mask > 0, y, jnp.inf), axis=1)) / n

    got = _observed_indicators(observed, spread)
    assert got == {"spread": pytest.approx({"a": 3 / 4, "b": 8 / 3, "c": 4 / 5})}


def test_lines_in_one_fit_give_the_estimates_and_mses_of_separate_fits(survey):
    alpha = (0, 1, 1.5)
    low = Indicator.FGT(12.0, alpha, label=["low 0", "low 1", "low 1.5"])
    high = Indicator.FGT(25.0, alpha, label=["high 0", "high 1", "high 1.5"])
    _, both = _fit(survey, [low, high])
    assert (both["mse"] > 0).any()
    for poverty in (low, high):
        _, alone = _fit(survey, poverty)
        joint = both.filter(pl.col("indicator").is_in(poverty.label))
        assert joint["indicator"].n_unique() == 3
        assert joint["indicator"].to_list() == alone["indicator"].to_list()
        np.testing.assert_allclose(joint["pred"], alone["pred"], rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(joint["mse"], alone["mse"], rtol=1e-6, atol=1e-12)


def test_a_line_function_gets_the_sampled_outcomes(survey):
    sample, census = survey
    line = 0.6 * float(np.median(sample["y"].to_numpy()))
    # A dropped unit is not a sampled outcome.
    with_null = pl.concat([sample, sample.head(1).with_columns(x=pl.lit(None, pl.Float64), y=1e9)])
    _, relative = _fit(
        (with_null, census), Indicator.FGT(lambda y: 0.6 * np.median(y)), drop_nulls=True
    )
    _, fixed = _fit(survey, Indicator.FGT(line))
    np.testing.assert_allclose(relative["pred"], fixed["pred"], rtol=1e-12)
    np.testing.assert_allclose(relative["mse"], fixed["mse"], rtol=1e-12)


def test_refit_changes_the_line(survey):
    fit, _ = _fit(survey, Indicator.FGT(12.0))
    changed = fit.refit(indicators=Indicator.FGT(25.0)).to_polars("predictions")
    _, direct = _fit(survey, Indicator.FGT(25.0))
    assert changed.sort("indicator", "area").equals(direct)


@pytest.mark.parametrize("alpha", [(0, 1), 1.5])
def test_a_new_line_reuses_the_compiled_simulation(survey, alpha):
    _fit(survey, Indicator.FGT(12.0, alpha), n_reps=0)
    compiled = simulate_ebp_padded._cache_size()
    _fit(survey, Indicator.FGT(25.0, alpha), n_reps=0)
    assert simulate_ebp_padded._cache_size() == compiled


@pytest.mark.parametrize("alpha", [0, 0.0, [0], (0.0,), np.array([0]), np.float32(0)])
def test_alpha_takes_one_number_or_several(alpha):
    assert Indicator.FGT(2, alpha, label="poor") == Indicator.FGT(2.0, (0.0,), label=["poor"])


@pytest.mark.parametrize(
    "indicator, alpha",
    [("headcount", 0), ("fgt1", 1), ("poverty-gap", 1), (Indicator.POVERTY_SEVERITY, 2)],
)
def test_a_poverty_indicator_without_a_line_raises(survey, indicator, alpha):
    with pytest.raises(UsageError, match="need a line") as err:
        _fit(survey, ["mean", indicator])
    assert f"Indicator.FGT(line=..., alpha={alpha})" in err.value.hint


def test_fgt_without_its_arguments_raises(survey):
    with pytest.raises(UsageError, match="need a line") as err:
        _fit(survey, [Indicator.GINI, Indicator.FGT])
    assert "Indicator.FGT(line=...)" in err.value.hint


@pytest.mark.parametrize(
    "indicators",
    [
        [Indicator.FGT(1.0), Indicator.FGT(2.0)],
        [Indicator.FGT(1.0, 1, label="a"), Indicator.FGT(2.0, 1, label="a")],
        Indicator.FGT(1.0, [0, 0]),
        ["mean", Indicator.FGT(1.0, 0, label="Mean")],
        ["gini", Indicator.GINI],
        [lambda y, mask, n: n, lambda y, mask, n: 2 * n],
    ],
    ids=["no label", "same label", "same alpha", "label of another", "built-in", "functions"],
)
def test_indicators_with_the_same_name_raise(survey, indicators):
    with pytest.raises(UsageError, match="must be unique"):
        _fit(survey, indicators)


@pytest.mark.parametrize("line", [np.nan, np.inf, None, "income"])
@pytest.mark.parametrize("alpha", [0, 1])
def test_a_line_that_is_not_a_finite_number_raises(survey, line, alpha):
    with pytest.raises(UsageError, match="Invalid poverty line"):
        Indicator.FGT(line, alpha)
    with pytest.raises(UsageError, match="Invalid poverty line"):
        _fit(survey, Indicator.FGT(lambda y: line, alpha))


@pytest.mark.parametrize("line", [0, -3.0])
def test_only_the_headcount_takes_a_line_that_is_not_positive(line):
    assert Indicator.FGT(line, 0).line == line
    for alpha in (1, 0.5, (0, 2)):
        with pytest.raises(UsageError, match="Invalid poverty line"):
            Indicator.FGT(line, alpha)


@pytest.mark.parametrize("alpha", [-1, np.nan, np.inf, None, "gap", "1", [], [0, None], [0, -0.5]])
def test_an_alpha_that_is_not_a_number_from_0_up_raises(alpha):
    with pytest.raises(UsageError, match="Invalid alpha") as err:
        Indicator.FGT(1.0, alpha)
    assert "0 for the headcount, 1 for the gap, 2 for the severity" in str(err.value)


@pytest.mark.parametrize(
    "alpha, label",
    [((0, 1, 2), "poor"), (0, ["poor", "gap"]), ((0, 1), "ab"), (0, ""), (0, []), (0, [None])],
)
def test_labels_that_do_not_match_alpha_raise(alpha, label):
    with pytest.raises(UsageError, match="one label per alpha"):
        Indicator.FGT(1.0, alpha, label=label)


def test_ebp_requires_indicators_and_has_no_threshold(survey):
    sample, census = survey
    with pytest.raises(TypeError, match="indicators"):
        UnitLevel(sample).ebp(**KW, pop_data=census)
    with pytest.raises(TypeError, match="threshold"):
        UnitLevel(sample).ebp(**KW, pop_data=census, indicators="mean", threshold=1.0)
