"""Poverty measures and their lines in `UnitLevel.ebp`."""

import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from svy.errors import UsageError
from svy_sae import Indicator, Poverty, UnitLevel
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


def test_measures_match_hand_calculation(observed):
    got = _observed_indicators(observed, Poverty(4.0, ["headcount", "gap", "severity"]))
    # Shortfalls from a line of 4: a has 3/4, 2/4, 1/4 and 0; b has 3/4; c has none.
    assert got == {
        "Poverty Headcount": pytest.approx({"a": 3 / 4, "b": 1 / 3, "c": 0.0}),
        "Poverty Gap": pytest.approx({"a": 1.5 / 4, "b": 0.75 / 3, "c": 0.0}),
        "Poverty Severity": pytest.approx({"a": 0.875 / 4, "b": 0.5625 / 3, "c": 0.0}),
    }


def test_each_line_has_its_own_measures_in_one_fit(observed):
    got = _observed_indicators(
        observed,
        ["mean", Poverty(8.5, "headcount"), Poverty(2.0, ("gap", "headcount"), label="extreme")],
    )
    assert got == {
        "Mean": pytest.approx({"a": 2.5, "b": 5.0, "c": 8.0}),
        "Poverty Headcount": pytest.approx({"a": 1.0, "b": 2 / 3, "c": 3 / 5}),
        "Poverty Gap (extreme)": pytest.approx({"a": 0.5 / 4, "b": 0.5 / 3, "c": 0.0}),
        "Poverty Headcount (extreme)": pytest.approx({"a": 1 / 4, "b": 1 / 3, "c": 0.0}),
    }


def test_a_user_function_gets_the_outcomes_mask_and_sizes_only(observed):
    def spread(y, mask, n):
        top = jnp.max(jnp.where(mask > 0, y, -jnp.inf), axis=1)
        return (top - jnp.min(jnp.where(mask > 0, y, jnp.inf), axis=1)) / n

    got = _observed_indicators(observed, spread)
    assert got == {"spread": pytest.approx({"a": 3 / 4, "b": 8 / 3, "c": 4 / 5})}


def test_lines_in_one_fit_give_the_estimates_and_mses_of_separate_fits(survey):
    lines = {"low": 12.0, "high": 25.0}
    _, both = _fit(survey, [Poverty(v, label=k) for k, v in lines.items()])
    assert (both["mse"] > 0).any()
    for label, line in lines.items():
        _, alone = _fit(survey, Poverty(line, label=label))
        joint = both.filter(pl.col("indicator").str.ends_with(f"({label})"))
        assert joint["indicator"].to_list() == alone["indicator"].to_list()
        np.testing.assert_allclose(joint["pred"], alone["pred"], rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(joint["mse"], alone["mse"], rtol=1e-6, atol=1e-12)


def test_a_line_function_gets_the_sampled_outcomes(survey):
    sample, census = survey
    line = 0.6 * float(np.median(sample["y"].to_numpy()))
    # A dropped unit is not a sampled outcome.
    with_null = pl.concat([sample, sample.head(1).with_columns(x=pl.lit(None, pl.Float64), y=1e9)])
    _, relative = _fit((with_null, census), Poverty(lambda y: 0.6 * np.median(y)), drop_nulls=True)
    _, fixed = _fit(survey, Poverty(line))
    np.testing.assert_allclose(relative["pred"], fixed["pred"], rtol=1e-12)
    np.testing.assert_allclose(relative["mse"], fixed["mse"], rtol=1e-12)


def test_refit_changes_the_line(survey):
    fit, _ = _fit(survey, Poverty(12.0))
    changed = fit.refit(indicators=Poverty(25.0)).to_polars("predictions")
    _, direct = _fit(survey, Poverty(25.0))
    assert changed.sort("indicator", "area").equals(direct)


def test_a_new_line_reuses_the_compiled_simulation(survey):
    _fit(survey, Poverty(12.0), n_reps=0)
    compiled = simulate_ebp_padded._cache_size()
    _fit(survey, Poverty(25.0), n_reps=0)
    assert simulate_ebp_padded._cache_size() == compiled


@pytest.mark.parametrize("measure", ["Headcount", "fgt0", Indicator.POVERTY_HEADCOUNT])
def test_measures_take_the_spellings_of_the_indicators(measure):
    assert Poverty(2, measure) == Poverty(2.0, ("headcount",))


@pytest.mark.parametrize("indicator", ["headcount", "fgt1", Indicator.POVERTY_SEVERITY])
def test_a_poverty_indicator_without_a_line_raises(survey, indicator):
    with pytest.raises(UsageError, match="need a line") as err:
        _fit(survey, ["mean", indicator])
    assert "Poverty(line=..., measures=" in err.value.hint


@pytest.mark.parametrize(
    "indicators",
    [
        [Poverty(1.0), Poverty(2.0)],
        [Poverty(1.0, "gap", label="a"), Poverty(2.0, "gap", label="a")],
        ["gini", Indicator.GINI],
        [lambda y, mask, n: n, lambda y, mask, n: 2 * n],
    ],
    ids=["no label", "same label", "built-in", "functions"],
)
def test_indicators_with_the_same_name_raise(survey, indicators):
    with pytest.raises(UsageError, match="must be unique"):
        _fit(survey, indicators)


@pytest.mark.parametrize("line", [np.nan, np.inf, None, "income"])
@pytest.mark.parametrize("measure", ["headcount", "gap"])
def test_a_line_that_is_not_a_finite_number_raises(survey, line, measure):
    with pytest.raises(UsageError, match="Invalid poverty line"):
        Poverty(line, measure)
    with pytest.raises(UsageError, match="Invalid poverty line"):
        _fit(survey, Poverty(lambda y: line, measure))


@pytest.mark.parametrize("line", [0, -3.0])
def test_only_the_headcount_takes_a_line_that_is_not_positive(line):
    assert Poverty(line, "headcount").line == line
    for measures in ("gap", ("headcount", "severity")):
        with pytest.raises(UsageError, match="Invalid poverty line"):
            Poverty(line, measures)


def test_unknown_or_missing_measures_raise():
    with pytest.raises(ValueError, match="'gini' is not recognised.*headcount"):
        Poverty(1.0, "gini")
    with pytest.raises(UsageError, match="needs a measure"):
        Poverty(1.0, [])


def test_ebp_requires_indicators_and_has_no_threshold(survey):
    sample, census = survey
    with pytest.raises(TypeError, match="indicators"):
        UnitLevel(sample).ebp(**KW, pop_data=census)
    with pytest.raises(TypeError, match="threshold"):
        UnitLevel(sample).ebp(**KW, pop_data=census, indicators="mean", threshold=1.0)
