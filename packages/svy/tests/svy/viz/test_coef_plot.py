"""plot() on the glm fits: the coefficients of the fit, against the line of no effect."""

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

import svy

from svy import Cat
from svy.errors import ModelError, VizError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

N = 1500
X = [Cat("region"), Cat("sex"), "age"]
TERMS = ["region_South", "region_East", "sex_Women", "age"]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(20261222)
    region, sex = rng.integers(1, 4, N), rng.integers(1, 3, N)
    data = pl.DataFrame(
        {
            "psu": np.arange(N) // 10,
            "w": rng.uniform(1, 3, N),
            "region": region,
            "sex": sex,
            "age": rng.normal(40, 12, N),
            "works": (rng.uniform(size=N) < 0.3 + 0.1 * region).astype(int),
            "income": rng.normal(30000, 5000, N) + 3000 * region,
            "visits": rng.poisson(1.5, N),
            "trust": rng.integers(1, 4, N),
            "mode": rng.integers(1, 4, N),
            "sure": np.where(region == 3, 1, rng.integers(0, 2, N)),
        }
    )
    s = svy.Sample(data, svy.Design(psu="psu", wgt="w"))
    s.meta.set_value_labels(
        {
            "region": {1: "North", 2: "South", 3: "East"},
            "sex": {1: "Men", 2: "Women"},
            "mode": {1: "Car", 2: "Bus", 3: "Walk"},
        }
    )
    return s


@pytest.fixture(scope="module")
def binary(sample):
    return sample.glm.binary("works", x=X)


def dots(ax):
    """Each series' (x, y) dots, without the line of no effect."""
    return [np.column_stack(ln.get_data()) for ln in ax.lines if ln.get_linestyle() == "None"]


def whiskers(ax):
    return np.array([[s[0, 0], s[1, 0]] for c in ax.collections for s in c.get_segments()])


def no_effect(ax):
    (line,) = [ln for ln in ax.lines if ln.get_linestyle() == "--"]
    (x,) = set(line.get_xdata())
    return x


def row_names(ax):
    return [t.get_text() for t in ax.get_yticklabels()]


def legend_names(legend):
    return [t.get_text() for t in legend.get_texts()]


# ---- one equation ---------------------------------------------------------------


def test_draws_the_coefficients_without_the_intercept(binary):
    ax = binary.plot()
    df = binary.to_polars().filter(pl.col("term") != "_intercept_")
    (series,) = dots(ax)
    np.testing.assert_array_equal(series[:, 0], df["est"])
    np.testing.assert_array_equal(series[:, 1], range(4))
    np.testing.assert_array_equal(whiskers(ax), df.select("lci", "uci").to_numpy())
    assert row_names(ax) == TERMS
    assert no_effect(ax) == 0
    assert ax.get_xscale() == "linear"
    assert ax.get_xlabel() == "Coefficient for works (95% CI)"
    assert ax.get_ylabel() == ""


def test_intercept_on_request(binary):
    ax = binary.plot(intercept=True)
    assert row_names(ax) == ["_intercept_", *TERMS]
    assert dots(ax)[0][0, 0] == binary.coefs[0].est


def test_ratios_go_on_a_log_axis(binary):
    ax = binary.plot(exponentiate=True)
    raw = binary.to_polars().filter(pl.col("term") != "_intercept_")
    np.testing.assert_allclose(dots(ax)[0][:, 0], np.exp(raw["est"]), rtol=1e-14)
    np.testing.assert_allclose(whiskers(ax), np.exp(raw.select("lci", "uci")), rtol=1e-14)
    assert ax.get_xscale() == "log"
    assert no_effect(ax) == 1
    assert ax.get_xlabel() == "Odds ratio for works (95% CI)"


def test_plot_follows_style_unless_told(binary):
    styled = binary.style(exponentiate=True)
    assert styled.plot().get_xscale() == "log"
    assert styled.plot(exponentiate=False).get_xscale() == "linear"


@pytest.mark.parametrize(
    ("fit", "name"),
    [
        (lambda g: g.count("visits", x=X), "Rate ratio"),
        (lambda g: g.binary("works", x=[Cat("sex")], link="log"), "Risk ratio"),
        (lambda g: g.binary("works", x=X, link="cloglog"), "Hazard ratio"),
        (lambda g: g.ordinal("trust", x=X), "Odds ratio"),
    ],
)
def test_axis_says_which_ratio(sample, fit, name):
    ax = fit(sample.glm).plot(exponentiate=True)
    assert ax.get_xlabel().startswith(f"{name} for ")


def test_alpha_is_the_fits(sample):
    ax = sample.glm.continuous("income", x=X, alpha=0.1).plot()
    assert ax.get_xlabel() == "Coefficient for income (90% CI)"


@pytest.mark.parametrize("fit", ["continuous", "ordinal"])
def test_exponentiate_without_a_ratio_raises(sample, fit):
    f = (
        sample.glm.continuous("income", x=X)
        if fit == "continuous"
        else sample.glm.ordinal("trust", x=X, link="probit")
    )
    with pytest.raises(ModelError) as exc:
        f.plot(exponentiate=True)
    assert exc.value.code == "EXPONENTIATE_NOT_RATIO"


def test_ordinal_draws_slopes_not_cut_points(sample):
    fit = sample.glm.ordinal("trust", x=X)
    ax = fit.plot()
    assert row_names(ax) == TERMS
    np.testing.assert_array_equal(dots(ax)[0][:, 0], [c.est for c in fit.coefs])


@pytest.mark.parametrize("slope", [0.0, 0.5, 2.0, 5.0])
def test_ratio_axis_has_readable_ticks(slope):
    rng = np.random.default_rng(7)
    x = rng.normal(size=N)
    y = rng.uniform(size=N) < 1 / (1 + np.exp(-slope * x))
    data = pl.DataFrame({"w": np.ones(N), "x": x, "y": y.astype(int)})
    ax = svy.Sample(data, svy.Design(wgt="w")).glm.binary("y", x=["x"]).plot(exponentiate=True)
    low, high = ax.get_xlim()
    ticks = [t for t in ax.xaxis.get_ticklocs() if low <= t <= high]
    assert 3 <= len(ticks) <= 9
    assert np.isclose(ticks, 1).any()


# ---- a separated coefficient ---------------------------------------------------------


@pytest.mark.filterwarnings(r"ignore:\[GLM_SEPARATION\]:svy.SvyWarning")
@pytest.mark.parametrize("exponentiate", [False, True])
def test_separated_coefficient_keeps_its_row_and_not_its_value(sample, exponentiate):
    fit = sample.glm.binary("sure", x=X)
    east = [c for c in fit.coefs if c.term == "region_3"][0]
    assert east.est > 10 and np.isnan(east.lci)
    ax = fit.plot(exponentiate=exponentiate)
    assert row_names(ax) == TERMS
    assert np.isnan(dots(ax)[0][:, 0]).tolist() == [False, True, False, False]
    assert len(whiskers(ax)) == 3
    assert [(t.get_text(), t.get_position()[1]) for t in ax.texts] == [("no interval", 1)]
    assert ax.get_xlim()[1] < 10


# ---- one equation per outcome ----------------------------------------------------------


@pytest.fixture(scope="module")
def multinomial(sample):
    return sample.glm.multinomial("mode", x=X)


def test_outcomes_are_the_colors(multinomial):
    ax = multinomial.plot()
    df = multinomial.to_polars().filter(pl.col("term") != "_intercept_")
    assert row_names(ax) == TERMS
    assert legend_names(ax.get_legend()) == ["Bus", "Walk"]
    assert ax.get_legend().get_title().get_text() == "mode"
    for code, series in zip((2, 3), dots(ax), strict=True):
        np.testing.assert_array_equal(series[:, 0], df.filter(pl.col("outcome") == code)["est"])
    assert ax.get_xlabel() == "Coefficient for mode, against Car (95% CI)"


def test_outcomes_as_panels(multinomial):
    axes = multinomial.plot(facet="outcome", exponentiate=True)
    assert [a.get_title(loc="left") for a in axes] == ["mode: Bus", "mode: Walk"]
    df = multinomial.to_polars(exponentiate=True).filter(pl.col("term") != "_intercept_")
    for code, a in zip((2, 3), axes, strict=True):
        np.testing.assert_array_equal(
            dots(a)[0][:, 0], df.filter(pl.col("outcome") == code)["rrr"]
        )
        assert no_effect(a) == 1
    assert axes[0].get_xlim() == axes[1].get_xlim()
    assert axes[0].figure.get_supxlabel() == "Relative-risk ratio for mode, against Car (95% CI)"


def test_terms_as_the_colors(multinomial):
    ax = multinomial.plot(rows="outcome", group="term")
    assert row_names(ax) == ["Bus", "Walk"]
    assert legend_names(ax.get_legend()) == TERMS


def test_multinomial_intercepts_on_request(multinomial):
    assert row_names(multinomial.plot(intercept=True)) == ["_intercept_", *TERMS]


# ---- axes and errors ----------------------------------------------------------------------


@pytest.mark.parametrize("fit", ["binary", "multinomial"])
def test_draws_on_the_axes_given(request, fit):
    _, ax = plt.subplots()
    assert request.getfixturevalue(fit).plot(ax=ax) is ax
    assert len(plt.get_fignums()) == 1


def test_model_without_predictors_raises(sample):
    fit = sample.glm.binary("works")
    with pytest.raises(VizError, match="no predictors") as exc:
        fit.plot()
    assert exc.value.code == "EMPTY_ESTIMATES"
    assert row_names(fit.plot(intercept=True)) == ["_intercept_"]


def test_ordinal_without_predictors_raises(sample):
    with pytest.raises(VizError) as exc:
        sample.glm.ordinal("trust").plot()
    assert exc.value.code == "EMPTY_ESTIMATES"


def test_unknown_column_raises(multinomial):
    with pytest.raises(VizError) as exc:
        multinomial.plot(facet="region")
    assert exc.value.code == "INVALID_CHOICE"
