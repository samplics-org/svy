"""title=, xlabel= and ylabel= across every svy chart function and method."""

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

import svy

from svy import viz
from svy.errors import VizError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

N = 600
POP = {"North": 52_000, "South": 31_000, "East": 9_000}


@pytest.fixture(autouse=True)
def cleanup():
    yield
    plt.close("all")
    svy.viz.set_options(width=None, colors=None)


@pytest.fixture(scope="module")
def env():
    rng = np.random.default_rng(20261231)
    wave = np.tile([1, 2, 3], N // 3)
    data = pl.DataFrame(
        {
            "id": np.repeat(np.arange(N // 3), 3),
            "wave": wave,
            "psu": np.repeat(np.arange(N // 3) // 5, 3),
            "w": rng.uniform(1, 3, N),
            "region": rng.integers(1, 4, N),
            "sex": rng.integers(1, 3, N),
            "y": rng.normal(30_000, 9_000, N),
            "works": rng.integers(0, 2, N),
            "obese": rng.random(N) < 0.3,
            "trust": rng.integers(1, 4, N),
            "size": rng.uniform(1, 50, N),
        }
    ).with_columns(prob=pl.col("size") / 100)
    data = data.filter((pl.col("wave") == 1) | (pl.col("id") % 4 != 0))
    s = svy.Sample(
        data,
        svy.Design(psu="psu", wgt="w", case_id="id", wave="wave", mos="size", prob="prob"),
    )
    trimmed = s.weighting.trim(upper=2.5, by="sex", wgt_name="cut")
    return {
        "data": data,
        "sample": s,
        "trimmed": trimmed,
        "mean_region": s.estimation.mean("y", by="region"),
        "mean_wave": s.estimation.mean("y", by="wave"),
        "mean_two": s.estimation.mean(["y", "size"], by="region"),
        "prop_trust": s.estimation.prop("trust"),
        "glm": s.glm.binary("works", x=["y", "size"]),
        "ordinal": s.glm.ordinal("trust", x=["y"]),
        "multinomial": s.glm.multinomial("trust", x=["y"]),
        "margins": s.glm.binary("works", x=["y"]).margins(at={"y": [20_000, 40_000]}),
        "margins_list": s.glm.binary("works", x=["y", "size"]).margins(),
        "table": s.categorical.tabulate("trust", "sex"),
        "ttest": s.categorical.ttest("y", group="sex"),
        "power": svy.Power().test_mean(mu0=0, mu1=0.5, sigma=1, n=32),
        "sample_size": svy.SampleSize().estimate_mean(sigma=10, moe=1),
        "alloc_a": svy.SampleSize().allocate(400, pop_size=POP, method="proportional"),
        "alloc_b": svy.SampleSize().allocate(400, pop_size=POP, method="equal"),
    }


# All 23 chart functions and methods (plus faceted / ResultList variants).
ALL_CHARTS = {
    "viz.estimates": lambda e, **kw: viz.estimates(e["mean_region"], **kw),
    "viz.estimates (faceted)": lambda e, **kw: viz.estimates(e["mean_two"], **kw),
    "viz.reliability": lambda e, **kw: viz.reliability(e["mean_region"], **kw),
    "viz.likert": lambda e, **kw: viz.likert(e["prop_trust"], **kw),
    "viz.trend": lambda e, **kw: viz.trend(e["mean_wave"], **kw),
    "viz.allocations": lambda e, **kw: viz.allocations(
        {"Prop": e["alloc_a"], "Equal": e["alloc_b"]}, **kw
    ),
    "Sample.viz.weights": lambda e, **kw: e["trimmed"].viz.weights(**kw),
    "Sample.viz.factors": lambda e, **kw: e["trimmed"].viz.factors(**kw),
    "Sample.viz.trimming": lambda e, **kw: e["trimmed"].viz.trimming(**kw),
    "Sample.viz.retention": lambda e, **kw: e["sample"].viz.retention(**kw),
    "Sample.viz.selection": lambda e, **kw: e["sample"].viz.selection(**kw),
    "Estimate.plot": lambda e, **kw: e["mean_region"].plot(**kw),
    "Estimate.reliability": lambda e, **kw: e["mean_region"].reliability(**kw),
    "Estimate.likert": lambda e, **kw: e["prop_trust"].likert(**kw),
    "Estimate.trend": lambda e, **kw: e["mean_wave"].trend(**kw),
    "ResultList.plot (estimates)": lambda e, **kw: e["mean_two"].plot(**kw),
    "ResultList.plot (margins)": lambda e, **kw: e["margins_list"].plot(**kw),
    "GLMFit.plot": lambda e, **kw: e["glm"].plot(**kw),
    "OrdinalFit.plot": lambda e, **kw: e["ordinal"].plot(**kw),
    "MultinomialFit.plot": lambda e, **kw: e["multinomial"].plot(**kw),
    "GLMMargins.plot": lambda e, **kw: e["margins"].plot(**kw),
    "Table.plot": lambda e, **kw: e["table"].plot(**kw),
    "TTest.plot": lambda e, **kw: e["ttest"].plot(**kw),
    "Power.plot": lambda e, **kw: e["power"].plot(**kw),
    "SampleSize.plot": lambda e, **kw: e["sample_size"].plot(**kw),
    "SampleSize.plot (allocation)": lambda e, **kw: e["alloc_a"].plot(**kw),
}


def chart_title(axes):
    fig = axes[0].figure
    if fig.get_suptitle():
        return fig.get_suptitle()
    return axes[0].get_title(loc="left") or axes[0].get_title()


def chart_xlabel(axes):
    fig = axes[0].figure
    return fig.get_supxlabel() or axes[-1].get_xlabel()


def chart_ylabel(axes):
    fig = axes[0].figure
    return fig.get_supylabel() or axes[0].get_ylabel()


@pytest.mark.parametrize("name", ALL_CHARTS)
def test_every_chart_sets_title_xlabel_and_ylabel(env, name):
    draw = ALL_CHARTS[name]
    default_axes = np.atleast_1d(draw(env))
    default_panel_titles = [a.get_title(loc="left") for a in default_axes]

    axes = np.atleast_1d(draw(env, title="Custom title", xlabel="Custom X", ylabel="Custom Y"))
    assert chart_title(axes) == "Custom title"
    assert chart_xlabel(axes) == "Custom X"
    assert chart_ylabel(axes) == "Custom Y"
    # Pre-existing panel titles and computed facts stay below the chart title.
    if any(default_panel_titles):
        assert [a.get_title(loc="left") for a in axes] == default_panel_titles
        assert axes[0].figure.get_suptitle() == "Custom title"


@pytest.mark.parametrize("name", ALL_CHARTS)
def test_empty_strings_remove_axis_titles_and_keep_panel_titles(env, name):
    draw = ALL_CHARTS[name]
    default_axes = np.atleast_1d(draw(env))
    default_panel_titles = [a.get_title(loc="left") for a in default_axes]

    axes = np.atleast_1d(draw(env, title="", xlabel="", ylabel=""))
    fig = axes[0].figure
    assert fig.get_suptitle() == ""
    assert fig.get_supxlabel() == ""
    assert fig.get_supylabel() == ""
    assert all(a.get_xlabel() == "" for a in axes)
    assert all(a.get_ylabel() == "" for a in axes)
    assert [a.get_title(loc="left") for a in axes] == default_panel_titles


def test_weights_ylabel_updates_every_stacked_panel(env):
    axes = env["trimmed"].viz.weights(xlabel="W", ylabel="Households")
    assert [a.get_ylabel() for a in axes] == ["Households"] * len(axes)
    assert axes[-1].get_xlabel() == "W"


def test_book_example_one_call_figure(env):
    naive = svy.Sample(env["data"]).estimation.prop("obese")
    design = env["sample"].estimation.prop("obese")
    ax = svy.viz.estimates(
        {"Naive": naive, "Design-based": design},
        level=True,
        xlabel="Adults with obesity",
    )
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Naive", "Design-based"]
    assert ax.get_xlabel() == "Adults with obesity"
    assert ax.get_ylabel() == ""
    assert ax.get_legend() is None


def test_title_on_callers_axes_does_not_clobber_sibling_subplots(env):
    fig, (ax1, ax2) = plt.subplots(1, 2)
    env["mean_region"].plot(ax=ax1, title="Panel A", xlabel="X1", ylabel="Y1")
    env["trimmed"].viz.factors(ax=ax2, title="Panel B", xlabel="X2", ylabel="Y2")
    assert fig.get_suptitle() == ""
    assert ax1.get_title(loc="left") == "Panel A"
    assert ax2.get_title(loc="left").startswith("Panel B\ncut (")
    assert (ax1.get_xlabel(), ax1.get_ylabel()) == ("X1", "Y1")
    assert (ax2.get_xlabel(), ax2.get_ylabel()) == ("X2", "Y2")


@pytest.mark.filterwarnings("error:constrained_layout")
def test_long_title_wraps_in_narrow_figure(env):
    svy.viz.set_options(width=5)
    long_title = "Comparison of design-based and naive estimates across regions"
    for drawn in (
        env["mean_region"].plot(title=long_title),
        env["mean_two"].plot(title=long_title),
    ):
        axes = np.atleast_1d(drawn)
        fig = axes[0].figure
        fig.draw_without_rendering()
        text = fig._suptitle if fig.get_suptitle() else axes[0]._left_title
        assert "\n" in text.get_text()
        assert text.get_window_extent().x1 <= fig.bbox.x1


@pytest.mark.parametrize("param", ["title", "xlabel", "ylabel"])
def test_non_string_labels_raise_invalid_type(env, param):
    with pytest.raises(VizError) as exc:
        env["mean_region"].plot(**{param: 123})
    assert isinstance(exc.value, TypeError)
    assert (exc.value.code, exc.value.param) == ("INVALID_TYPE", param)
    assert exc.value.where == "Estimate.plot"
