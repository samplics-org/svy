"""Estimate.plot() and viz.estimates(): the axes hold the result's numbers, in the right place."""

import subprocess
import sys

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

import svy

from svy import viz
from svy.errors import EstimationError, VizError
from svy.viz._style import COLORS, MARKERS


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

N = 1200


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(20261222)
    region = rng.integers(1, 4, N)
    age = np.where(region == 1, rng.integers(2, 4, N), rng.integers(1, 4, N))
    data = pl.DataFrame(
        {
            "psu": np.arange(N) // 10,
            "w": rng.uniform(1, 3, N),
            "region": region,
            "sex": rng.integers(1, 3, N),
            "age": age,
            "town": rng.integers(0, 2, N),
            "many": rng.integers(1, 10, N),
            "income": rng.normal(50, 5, N) + 10 * region,
            "hours": rng.normal(38, 6, N),
            "works": rng.integers(0, 2, N),
            "trust": rng.integers(1, 4, N),
        }
    )
    s = svy.Sample(data, svy.Design(psu="psu", wgt="w"))
    s.meta.set_var_labels({"region": "Region", "income": "Monthly income", "works": "Employed"})
    s.meta.set_value_labels(
        {
            "region": {1: "North", 2: "South", 3: "East"},
            "sex": {1: "Men", 2: "Women"},
            "works": {0: "No", 1: "Yes"},
            "trust": {1: "Low", 2: "Middle", 3: "High"},
        }
    )
    return s


def dots(ax):
    """Each series' (x, y) dots."""
    return [np.column_stack(line.get_data()) for line in ax.lines]


def whiskers(ax):
    return np.array([[s[0, 0], s[1, 0]] for c in ax.collections for s in c.get_segments()])


def row_names(ax):
    return [t.get_text() for t in ax.get_yticklabels()]


def legend_names(legend):
    return [t.get_text() for t in legend.get_texts()]


# ---- the numbers drawn ------------------------------------------------------------


def test_dots_and_whiskers_are_the_estimates(sample):
    est = sample.estimation.mean("income", by="region")
    ax = est.plot()
    df = est.to_polars()
    (series,) = dots(ax)
    np.testing.assert_array_equal(series[:, 0], df["est"])
    np.testing.assert_array_equal(series[:, 1], [0, 1, 2])
    np.testing.assert_array_equal(whiskers(ax), df.select("lci", "uci").to_numpy())
    assert row_names(ax) == ["North", "South", "East"]
    assert ax.get_ylim() == (2.5, -0.5)


def test_axis_titles_name_the_estimate_and_its_interval(sample):
    ax = sample.estimation.mean("income", by="region", alpha=0.1).plot()
    assert ax.get_xlabel() == "Mean of Monthly income (90% CI)"
    assert ax.get_ylabel() == "Region"
    assert ax.get_legend() is None


def test_labels_off_shows_codes_and_names(sample):
    est = sample.estimation.mean("income", by="region").style(use_labels=False)
    ax = est.plot()
    assert row_names(ax) == ["1", "2", "3"]
    assert ax.get_xlabel() == "Mean of income (95% CI)"
    assert ax.get_ylabel() == "region"


def test_single_estimate_is_one_dot(sample):
    est = sample.estimation.mean("income")
    ax = est.plot()
    np.testing.assert_array_equal(dots(ax)[0], [[est.estimates[0].est, 0]])
    assert row_names(ax) == [""]


def test_estimate_without_an_interval_keeps_its_row():
    nan = float("nan")
    df = pl.DataFrame(
        {
            "g": ["a", "b", "c"],
            "est": [1.0, 2.0, nan],
            "lci": [0.5, nan, nan],
            "uci": [1.5, nan, nan],
        }
    )
    ax = viz.estimates(df)
    assert row_names(ax) == ["a", "b", "c"]
    np.testing.assert_array_equal(whiskers(ax), [[0.5, 1.5]])
    np.testing.assert_array_equal(dots(ax)[0][:, 0], [1.0, 2.0, nan])
    assert np.isfinite(ax.get_xlim()).all()


def test_all_missing_estimates_draw_an_empty_chart():
    ax = viz.estimates(
        pl.DataFrame({"g": ["a"], "est": [None], "lci": [None], "uci": [None]}).cast(
            {"est": pl.Float64, "lci": pl.Float64, "uci": pl.Float64}
        )
    )
    assert row_names(ax) == ["a"]
    assert whiskers(ax).size == 0


# ---- where each variable goes ------------------------------------------------------


def test_second_domain_is_the_color(sample):
    est = sample.estimation.mean("income", by=["region", "sex"])
    ax = est.plot()
    df = est.to_polars()
    assert row_names(ax) == ["North", "South", "East"]
    assert legend_names(ax.get_legend()) == ["Men", "Women"]
    assert ax.get_legend().get_title().get_text() == "sex"
    for code, series, line in zip((1, 2), dots(ax), ax.lines):
        np.testing.assert_array_equal(series[:, 0], df.filter(pl.col("sex") == code)["est"])
        assert line.get_markerfacecolor() == COLORS[code - 1]
        assert line.get_marker() == MARKERS[code - 1]
    men, women = dots(ax)
    assert (men[:, 1] < women[:, 1]).all()
    np.testing.assert_allclose((men[:, 1] + women[:, 1]) / 2, [0, 1, 2], atol=1e-12)


def test_third_domain_is_the_panels(sample):
    est = sample.estimation.mean("income", by=["region", "sex", "town"])
    axes = est.plot()
    assert [a.get_title(loc="left") for a in axes] == ["town: 0", "town: 1"]
    df = est.to_polars()
    for town, a in enumerate(axes):
        drawn = np.concatenate([s[:, 0] for s in dots(a)])
        expected = df.filter(pl.col("town") == town).sort("sex", "region")["est"]
        np.testing.assert_array_equal(drawn, expected)
    assert axes[0].get_xlim() == axes[1].get_xlim()
    (legend,) = axes[0].figure.legends
    assert legend_names(legend) == ["Men", "Women"]


def test_categories_are_the_rows_or_the_color_beside_a_domain(sample):
    alone = sample.estimation.prop("trust").plot()
    assert row_names(alone) == ["Low", "Middle", "High"]
    beside = sample.estimation.prop("trust", by="region").plot()
    assert row_names(beside) == ["North", "South", "East"]
    assert legend_names(beside.get_legend()) == ["Low", "Middle", "High"]


def test_several_outcomes_are_panels_on_their_own_scales(sample):
    ests = sample.estimation.mean(["income", "hours"], by="region")
    axes = viz.estimates(ests)
    assert [a.get_title(loc="left") for a in axes] == ["Monthly income", "hours"]
    for a, est in zip(axes, ests):
        np.testing.assert_array_equal(dots(a)[0][:, 0], est.to_polars()["est"])
    assert axes[0].get_xlim() != axes[1].get_xlim()


def test_each_proportion_panel_lists_its_own_categories(sample):
    axes = viz.estimates(sample.estimation.prop(["works", "trust"]))
    assert [a.get_title(loc="left") for a in axes] == ["Employed", "trust"]
    assert row_names(axes[0]) == ["No", "Yes"]
    assert row_names(axes[1]) == ["Low", "Middle", "High"]
    assert axes[0].get_xlim() == axes[1].get_xlim()


def test_each_proportion_panel_has_its_own_legend(sample):
    axes = viz.estimates(sample.estimation.prop(["works", "trust"], by="region"))
    assert [legend_names(a.get_legend()) for a in axes] == [
        ["No", "Yes"],
        ["Low", "Middle", "High"],
    ]


def test_quantiles_are_told_apart_by_probability(sample):
    ests = sample.estimation.quantile("income", p=[0.25, 0.75], by="region")
    ax = viz.estimates(ests)
    assert legend_names(ax.get_legend()) == ["0.25", "0.75"]
    assert ax.get_xlabel() == "Quantile of Monthly income (95% CI)"
    single = viz.estimates(ests[0])
    assert single.get_xlabel() == "Quantile 0.25 of Monthly income (95% CI)"


def test_correlation_pairs_are_the_rows(sample):
    ax = sample.estimation.corr(["income", "hours", "works"]).plot()
    assert row_names(ax) == [
        "Monthly income × hours",
        "Monthly income × Employed",
        "hours × Employed",
    ]


def test_ratio_names_both_variables(sample):
    ax = sample.estimation.ratio("income", x="hours").plot()
    assert ax.get_xlabel() == "Ratio of Monthly income / hours (95% CI)"


def test_the_caller_can_move_variables(sample):
    est = sample.estimation.mean("income", by=["region", "sex"])
    ax = est.plot(rows="sex")
    assert row_names(ax) == ["Men", "Women"]
    assert legend_names(ax.get_legend()) == ["North", "South", "East"]
    axes = est.plot(facet="region")
    assert [a.get_title(loc="left") for a in axes] == [
        "Region: North",
        "Region: South",
        "Region: East",
    ]
    assert row_names(axes[0]) == ["Men", "Women"]


def test_a_level_missing_from_the_first_domain_keeps_its_place(sample):
    est = sample.estimation.mean("income", by=["region", "age"])
    assert est.to_polars().filter(region=1)["age"].to_list() == [2, 3]
    assert legend_names(est.plot().get_legend()) == ["1", "2", "3"]


def test_a_setting_tells_two_results_apart(sample):
    ests = [sample.estimation.mean("income", by="region", alpha=a) for a in (0.05, 0.1)]
    ax = viz.estimates(ests, group="alpha")
    assert legend_names(ax.get_legend()) == ["0.05", "0.1"]
    assert ax.get_xlabel() == "Mean of Monthly income"


# ---- the axis ------------------------------------------------------------------------


def test_proportions_read_as_percents_within_0_and_100():
    df = pl.DataFrame(
        {"g": ["a", "b"], "est": [0.001, 0.999], "lci": [0.0, 0.99], "uci": [0.01, 1.0]}
    ).with_columns(param=pl.lit("Proportion"))
    ax = viz.estimates(df)
    assert ax.get_xlim() == (0, 1)
    assert ax.xaxis.get_major_formatter()(0.14) == "14%"


def test_small_means_do_not_read_as_percents():
    ax = viz.estimates(pl.DataFrame({"est": [0.2], "lci": [0.1], "uci": [0.3]}))
    assert ax.xaxis.get_major_formatter()(0.2) == "0.2"
    assert ax.xaxis.get_major_formatter()(12_500_000) == "12,500,000"
    assert ax.get_xlabel() == "Estimate"


# ---- a frame, the method and the function agree ------------------------------------------


@pytest.mark.parametrize("by", [None, "region", ["region", "sex"], ["region", "sex", "town"]])
def test_method_function_and_saved_frame_draw_the_same(sample, tmp_path, by):
    est = sample.estimation.mean("income", by=by)
    path = tmp_path / "est.parquet"
    est.to_polars().write_parquet(path)
    method, function, frame = (
        np.atleast_1d(a)
        for a in (est.plot(), viz.estimates(est), viz.estimates(pl.read_parquet(path)))
    )
    assert len(method) == len(function) == len(frame)
    for m, f, d in zip(method, function, frame):
        assert row_names(m) == row_names(f) == row_names(d)
        for a, b, c in zip(dots(m), dots(f), dots(d), strict=True):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(whiskers(m), whiskers(f))
        np.testing.assert_array_equal(whiskers(m), whiskers(d))


def test_saved_proportions_keep_their_categories(sample):
    ests = sample.estimation.prop(["works", "trust"], by="region")
    for a, b in zip(viz.estimates(ests), viz.estimates(ests.to_polars()), strict=True):
        assert legend_names(a.get_legend()) == legend_names(b.get_legend())
        np.testing.assert_array_equal(whiskers(a), whiskers(b))


# ---- the caller's axes ---------------------------------------------------------------------


def test_draws_on_the_axes_given(sample):
    fig, ax = plt.subplots()
    before = dict(plt.rcParams)
    assert sample.estimation.mean("income", by="region").plot(ax=ax) is ax
    assert len(ax.lines) == 1
    assert plt.get_fignums() == [fig.number]
    assert dict(plt.rcParams) == before


def test_new_figure_leaves_the_settings_alone(sample):
    before = dict(plt.rcParams)
    sample.estimation.mean("income").plot()
    assert dict(plt.rcParams) == before


def test_panels_go_on_the_axes_given(sample):
    est = sample.estimation.mean("income", by=["region", "sex"])
    _, axes = plt.subplots(2, 1)
    drawn = est.plot(facet="sex", ax=axes)
    assert list(drawn) == list(axes)
    assert [len(a.lines) for a in axes] == [1, 1]


@pytest.mark.parametrize("facet", [None, "sex"])
def test_wrong_number_of_axes_raises(sample, facet):
    est = sample.estimation.mean("income", by=["region", "sex"])
    _, axes = plt.subplots(1, 3)
    with pytest.raises(VizError, match="ax= holds 3 Axes") as exc:
        est.plot(facet=facet, ax=axes)
    assert exc.value.code == "INVALID_VALUE"


def test_ax_must_be_axes(sample):
    with pytest.raises(VizError) as exc:
        sample.estimation.mean("income").plot(ax="left")
    assert exc.value.code == "INVALID_TYPE"


# ---- what cannot be drawn --------------------------------------------------------------------


def test_a_fourth_variable_raises(sample):
    est = sample.estimation.mean("income", by=["region", "sex", "town", "works"])
    with pytest.raises(VizError, match="No place is left for 'works'") as exc:
        est.plot()
    assert exc.value.code == "PLOT_COLUMNS_UNASSIGNED"


def test_results_a_chart_cannot_tell_apart_raise(sample):
    ests = [sample.estimation.mean("income", by="region", alpha=a) for a in (0.05, 0.1)]
    with pytest.raises(VizError, match="they differ in 'alpha'") as exc:
        viz.estimates(ests)
    assert exc.value.code == "PLOT_ESTIMATES_OVERLAP"
    assert "group='alpha'" in exc.value.hint


def test_the_same_result_twice_raises(sample):
    est = sample.estimation.mean("income")
    with pytest.raises(VizError, match="no column tells them apart"):
        viz.estimates([est, est])


def test_results_by_different_domains_raise(sample):
    e = sample.estimation
    with pytest.raises(VizError, match="no level of 'region'") as exc:
        viz.estimates([e.mean("income", by="region"), e.mean("income", by="sex")])
    assert exc.value.code == "PLOT_LEVEL_MISSING"


def test_too_many_groups_raises(sample):
    est = sample.estimation.mean("income", by=["region", "many"])
    with pytest.raises(VizError, match="'many' has 9 levels") as exc:
        est.plot()
    assert exc.value.code == "PLOT_TOO_MANY_GROUPS"
    assert len(est.plot(rows="many").get_legend().get_texts()) == 3


@pytest.mark.parametrize("param", ["rows", "facet", "group"])
def test_unknown_variable_raises(sample, param):
    with pytest.raises(VizError) as exc:
        sample.estimation.mean("income", by="region").plot(**{param: "nope"})
    assert exc.value.code == "INVALID_CHOICE"
    assert exc.value.param == param


def test_one_variable_in_two_places_raises(sample):
    with pytest.raises(VizError, match="rows= and group= both name 'region'"):
        sample.estimation.mean("income", by="region").plot(rows="region", group="region")


def test_frame_without_an_interval_raises():
    with pytest.raises(VizError, match="Missing: 'lci', 'uci'") as exc:
        viz.estimates(pl.DataFrame({"est": [1.0]}))
    assert isinstance(exc.value, KeyError)


def test_text_estimates_raise():
    with pytest.raises(VizError) as exc:
        viz.estimates(pl.DataFrame({"est": ["1"], "lci": ["0"], "uci": ["2"]}))
    assert (exc.value.code, exc.value.param) == ("INVALID_TYPE", "est")


@pytest.mark.parametrize(
    "data", [[], pl.DataFrame(schema=dict.fromkeys(("est", "lci", "uci"), pl.Float64))]
)
def test_nothing_to_draw_raises(data):
    with pytest.raises(VizError) as exc:
        viz.estimates(data)
    assert exc.value.code == "EMPTY_ESTIMATES"


@pytest.mark.parametrize("data", [None, 3, "est", [1, 2], {"a": 1}])
def test_other_data_raises(data):
    with pytest.raises(VizError) as exc:
        viz.estimates(data)
    assert exc.value.code == "INVALID_TYPE"


def test_a_domain_named_like_a_result_column_raises(sample):
    renamed = sample.wrangling.rename_columns({"region": "se"})
    with pytest.raises(EstimationError) as exc:
        renamed.estimation.mean("income", by="se").plot()
    assert exc.value.code == "RESULT_COLUMN_CLASH"


@pytest.mark.parametrize("place", ["group", "facet"])
def test_levels_keep_their_order_when_a_setting_tells_results_apart(sample, place):
    mean = sample.estimation.mean("income", by="region")
    median = sample.estimation.median("income", by="region")
    axes = np.atleast_1d(svy.viz.estimates([mean, median], **{place: "param"}))
    assert row_names(axes[0]) == ["North", "South", "East"]


def test_a_list_from_one_call_draws_a_panel_per_outcome(sample):
    ests = sample.estimation.mean(["income", "hours"], by="region")
    axes = ests.plot()
    assert [ax.get_title(loc="left") for ax in axes] == ["Monthly income", "hours"]
    assert row_names(axes[0]) == ["North", "South", "East"]
    for ax, est in zip(axes, ests, strict=True):
        df = est.to_polars()
        np.testing.assert_array_equal(dots(ax)[0][:, 0], df["est"])
        np.testing.assert_array_equal(whiskers(ax), df.select("lci", "uci").to_numpy())


def test_a_list_takes_the_layout_options(sample):
    ests = sample.estimation.mean(["income", "hours"], by=["region", "sex"])
    axes = ests.plot(rows="sex", group="region")
    assert row_names(axes[0]) == ["Men", "Women"]
    assert legend_names(axes[0].figure.legends[0]) == ["North", "South", "East"]
    _, given = plt.subplots(1, 2)
    assert list(ests.plot(ax=given)) == list(given)


def test_a_list_reports_its_own_name(sample):
    ests = sample.estimation.mean(["income", "hours"], by="region")
    with pytest.raises(VizError) as exc:
        ests.plot(rows="nope")
    assert exc.value.where == "ResultList.plot"


# ---- matplotlib stays optional ------------------------------------------------------------------


def _python(code):
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_importing_svy_and_viz_does_not_load_matplotlib():
    assert (
        _python("import sys, svy; svy.viz.estimates; print('matplotlib' in sys.modules)")
        == "False"
    )


def test_without_matplotlib_the_error_names_the_extra():
    code = (
        "import sys; sys.modules['matplotlib'] = None; sys.modules['matplotlib.pyplot'] = None\n"
        "import warnings; warnings.simplefilter('ignore')\n"
        "import polars as pl, svy\n"
        "try: svy.viz.estimates(pl.DataFrame({'est': [1.0], 'lci': [0.0], 'uci': [2.0]}))\n"
        "except ImportError as e: print(type(e).__mro__[1].__name__, e.code, 'svy[viz]' in e.hint)"
    )
    assert _python(code) == "VizError VIZ_UNAVAILABLE True"
