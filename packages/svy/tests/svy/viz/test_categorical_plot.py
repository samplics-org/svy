"""plot() on tables and t-tests: the cells, the means and the difference."""

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

import svy

from svy.categorical import Table
from svy.errors import VizError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

N = 900


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(20261222)
    sex = rng.integers(1, 3, N)
    data = pl.DataFrame(
        {
            "psu": np.arange(N) // 15,
            "w": rng.uniform(1, 3, N),
            "region": rng.integers(1, 4, N),
            "urban": rng.integers(0, 2, N),
            "sex": sex,
            "edu": rng.integers(1, 4, N),
            "inc": rng.normal(50, 9, N) + 3 * (sex == 1),
            "inc2": rng.normal(52, 9, N),
        }
    )
    s = svy.Sample(data, svy.Design(psu="psu", wgt="w"))
    s.meta.set_var_labels({"sex": "Sex", "edu": "Education", "region": "Region"})
    s.meta.set_value_labels(
        {
            "sex": {1: "Men", 2: "Women"},
            "region": {1: "North", 2: "South", 3: "East"},
            "edu": {1: "Primary", 2: "Secondary", 3: "Higher"},
        }
    )
    return s


def dots(ax):
    """Every dot as (label, estimate, height), and every interval as (low, high, height)."""
    points = [
        (ln.get_label(), x, y)
        for ln in ax.lines
        if ln.get_linestyle() == "None"
        for x, y in zip(*ln.get_data())
    ]
    whiskers = [
        (seg[0][0], seg[1][0], seg[0][1]) for c in ax.collections for seg in c.get_segments()
    ]
    return points, whiskers


def rows(ax):
    return [t.get_text() for t in ax.get_yticklabels()]


def reference(ax):
    return [ln.get_xdata()[0] for ln in ax.lines if ln.get_linestyle() == "--"]


def legend(fig, ax):
    box = ax.get_legend() or fig.legends[0]
    return [t.get_text() for t in box.get_texts()]


# ---- tables ---------------------------------------------------------------------


def test_one_way_draws_each_level_with_its_interval(sample):
    t = sample.categorical.tabulate("edu")
    ax = t.plot()
    points, whiskers = dots(ax)
    df = t.to_polars()
    assert [p[1] for p in points] == df["est"].to_list()
    assert [w[:2] for w in whiskers] == list(zip(df["lci"], df["uci"]))
    assert rows(ax) == ["Primary", "Secondary", "Higher"]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Proportion (95% CI)", "Education")


def test_two_way_draws_columns_as_colors(sample):
    t = sample.categorical.tabulate("edu", "sex")
    ax = t.plot()
    df = t.to_polars()
    for label in ("Men", "Women"):
        mine = [p[1] for p in dots(ax)[0] if p[0] == label]
        assert mine == df.filter(pl.col("sex_label") == label)["est"].to_list()
    assert rows(ax) == ["Primary", "Secondary", "Higher"]
    assert legend(ax.figure, ax) == ["Men", "Women"]


@pytest.mark.parametrize(
    ("share_of", "title", "first_rows"),
    [
        ("total", "Share of the total (95% CI)", ["Primary", "Secondary", "Higher"]),
        ("row", "Share within Education (95% CI)", ["Primary", "Secondary", "Higher"]),
        ("col", "Share within Sex (95% CI)", ["Men", "Women"]),
    ],
)
def test_shares_that_sum_to_one_share_a_row(sample, share_of, title, first_rows):
    ax = sample.categorical.tabulate("edu", "sex", share_of=share_of).plot()
    assert ax.get_xlabel() == title
    assert rows(ax) == first_rows
    if share_of != "total":
        by_row = {}
        for _, x, y in dots(ax)[0]:
            by_row[round(y)] = by_row.get(round(y), 0) + x
        assert list(by_row.values()) == pytest.approx([1] * len(first_rows))


def test_percent_and_proportion_read_the_same(sample):
    axes = [
        sample.categorical.tabulate("edu", units=units).plot()
        for units in ("percent", "proportion")
    ]
    np.testing.assert_allclose(*[[p[1] for p in dots(a)[0]] for a in axes], rtol=1e-12)
    assert axes[0].xaxis.get_major_formatter()(0.25) == "25%"


def test_counts_are_not_percentages(sample):
    t = sample.categorical.tabulate("edu", units="count")
    ax = t.plot()
    assert [p[1] for p in dots(ax)[0]] == t.to_polars()["est"].to_list()
    assert ax.get_xlabel() == "Estimated count (95% CI)"
    assert ax.xaxis.get_major_formatter()(1500) == "1,500"


def test_table_variables_move(sample):
    t = sample.categorical.tabulate("edu", "sex")
    axes = t.plot(facet="sex")
    assert [a.get_title(loc="left") for a in axes] == ["Sex: Men", "Sex: Women"]
    swapped = t.plot(rows="sex", group="edu")
    assert rows(swapped) == ["Men", "Women"]


def test_the_confidence_level_is_the_tables(sample):
    ax = sample.categorical.tabulate("edu", alpha=0.1).plot()
    assert ax.get_xlabel() == "Proportion (90% CI)"


def test_codes_instead_of_labels(sample):
    t = sample.categorical.tabulate("edu").style(use_labels=False)
    ax = t.plot()
    assert rows(ax) == ["1", "2", "3"]
    assert ax.get_ylabel() == "edu"


def test_a_level_with_no_uncertainty_is_drawn(sample):
    s = sample.wrangling.mutate({"one": svy.lit(1)})
    ((_, x, _),) = dots(s.categorical.tabulate("one").plot())[0]
    assert x == 1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"rows": "region"}, "region"),
        ({"rows": "edu", "facet": "edu"}, "goes in one place"),
        ({"facet": "sex", "ax": "one"}, "2 panel"),
    ],
)
def test_a_table_chart_that_cannot_be_drawn_raises(sample, kwargs, match):
    if "ax" in kwargs:
        kwargs = {**kwargs, "ax": plt.subplots()[1]}
    with pytest.raises(VizError, match=match):
        sample.categorical.tabulate("edu", "sex").plot(**kwargs)


def test_an_empty_table_raises():
    with pytest.raises(VizError):
        Table(row="edu").plot()


# ---- t-tests --------------------------------------------------------------------


def test_two_groups_draw_means_beside_their_difference(sample):
    t = sample.categorical.ttest("inc", group="sex")
    means, diff = t.plot()
    est, test = t.to_polars("estimates"), t.to_polars()
    points, whiskers = dots(means)
    assert [p[1] for p in points] == est["est"].to_list()
    assert [w[:2] for w in whiskers] == list(zip(est["lci"], est["uci"]))
    (point,), (whisker,) = dots(diff)
    assert point[1] == test["est"][0] == pytest.approx(est["est"][1] - est["est"][0])
    assert whisker[:2] == (test["lci"][0], test["uci"][0])
    assert rows(means) == ["Men", "Women"]
    assert rows(diff) == ["Women - Men"]
    assert (reference(means), reference(diff)) == ([], [0])


def test_domains_are_rows_and_groups_colors(sample):
    t = sample.categorical.ttest("inc", group="sex", by="region")
    means, diff = t.plot()
    est, test = t.to_polars("estimates"), t.to_polars()
    for label in ("Men", "Women"):
        mine = [p[1] for p in dots(means)[0] if p[0] == label]
        assert mine == est.filter(pl.col("sex_label") == label)["est"].to_list()
    assert [p[1:] for p in dots(diff)[0]] == list(zip(test["est"], [0, 1, 2]))
    assert rows(means) == ["North", "South", "East"]
    assert legend(means.figure, means) == ["Men", "Women", "Women - Men"]


def test_several_by_variables_name_one_row(sample):
    means, _ = sample.categorical.ttest("inc", group="sex", by=["region", "urban"]).plot()
    assert rows(means)[:3] == ["North, 0", "North, 1", "South, 0"]
    assert len(rows(means)) == 6


def test_one_sample_draws_the_mean_against_the_null(sample):
    t = sample.categorical.ttest("inc", mean_h0=50)
    ax = t.plot()
    ((_, x, _),), ((lo, hi, _),) = dots(ax)
    assert (x, lo, hi) == t.to_polars("estimates").select("est", "lci", "uci").row(0)
    assert reference(ax) == [50]
    assert ax.get_xlabel() == "Mean of inc (95% CI)"


def test_a_pair_draws_its_mean_difference(sample):
    t = sample.categorical.ttest("inc", y_pair="inc2", by="region")
    ax = t.plot()
    assert [p[1] for p in dots(ax)[0]] == t.to_polars("estimates")["est"].to_list()
    assert ax.get_xlabel() == "Mean of inc - inc2 (95% CI)"
    assert reference(ax) == [0]
    assert rows(ax) == ["North", "South", "East"]


def test_ttest_codes_instead_of_labels(sample):
    t = sample.categorical.ttest("inc", group="sex").style(use_labels=False)
    means, diff = t.plot()
    assert rows(means) == ["1", "2"]
    assert rows(diff) == ["2 - 1"]


def test_ttest_on_the_callers_axes(sample):
    _, given = plt.subplots(1, 2)
    axes = sample.categorical.ttest("inc", group="sex").plot(ax=given)
    assert list(axes) == list(given)
    _, one = plt.subplots()
    assert sample.categorical.ttest("inc").plot(ax=one) is one


def test_two_groups_need_two_axes(sample):
    with pytest.raises(VizError, match="2 panel"):
        sample.categorical.ttest("inc", group="sex").plot(ax=plt.subplots()[1])
