"""Charts over waves: estimates as a line with a band, and who is still there."""

import datetime as dt

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import VizError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

YEARS = [2008, 2011, 2016, 2024]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(20261222)
    n = 1200
    year = np.sort(rng.choice(YEARS, n))
    data = pl.DataFrame(
        {
            "psu": np.arange(n) // 12,
            "w": rng.uniform(1, 3, n),
            "year": year,
            "day": [dt.date(int(y), 6, 1) for y in year],
            "round": [f"R{YEARS.index(y) + 1}" for y in year],
            "sex": rng.integers(1, 3, n),
            "urban": rng.integers(0, 2, n),
            "size": rng.integers(0, 2, n),
            "y": rng.normal(10, 2, n),
            "z": rng.normal(500, 20, n),
            "job": rng.integers(0, 2, n),
        }
    )
    s = svy.Sample(data, svy.Design(psu="psu", wgt="w"))
    s.meta.set_value_labels({"sex": {1: "Men", 2: "Women"}})
    return s


def lines(ax):
    return {ln.get_label(): ln.get_xydata() for ln in ax.lines}


def ticks(ax):
    return [t.get_text() for t in ax.get_xticklabels()]


def legend(fig, ax):
    return [t.get_text() for t in (ax.get_legend() or fig.legends[0]).get_texts()]


# ---- trend ----------------------------------------------------------------------


def test_a_line_through_the_estimates_over_their_intervals(sample):
    est = sample.estimation.mean("y", by="year")
    ax = est.trend()
    df = est.to_polars()
    (line,) = lines(ax).values()
    assert line.tolist() == [[y, e] for y, e in zip(YEARS, df["est"])]
    (band,) = ax.collections
    corners = {tuple(v) for v in band.get_paths()[0].vertices}
    assert set(zip(YEARS, df["lci"])) | set(zip(YEARS, df["uci"])) <= corners
    assert ticks(ax) == [str(y) for y in YEARS]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("year", "Mean of y (95% CI)")


def test_dates_keep_their_distances(sample):
    (line,) = lines(sample.estimation.mean("y", by="day").trend()).values()
    days = [dt.date(y, 6, 1).toordinal() for y in YEARS]
    assert np.diff(line[:, 0]).tolist() == np.diff(days).tolist()


def test_times_of_day_count():
    times = [dt.datetime(2020, 1, 1), dt.datetime(2020, 1, 1, 12), dt.datetime(2020, 1, 3)]
    df = pl.DataFrame({"t": times, "est": [1.0, 2, 3], "lci": [0.0, 1, 2], "uci": [2.0, 3, 4]})
    (line,) = lines(svy.viz.trend(df, "t")).values()
    assert np.diff(line[:, 0]).tolist() == [0.5, 1.5]


def test_named_rounds_are_evenly_spaced_in_order(sample):
    ax = sample.estimation.mean("y", by="round").trend()
    (line,) = lines(ax).values()
    assert line[:, 0].tolist() == [0, 1, 2, 3]
    assert ticks(ax) == ["R1", "R2", "R3", "R4"]


def test_a_second_domain_is_a_color_and_a_third_a_panel(sample):
    est = sample.estimation.mean("y", by=["year", "sex", "urban"])
    axes = est.trend()
    assert [a.get_title(loc="left") for a in axes] == ["urban: 0", "urban: 1"]
    assert legend(axes[0].figure, axes[0]) == ["Men", "Women"]
    df = est.to_polars().filter(pl.col("urban").cast(pl.String) == "1")
    men = df.filter(pl.col("sex").cast(pl.String).is_in(["1", "Men"])).sort("year")
    assert lines(axes[1])["Men"][:, 1].tolist() == men["est"].to_list()


def test_across_names_another_variable(sample):
    ax = sample.estimation.mean("y", by=["sex", "year"]).trend(across="year")
    assert ticks(ax) == [str(y) for y in YEARS]
    assert legend(ax.figure, ax) == ["Men", "Women"]


def test_the_first_domain_left_free_runs_across(sample):
    ax = sample.estimation.mean("y", by=["sex", "year"]).trend(group="sex")
    assert ax.get_xlabel() == "year"


def test_proportions_are_percentages(sample):
    ax = sample.estimation.prop("job", by="year").trend()
    assert len(lines(ax)) == 2
    assert ax.yaxis.get_major_formatter()(0.5) == "50%"


def test_several_outcomes_have_their_own_scale(sample):
    axes = svy.viz.trend(sample.estimation.mean(["y", "z"], by="year"))
    assert [a.get_title(loc="left") for a in axes] == ["y", "z"]
    assert axes[0].get_ylim()[1] < 20 < axes[1].get_ylim()[0]


def test_a_frame_in_any_order(sample):
    df = sample.estimation.mean("y", by="year").to_polars()
    (line,) = lines(svy.viz.trend(df.reverse(), "year")).values()
    assert line.tolist() == [[y, e] for y, e in zip(YEARS, df["est"])]


def test_one_wave_is_a_point(sample):
    s = sample.wrangling.filter_records(svy.col("year") == 2008)
    ax = s.estimation.mean("y", by="year").trend()
    (line,) = lines(ax).values()
    assert line.shape == (1, 2)
    assert ticks(ax) == ["2008"]


def test_names_that_would_collide_are_left_out():
    days = [dt.date(2020, 1, 1), dt.date(2020, 2, 1), dt.date(2024, 1, 1)]
    df = pl.DataFrame({"day": days, "est": [1.0, 2, 3], "lci": [0.0, 1, 2], "uci": [2.0, 3, 4]})
    ax = svy.viz.trend(df, "day")
    assert ticks(ax) == ["2020-01-01", "2024-01-01"]
    assert len(next(iter(lines(ax).values()))) == 3


@pytest.mark.parametrize(
    ("by", "kwargs", "match"),
    [
        (None, {}, "no variable a line could run across"),
        ("year", {"across": "wave"}, "across"),
        ("year", {"across": "year", "group": "year"}, "across= and group="),
        (["year", "sex", "urban", "size"], {}, "across=, facet= and group="),
    ],
)
def test_a_trend_that_cannot_be_drawn_raises(sample, by, kwargs, match):
    with pytest.raises(VizError, match=match):
        sample.estimation.mean("y", by=by).trend(**kwargs)


def test_trend_on_the_callers_axes(sample):
    _, ax = plt.subplots()
    assert sample.estimation.mean("y", by="year").trend(ax=ax) is ax


def test_trend_level_draws_one_category_of_a_proportion(sample):
    est = sample.estimation.prop("job", by="year")
    expected = est.to_polars().filter(pl.col("job") == 1).sort("year")["est"].to_list()
    for ax in (est.trend(level=1), svy.viz.trend(est, level=1)):
        (line,) = lines(ax).values()
        assert line[:, 1].tolist() == expected
        assert ax.get_legend() is None
        assert ax.get_ylabel() == "Proportion of job: 1 (95% CI)"

    by_sex = sample.estimation.prop("job", by=["year", "sex"])
    ax_sex = by_sex.trend(level=1)
    assert legend(ax_sex.figure, ax_sex) == ["Men", "Women"]
    men = (
        by_sex.to_polars()
        .filter((pl.col("job") == 1) & (pl.col("sex") == 1))
        .sort("year")["est"]
        .to_list()
    )
    assert lines(ax_sex)["Men"][:, 1].tolist() == men


def test_trend_level_errors(sample):
    with pytest.raises(VizError) as exc:
        sample.estimation.mean("y", by="year").trend(level=1)
    assert (exc.value.code, exc.value.param) == ("INVALID_VALUE", "level")

    with pytest.raises(VizError) as exc:
        sample.estimation.prop("job", by="year").trend(level=9)
    assert exc.value.code == "INVALID_CHOICE"

    with pytest.raises(VizError) as exc:
        sample.estimation.prop("job", by="year").trend(group="job", level=1)
    assert (exc.value.code, exc.value.param) == ("INVALID_VALUE", "group")


# ---- retention ------------------------------------------------------------------


def panel(rows, **design):
    data = pl.DataFrame(rows, schema=["id", "wave"], orient="row", infer_schema_length=None)
    return svy.Sample(data, svy.Design(**{"case_id": "id", "wave": "wave", **design}))


def test_retention_is_the_share_of_the_cases_that_joined():
    rows = [(i, 1) for i in range(4)] + [(i, 2) for i in range(3)] + [(0, 3), (3, 3)]
    ax = panel(rows).viz.retention()
    (line,) = lines(ax).values()
    assert line.tolist() == [[1, 1.0], [2, 0.75], [3, 0.5]]
    assert [t.get_text() for t in ax.texts] == ["4", "3", "2"]
    assert ticks(ax) == ["1", "2", "3"]
    assert ax.get_legend() is None


def test_cases_that_join_later_are_their_own_line():
    rows = [(1, 1), (2, 1), (1, 2), (3, 2), (4, 2), (3, 3), (4, 3)]
    ax = panel(rows).viz.retention()
    assert {k: v.tolist() for k, v in lines(ax).items()} == {
        "1 (2 cases)": [[1, 1.0], [2, 0.5], [3, 0.0]],
        "2 (2 cases)": [[2, 1.0], [3, 1.0]],
    }


def test_rows_order_does_not_matter():
    rows = [(1, 1), (2, 1), (1, 2), (3, 2), (3, 3)]
    one, other = (lines(panel(r).viz.retention()) for r in (rows, rows[::-1]))
    assert {k: v.tolist() for k, v in one.items()} == {k: v.tolist() for k, v in other.items()}


def test_labelled_waves_and_several_case_columns():
    data = pl.DataFrame({"hh": [1, 1, 1], "pn": [1, 2, 1], "wave": [1, 1, 2]})
    s = svy.Sample(data, svy.Design(case_id=("hh", "pn"), wave="wave"))
    s.meta.set_value_labels({"wave": {1: "Baseline", 2: "Endline"}})
    ax = s.viz.retention()
    assert ticks(ax) == ["Baseline", "Endline"]
    assert next(iter(lines(ax).values()))[:, 1].tolist() == [1, 0.5]


@pytest.mark.parametrize("missing", ["case_id", "wave"])
def test_retention_needs_a_panel(missing):
    with pytest.raises(VizError, match="which rows are one case") as e:
        panel([(1, 1)], **{missing: None}).viz.retention()
    assert e.value.code == "PLOT_PANEL_MISSING"


def test_too_many_starting_waves_raise():
    with pytest.raises(VizError, match="at most 8"):
        panel([(i, i) for i in range(9)]).viz.retention()
