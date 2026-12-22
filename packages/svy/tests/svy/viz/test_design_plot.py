"""Charts of a planned design: power, margins, allocations and selection."""

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import VizError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

POP = {"North": 52_000, "South": 31_000, "East": 9_000}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def curves(ax):
    """Each curve's points, in drawing order; a stratum has one."""
    return [ln.get_xydata() for ln in ax.lines if ln.get_linestyle() == "-"]


def markers(ax):
    return [tuple(ln.get_xydata()[0]) for ln in ax.lines if ln.get_linestyle() == "None"]


def dashed(ax):
    return [ln.get_ydata()[0] for ln in ax.lines if ln.get_linestyle() == "--"]


def labels(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


# ---- power ----------------------------------------------------------------------


def test_power_curve_follows_the_z_formula():
    norm = pytest.importorskip("scipy.stats").norm
    ax = svy.Power().test_mean(mu0=0, mu1=0.5, sigma=1, n=32).plot()
    ((x, y),) = markers(ax)
    assert (x, y) == (32, pytest.approx(0.8074304, abs=1e-7))
    (curve,) = curves(ax)
    shift, z = 0.5 * np.sqrt(curve[:, 0]), norm.ppf(0.975)
    np.testing.assert_allclose(
        curve[:, 1], norm.cdf(shift - z) + norm.cdf(-shift - z), rtol=0, atol=1e-9
    )
    assert curve[:, 1].max() >= 0.9
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Sample size", "Power")


def test_strata_are_colors_over_the_same_sizes():
    p = svy.Power().test_prop(p0=0.5, p1={"North": 0.6, "South": 0.55}, n=200)
    ax = p.plot()
    assert labels(ax) == ["North", "South"]
    assert [y for _, y in markers(ax)] == pytest.approx(list(p.power.values()))
    assert curves(ax)[0][-1, 0] == pytest.approx(curves(ax)[1][-1, 0])


@pytest.mark.parametrize(
    ("n", "kwargs", "x", "title"),
    [
        (100, {}, 100, "Sample size per group"),
        ((100, 150), {}, 250, "Sample size, both groups together"),
        (100, {"alloc_ratio": 2}, 300, "Sample size, both groups together"),
    ],
)
def test_two_groups_say_what_the_axis_counts(n, kwargs, x, title):
    p = svy.Power().compare_means(mu1=0, mu2=3, sigma1=10, n=n, **kwargs)
    ax = p.plot()
    assert markers(ax) == [(x, pytest.approx(p.power))]
    assert ax.get_xlabel() == title


def test_a_curve_stops_at_the_population():
    ax = svy.Power().test_mean(mu0=0, mu1=0.1, sigma=1, n=60, pop_size=100).plot()
    assert curves(ax)[0][:, 0].max() <= 100


def test_an_effect_on_the_null_side_still_draws():
    p = svy.Power().test_mean(mu0=0, mu1=-1, sigma=1, n=20, alternative="greater")
    assert curves(p.plot())[0][:, 1].max() <= 0.05


def test_detectable_difference_falls_with_the_square_root_of_n():
    p = svy.Power().mde_mean(mu0=0, sigma=10, n=100)
    ax = p.plot()
    assert markers(ax) == [(100, pytest.approx(p.effect))]
    (curve,) = curves(ax)
    np.testing.assert_allclose(curve[:, 1] * np.sqrt(curve[:, 0]), p.effect * 10, rtol=1e-6)
    assert ax.get_ylabel() == "Smallest detectable difference at 80% power"


def test_detectable_difference_starts_where_there_is_one():
    ax = svy.Power().mde_props(p1=0.9, n=200).plot()
    assert curves(ax)[0][0, 0] > 50
    assert "percentage points" in ax.get_ylabel()
    assert ax.yaxis.get_major_formatter()(0.05) == "5"


# ---- sample size ----------------------------------------------------------------


def test_margin_of_error_curve_is_the_wald_formula():
    ax = svy.SampleSize().estimate_prop(p=0.5, moe=0.05).plot()
    assert markers(ax) == [(385, 0.05)]
    (curve,) = curves(ax)
    needed = 1.959963984540054**2 * 0.25 / curve[:, 1] ** 2
    np.testing.assert_array_equal(curve[:, 0], np.ceil(needed))
    assert (np.diff(curve[:, 0]) > 0).all()


def test_margins_by_stratum_with_a_population():
    s = svy.SampleSize().estimate_mean(
        sigma={"a": 10, "b": 20}, moe=2, pop_size={"a": 90, "b": 900}
    )
    ax = s.plot()
    assert markers(ax) == [(n, 2) for n in s.n.values()]
    assert curves(ax)[0][:, 0].max() <= 90


def test_fleiss_margins_stay_in_its_range():
    ax = svy.SampleSize().estimate_prop(p=0.5, moe=0.05, method="fleiss").plot()
    assert len(curves(ax)[0]) > 5


@pytest.mark.parametrize(
    "size",
    [
        svy.SampleSize().test_mean(mu0=0, mu1=0.5, sigma=1, power=0.9),
        svy.SampleSize().test_prop(p0=0.5, p1=0.6, power=0.9),
        svy.SampleSize().compare_means(mu1=0, mu2=3, sigma1=10, power=0.9),
        svy.SampleSize().compare_props(p1=0.5, p2=0.6, power=0.9, resp_rate=0.8),
    ],
    ids=["test_mean", "test_prop", "compare_means", "compare_props"],
)
def test_the_chosen_size_reaches_the_target_power(size):
    ax = size.plot()
    ((n, power),) = markers(ax)
    assert n == (size.n if isinstance(size.n, int) else size.n[0])
    assert 0.9 <= power < 0.92
    assert dashed(ax) == [0.9]


# ---- allocation -----------------------------------------------------------------


def allocation(method="proportional", pop=POP, **kwargs):
    return svy.SampleSize().allocate(400, pop_size=pop, method=method, **kwargs)


def test_an_allocation_is_a_bar_per_stratum():
    ax = allocation().plot()
    assert [b.get_width() for b in ax.patches] == list(allocation().n.values())
    assert [t.get_text() for t in ax.get_yticklabels()] == list(POP)
    assert ax.get_legend() is None


def test_allocations_side_by_side():
    a, b = allocation(), allocation("equal")
    ax = svy.viz.allocations({"Proportional": a, "Equal": b})
    assert [[b.get_width() for b in c] for c in ax.containers] == [
        list(a.n.values()),
        list(b.n.values()),
    ]
    assert labels(ax) == ["Proportional", "Equal"]


def test_strata_keep_their_place_whatever_their_order():
    other = allocation(pop=dict(reversed(POP.items())))
    ax = svy.viz.allocations({"a": allocation(), "b": other})
    assert [b.get_width() for b in ax.containers[1]] == [other.n[s] for s in POP]


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ([1], "mapping of names"),
        ({"a": 3}, "mapping of names"),
        ({}, "No estimates"),
        ({"a": svy.SampleSize().estimate_prop(p=0.5, moe=0.1)}, "holds no allocation"),
        ({"a": allocation(), "b": allocation(pop={"North": 10_000})}, "different strata"),
        ({str(i): allocation() for i in range(9)}, "at most 8"),
    ],
)
def test_allocations_that_cannot_be_compared_raise(data, match):
    with pytest.raises((VizError, TypeError), match=match):
        svy.viz.allocations(data)


@pytest.mark.parametrize("empty", [svy.Power(), svy.SampleSize()], ids=["power", "size"])
def test_nothing_asked_yet_raises(empty):
    with pytest.raises(VizError, match="No estimates"):
        empty.plot()


def test_too_many_strata_raise():
    p = svy.Power().test_mean(mu0=0, mu1=0.5, sigma={i: 1 for i in range(9)}, n=30)
    with pytest.raises(VizError, match="at most 8"):
        p.plot()


def test_on_the_callers_axes():
    _, ax = plt.subplots()
    assert svy.SampleSize().estimate_prop(p=0.5, moe=0.05).plot(ax=ax) is ax


# ---- selection ------------------------------------------------------------------


def frame(**design):
    size = [10, 20, 30, 40, 400, 10, 20, 30, 40, 100]
    data = pl.DataFrame({"ea": range(10), "h": ["a"] * 5 + ["b"] * 5, "size": size})
    return svy.Sample(data, svy.Design(psu="ea", mos="size", **design))


def test_selection_probability_against_size():
    s = frame(stratum="h").sampling.pps_sys(n=2, certainty_threshold=0.9, rng=1)
    ax = s.viz.selection()
    dots = {ln.get_label(): ln.get_xydata() for ln in ax.lines if ln.get_linestyle() == "None"}
    assert dots["Taken with certainty"].tolist() == [[400, 1], [100, 1]]
    for x, y in dots["Selected by chance"]:
        assert y == pytest.approx(x / 100)
    assert ax.get_title(loc="left") == "4 units, 2 taken with certainty"
    assert ax.get_xlabel() == "Measure of size (size)"


def test_lines_join_a_stratum_but_not_chance_with_certainty():
    data = pl.DataFrame(
        {
            "h": ["a", "a", "a", "a", "b", "b"],
            "size": [30, 10, 90, 80, 20, 40],
            "p": [0.3, 0.1, 1.0, 1.0, 0.1, 0.2],
        }
    )
    ax = svy.Sample(data, svy.Design(stratum="h", mos="size", prob="p")).viz.selection()
    assert [c.tolist() for c in curves(ax)] == [
        [[10, 0.1], [30, 0.3]],
        [[80, 1.0], [90, 1.0]],
        [[20, 0.1], [40, 0.2]],
    ]


def test_unknown_sizes_are_counted():
    data = pl.DataFrame({"size": [10.0, None, 30.0], "p": [0.1, 0.2, 0.3]})
    ax = svy.Sample(data, svy.Design(mos="size", prob="p")).viz.selection()
    assert ax.get_title(loc="left") == "2 units, 1 without a size or probability"
    assert len(curves(ax)[0]) == 2


@pytest.mark.parametrize(
    ("design", "match"),
    [({}, "measure of size"), ({"mos": "size"}, "selection probability")],
)
def test_a_sample_without_a_selection_raises(design, match):
    data = pl.DataFrame({"size": [10, 20]})
    with pytest.raises(VizError, match=match) as e:
        svy.Sample(data, svy.Design(**design)).viz.selection()
    assert e.value.code == "PLOT_SELECTION_MISSING"
