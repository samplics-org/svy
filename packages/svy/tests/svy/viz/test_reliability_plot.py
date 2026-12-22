"""reliability(): each estimate's CV against its size, under the caller's cut-offs."""

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import VizError
from svy.viz._style import COLORS


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

N = 1200


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(20261224)
    region = rng.integers(1, 4, N)
    data = pl.DataFrame(
        {
            "psu": np.arange(N) // 10,
            "w": rng.uniform(1, 3, N),
            "region": region,
            "sex": rng.integers(1, 3, N),
            "income": rng.normal(50, 20, N) + 10 * region,
            "loss": -rng.normal(50, 20, N),
            "works": rng.integers(0, 2, N),
        }
    )
    s = svy.Sample(data, svy.Design(psu="psu", wgt="w"))
    s.meta.set_var_labels({"income": "Monthly income"})
    s.meta.set_value_labels(
        {"region": {1: "North", 2: "South", 3: "East"}, "sex": {1: "Men", 2: "Women"}}
    )
    return s


def frame(est, cv, **columns):
    names = [f"d{i}" for i in range(len(est))]
    return pl.DataFrame({"est": est, "cv": cv, **(columns or {"area": names})})


def dots(ax, marker=None):
    return np.vstack(
        [
            np.column_stack(ln.get_data())
            for ln in ax.lines
            if ln.get_linestyle() == "None" and marker in (None, ln.get_marker())
        ]
    )


def cutoff_lines(ax):
    return [ln.get_ydata()[0] for ln in ax.lines if ln.get_linestyle() == "--"]


def texts(ax):
    return [t.get_text() for t in ax.texts]


# ---- the dots -------------------------------------------------------------------


def test_draws_each_cv_against_its_estimate(sample):
    est = sample.estimation.mean("income", by="region")
    ax = est.reliability()
    np.testing.assert_array_equal(dots(ax), est.to_polars().select("est", "cv").to_numpy())
    assert ax.get_xlabel() == "Mean of Monthly income"
    assert ax.get_ylabel() == "Coefficient of variation (CV)"
    assert sorted(texts(ax)) == ["East", "North", "South"]


def test_a_negative_estimate_shows_the_size_of_its_cv(sample):
    est = sample.estimation.mean("loss")
    ((x, y),) = dots(est.reliability())
    point = est.to_polars()
    assert x == point["est"][0] < 0
    assert y == -point["cv"][0] > 0


def test_the_function_draws_the_same(sample):
    est = sample.estimation.mean("income", by="region")
    drawn = [dots(f) for f in (est.reliability(), svy.viz.reliability(est))]
    np.testing.assert_array_equal(*drawn)
    np.testing.assert_array_equal(drawn[0], dots(svy.viz.reliability(est.to_polars())))


def test_proportions_read_as_percents(sample):
    ax = sample.estimation.prop("works", by="region").reliability()
    ax.figure.canvas.draw()
    assert all(t.get_text().endswith("%") for t in ax.get_xticklabels())


def test_several_outcomes_have_their_own_panels(sample):
    axes = svy.viz.reliability(sample.estimation.mean(["income", "loss"], by="region"))
    assert [a.get_title(loc="left") for a in axes] == ["Monthly income", "loss"]
    assert axes[0].get_ylim() == axes[1].get_ylim()
    assert axes[0].get_xlim() != axes[1].get_xlim()


def test_different_parameters_have_their_own_panels(sample):
    e = sample.estimation
    axes = svy.viz.reliability([e.mean("income", by="region"), e.total("income", by="region")])
    assert len(axes) == 2


def test_group_colors_and_leaves_the_names(sample):
    ax = sample.estimation.mean("income", by=["region", "sex"]).reliability(group="sex")
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Men", "Women"]
    series = [ln for ln in ax.lines if ln.get_linestyle() == "None"]
    assert [ln.get_markerfacecolor() for ln in series] == list(COLORS[:2])
    assert set(texts(ax)) <= {"North", "South", "East"}


# ---- the cut-offs ---------------------------------------------------------------


def test_no_cutoffs_unless_given(sample):
    ax = sample.estimation.mean("income", by="region").reliability()
    assert cutoff_lines(ax) == []
    assert len(ax.patches) == 0


@pytest.mark.parametrize(
    ("given", "names"),
    [
        (
            {"caution": 0.166, "suppress": 0.333},
            ["Use with caution\nabove 16.6%", "Suppress\nabove 33.3%"],
        ),
        ({"suppress": 0.3}, ["Suppress\nabove 30%"]),
        ({"caution": 0.25}, ["Use with caution\nabove 25%"]),
    ],
)
def test_cutoffs_are_the_callers(given, names):
    ax = svy.viz.reliability(frame([1.0, 2.0], [0.05, 0.4]), **given)
    assert cutoff_lines(ax) == list(given.values())
    assert [t for t in texts(ax) if "above" in t] == names
    bands = [(p.get_y(), p.get_y() + p.get_height()) for p in ax.patches]
    assert [low for low, _ in bands] == list(given.values())
    assert bands[-1][1] == pytest.approx(ax.get_ylim()[1])


def test_the_cutoffs_show_when_every_cv_is_small():
    ax = svy.viz.reliability(frame([1.0], [0.01]), caution=0.15, suppress=0.3)
    assert ax.get_ylim()[1] > 0.3


# ---- estimates a CV says little about -------------------------------------------


def test_a_cv_above_100_percent_is_at_the_top_with_its_value():
    ax = svy.viz.reliability(frame([5.0, 0.001], [0.1, 1394.36]))
    np.testing.assert_array_equal(dots(ax, "o"), [[5.0, 0.1]])
    ((x, y),) = dots(ax, "^")
    assert x == 0.001
    assert 1 < y < ax.get_ylim()[1] < 1.1
    assert "d1: CV 139,436.0%" in texts(ax)


def test_exactly_100_percent_is_on_the_axis():
    ax = svy.viz.reliability(frame([5.0], [1.0]))
    np.testing.assert_array_equal(dots(ax), [[5.0, 1.0]])


def test_a_zero_estimate_is_at_the_top():
    ax = svy.viz.reliability(frame([5.0, 0.0], [0.1, np.inf]))
    assert dots(ax, "^")[0, 0] == 0
    assert "d1: no CV, estimate is 0" in texts(ax)


@pytest.mark.parametrize("lost", [None, float("nan")])
def test_a_lost_estimate_is_counted(lost):
    ax = svy.viz.reliability(frame([5.0, lost], [0.1, lost]))
    assert "1 without a CV" in texts(ax)
    assert np.isfinite(ax.get_xlim()).all() and np.isfinite(ax.get_ylim()).all()


def test_every_estimate_lost():
    ax = svy.viz.reliability(frame([None, None], [None, None]).cast({"est": float, "cv": float}))
    assert texts(ax) == ["2 without a CV"]


def test_a_cv_of_zero():
    ax = svy.viz.reliability(frame([5.0], [0.0]))
    np.testing.assert_array_equal(dots(ax), [[5.0, 0.0]])


# ---- names ----------------------------------------------------------------------


def test_past_20_only_those_over_a_cutoff_are_named():
    est, cv = np.arange(21.0), np.full(21, 0.05)
    cv[[3, 17]] = 0.2, 0.4
    ax = svy.viz.reliability(frame(est, cv), caution=0.15, suppress=0.3)
    assert [t for t in texts(ax) if "above" not in t] == ["d17", "d3"]


def test_names_do_not_overlap():
    rng = np.random.default_rng(1)
    ax = svy.viz.reliability(frame(rng.normal(5, 0.1, 20), rng.uniform(0.1, 0.12, 20)))
    boxes = [t.get_window_extent() for t in ax.texts]
    assert 0 < len(boxes) < 20
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[:i])


# ---- errors ---------------------------------------------------------------------


@pytest.mark.parametrize("param", ["caution", "suppress"])
@pytest.mark.parametrize("value", [0, 1, -0.1, float("nan")])
def test_a_cutoff_out_of_range(param, value):
    with pytest.raises(VizError, match="as a fraction, between 0 and 1") as exc:
        svy.viz.reliability(frame([1.0], [0.1]), **{param: value})
    assert (exc.value.param, exc.value.code) == (param, "INVALID_VALUE")


def test_a_percentage_says_what_to_pass():
    with pytest.raises(VizError) as exc:
        svy.viz.reliability(frame([1.0], [0.1]), suppress=16.6)
    assert exc.value.hint == "For 16.6%, pass 0.166."


@pytest.mark.parametrize("value", ["0.3", True])
def test_a_cutoff_that_is_no_number(value):
    with pytest.raises(VizError) as exc:
        svy.viz.reliability(frame([1.0], [0.1]), suppress=value)
    assert exc.value.code == "INVALID_TYPE"


@pytest.mark.parametrize("caution", [0.3, 0.4])
def test_cutoffs_in_the_wrong_order(caution):
    with pytest.raises(VizError, match=r"must be below suppress= \(0.3\)"):
        svy.viz.reliability(frame([1.0], [0.1]), caution=caution, suppress=0.3)


def test_a_frame_without_cvs():
    with pytest.raises(VizError, match="cv"):
        svy.viz.reliability(pl.DataFrame({"est": [1.0], "area": ["a"]}))


def test_unknown_variable(sample):
    with pytest.raises(VizError, match="'group' must be one of") as exc:
        sample.estimation.mean("income", by="region").reliability(group="nope")
    assert exc.value.where == "Estimate.reliability"


def test_too_many_colors():
    areas = frame(np.arange(9.0), np.full(9, 0.1))
    with pytest.raises(VizError, match="9 levels"):
        svy.viz.reliability(areas, group="area")


def test_a_list_points_to_the_function(sample):
    with pytest.raises(AttributeError, match=r"svy\.viz\.reliability"):
        sample.estimation.mean(["income", "loss"]).reliability()


def test_draws_on_the_given_axes(sample):
    _, ax = plt.subplots()
    assert sample.estimation.mean("income", by="region").reliability(ax=ax) is ax
    assert len(dots(ax)) == 3
