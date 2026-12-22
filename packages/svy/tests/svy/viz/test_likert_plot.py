"""likert(): the shares of a question stacked around the center of its scale."""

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
AGREE = {1: "Strongly disagree", 2: "Disagree", 3: "Neither", 4: "Agree", 5: "Strongly agree"}
WORDS = ["low", "middle", "high", "top"]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(20261225)
    region = rng.integers(1, 4, N)
    q1 = rng.integers(1, 6, N)
    words = rng.choice(WORDS[:3], N)
    data = pl.DataFrame(
        {
            "psu": np.arange(N) // 10,
            "region": region,
            "sex": rng.integers(1, 3, N),
            "town": rng.integers(1, 3, N),
            "q1": q1,
            "q2": rng.integers(1, 6, N),
            "even": rng.integers(1, 5, N),
            "no_low": rng.integers(2, 6, N),
            "no_mid": rng.choice([1, 2, 4, 5], N),
            "dk": rng.choice([1, 2, 3, 4, 5, 9], N),
            "yes": rng.integers(0, 2, N).astype(bool),
            "text": words,
            "long": rng.integers(0, 12, N),
        }
    ).with_columns(ranked=pl.col("text").cast(pl.Enum(WORDS)))
    s = svy.Sample(data, svy.Design(psu="psu"))
    s.meta.set_var_labels({"q1": "Easy to reach", "q2": "Short waits"})
    labels = dict.fromkeys(["q1", "q2", "no_low", "no_mid"], AGREE)
    s.meta.set_value_labels(
        {
            **labels,
            "dk": AGREE | {9: "Don't know"},
            "even": {1: "Never", 2: "Rarely", 3: "Sometimes", 4: "Often"},
            "region": {1: "North", 2: "South", 3: "East"},
            "sex": {1: "Men", 2: "Women"},
        }
    )
    return s


def frame(shares, q="q"):
    return pl.DataFrame({"y_var": q, q: list(shares), "est": list(shares.values())})


def parts(ax):
    """Per category: its (left, right) on each bar, top bar first."""
    return {
        c.get_label(): [(b.get_x(), b.get_x() + b.get_width()) for b in c] for c in ax.containers
    }


def colors(ax):
    return {c.get_label(): c[0].get_facecolor()[:3] for c in ax.containers}


def row_names(ax):
    return [t.get_text() for t in ax.get_yticklabels()]


def center(ax):
    return ax.get_xlabel().removeprefix("Share of answers, centered ")


# ---- where the bars lie ---------------------------------------------------------


def test_the_middle_category_straddles_the_center():
    ax = svy.viz.likert(frame({1: 0.1, 2: 0.2, 3: 0.4, 4: 0.25, 5: 0.05}))
    expected = {"1": (-0.5, -0.4), "2": (-0.4, -0.2), "3": (-0.2, 0.2), "4": (0.2, 0.45)}
    expected["5"] = (0.45, 0.5)
    for name, ((left, right),) in parts(ax).items():
        assert (left, right) == pytest.approx(expected[name])
    assert center(ax) == "on 3"


def test_an_even_scale_splits_in_half():
    ax = svy.viz.likert(frame({1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4}))
    drawn = parts(ax)
    assert drawn["2"][0] == pytest.approx((-0.2, 0))
    assert drawn["3"][0] == pytest.approx((0, 0.3))
    assert center(ax) == "between 2 and 3"


@pytest.mark.parametrize("neutral", [2, "Disagree"])
def test_neutral_by_code_or_label(sample, neutral):
    ax = sample.estimation.prop("q1").likert(neutral=neutral)
    ((left, right),) = parts(ax)["Disagree"]
    assert left == pytest.approx(-right)
    assert center(ax) == "on Disagree"


@pytest.mark.parametrize(("neutral", "edge"), [(1, 0), (3, -1)])
def test_neutral_at_an_end_of_the_scale(neutral, edge):
    drawn = parts(svy.viz.likert(frame({1: 0.2, 2: 0.3, 3: 0.5}), neutral=neutral))
    ends = [drawn["1"][0][0], drawn["3"][0][1]]
    assert abs(ends[edge]) == pytest.approx({1: 0.1, 3: 0.25}[neutral])


def test_the_shares_are_the_estimates(sample):
    est = sample.estimation.prop("q1", by="region")
    ax = est.likert()
    drawn = parts(ax)
    for name, shares in est.to_polars().group_by("q1_label", maintain_order=True):
        widths = [right - left for left, right in drawn[name[0]]]
        np.testing.assert_allclose(widths, shares["est"], rtol=1e-12)
    assert row_names(ax) == ["North", "South", "East"]
    assert list(drawn) == list(AGREE.values())
    assert ax.get_legend().get_title().get_text() == "Easy to reach"


def test_ticks_count_from_the_center_both_ways():
    ax = svy.viz.likert(frame({1: 0.5, 2: 0.5}))
    ax.figure.canvas.draw()
    names = [t.get_text() for t in ax.get_xticklabels()]
    assert "0%" in names and not any(n.startswith(("-", "−")) for n in names)


def test_each_side_has_its_color_fading_to_a_gray_center(sample):
    from matplotlib.colors import to_rgb

    drawn = colors(sample.estimation.prop("q1").likert())
    assert drawn["Strongly disagree"] == pytest.approx(to_rgb(COLORS[1]))
    assert drawn["Strongly agree"] == pytest.approx(to_rgb(COLORS[0]))
    assert sum(drawn["Disagree"]) > sum(drawn["Strongly disagree"])
    assert sum(drawn["Agree"]) > sum(drawn["Strongly agree"])


def test_a_share_is_written_only_where_it_fits():
    ax = svy.viz.likert(frame({1: 0.005, 2: 0.495, 3: 0.5}))
    assert [t.get_text() for t in ax.texts] == ["50%", "50%"]


# ---- several questions and domains ----------------------------------------------


def test_questions_are_rows(sample):
    ax = svy.viz.likert(sample.estimation.prop(["q1", "q2"]))
    assert row_names(ax) == ["Easy to reach", "Short waits"]
    assert list(parts(ax)) == list(AGREE.values())


def test_questions_by_domain_are_rows_and_panels(sample):
    axes = svy.viz.likert(sample.estimation.prop(["q1", "q2"], by="sex"))
    assert [a.get_title(loc="left") for a in axes] == ["sex: Men", "sex: Women"]
    assert row_names(axes[0]) == ["Easy to reach", "Short waits"]
    assert len({a.get_xlim() for a in axes}) == 1


def test_facet_and_rows_move_the_domains(sample):
    axes = sample.estimation.prop("q1", by=["region", "sex"]).likert(facet="region")
    assert [a.get_title(loc="left") for a in axes][0] == "region: North"
    assert row_names(axes[0]) == ["Men", "Women"]


def test_a_question_missing_a_category_keeps_the_shared_scale(sample):
    ax = svy.viz.likert(sample.estimation.prop(["no_mid", "q1"]))
    assert list(parts(ax)) == list(AGREE.values())
    first, _ = parts(ax)["Neither"]
    assert first == pytest.approx((0, 0))


# ---- the center when a category is unused ---------------------------------------


def test_an_unused_enum_category_can_move_the_center(sample):
    with pytest.raises(VizError, match=r"no answer is 'top'"):
        sample.estimation.prop("ranked").likert()
    ax = sample.estimation.prop("ranked").likert(neutral=None)
    assert list(parts(ax)) == ["low", "middle", "high"]
    assert center(ax) == "between middle and high"


def test_an_unused_label_that_moves_the_center_raises(sample):
    with pytest.raises(VizError, match=r"no answer is 1 \(Strongly disagree\)") as exc:
        sample.estimation.prop("no_low").likert()
    assert "neutral=" in exc.value.hint
    assert center(sample.estimation.prop("no_low").likert(neutral=3)) == "on Neither"


def test_an_unused_label_that_leaves_the_center_draws(sample):
    ax = sample.estimation.prop("no_mid").likert()
    assert center(ax) == "on Neither"
    assert parts(ax)["Disagree"][0][1] == pytest.approx(0)


def test_the_axis_shows_when_dont_know_moved_the_center(sample):
    assert center(sample.estimation.prop("dk").likert()) == "between Neither and Agree"
    assert center(sample.estimation.prop("dk").likert(neutral=3)) == "on Neither"


def test_answers_left_out_with_where_do_not_count(sample):
    est = sample.estimation.prop("dk", where=pl.col("dk") != 9)
    with pytest.raises(VizError, match=r"no answer is 9 \(Don't know\)"):
        est.likert()
    ax = est.likert(neutral=3)
    assert list(parts(ax)) == list(AGREE.values())
    assert center(ax) == "on Neither"


def test_a_category_called_middle_is_neutral_only_if_named(sample):
    assert center(sample.estimation.prop("ranked").likert(neutral="middle")) == "on middle"


def test_no_neutral_on_an_odd_scale_raises(sample):
    with pytest.raises(VizError, match="5 categories, so no center lies between two") as exc:
        sample.estimation.prop("q1").likert(neutral=None)
    assert exc.value.hint == "Name the neutral one, e.g. neutral=3."


def test_true_and_false(sample):
    assert center(sample.estimation.prop("yes").likert()) == "between false and true"


# ---- lost estimates, errors -----------------------------------------------------


def test_a_lost_estimate_keeps_its_row():
    lost = pl.DataFrame(
        {
            "y_var": "q",
            "area": ["a", "a", "b", "b"],
            "q": [1, 2] * 2,
            "est": [0.4, 0.6, None, None],
        }
    )
    ax = svy.viz.likert(lost)
    assert row_names(ax) == ["a", "b"]
    assert " no estimate" in [t.get_text() for t in ax.texts]
    assert np.isfinite(ax.get_xlim()).all()


def test_text_answers_have_no_order(sample):
    with pytest.raises(VizError, match="no order but the alphabet's") as exc:
        sample.estimation.prop("text").likert()
    assert "pl.Enum" in exc.value.hint


def test_a_frame_gives_the_order_of_text_answers(sample):
    ax = svy.viz.likert(frame({"poor": 0.2, "fair": 0.3, "good": 0.5}))
    assert list(parts(ax)) == ["poor", "fair", "good"]
    assert center(ax) == "on fair"


@pytest.mark.parametrize(
    ("questions", "says"),
    [
        (["q1", "even"], "1 is Strongly disagree and Never"),
        (["yes", "region"], "1 is"),
    ],
)
def test_questions_with_different_answers(sample, questions, says):
    with pytest.raises(VizError, match=says):
        svy.viz.likert(sample.estimation.prop(questions))


@pytest.mark.parametrize("kind", ["mean", "total"])
def test_only_shares_of_categories(sample, kind):
    with pytest.raises(VizError, match="stacks the shares") as exc:
        getattr(sample.estimation, kind)("q1").likert()
    assert "prop(" in exc.value.hint


def test_too_many_categories(sample):
    with pytest.raises(VizError, match="12 categories"):
        sample.estimation.prop("long").likert()


def test_unknown_neutral(sample):
    with pytest.raises(VizError, match="'neutral' must be one of") as exc:
        sample.estimation.prop("q1").likert(neutral="Nope")
    assert exc.value.where == "Estimate.likert"


def test_the_categories_cannot_be_rows(sample):
    with pytest.raises(VizError, match="parts of each bar"):
        sample.estimation.prop("q1", by="region").likert(rows="q1")


def test_too_many_domains(sample):
    with pytest.raises(VizError, match="No place is left for 'town'") as exc:
        sample.estimation.prop("q1", by=["region", "sex", "town"]).likert()
    assert "group=" not in exc.value.hint and "svy.viz.likert()" in exc.value.hint


def test_the_same_question_twice(sample):
    est = sample.estimation.prop("q1")
    with pytest.raises(VizError, match="drawn in one place") as exc:
        svy.viz.likert([est, est])
    assert "facet=" in exc.value.hint and "group=" not in exc.value.hint


def test_a_list_points_to_the_function(sample):
    with pytest.raises(AttributeError, match=r"svy\.viz\.likert"):
        sample.estimation.prop(["q1", "q2"]).likert()


def test_draws_on_the_given_axes(sample):
    _, ax = plt.subplots()
    assert sample.estimation.prop("q1").likert(ax=ax) is ax
    assert len(ax.containers) == 5
