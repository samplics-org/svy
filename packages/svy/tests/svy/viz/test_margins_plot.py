"""plot() on margins: predictions and effects as the result holds them, one mark per margin."""

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

import svy

from svy import Cat
from svy.core.result_list import ResultList
from svy.errors import VizError
from svy.viz._style import COLORS


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

N = 1500
X = [Cat("region"), Cat("sex"), "age"]
AGES = [20, 40, 60]


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(20261223)
    region = rng.integers(1, 4, N)
    data = pl.DataFrame(
        {
            "psu": np.arange(N) // 10,
            "w": rng.uniform(1, 3, N),
            "region": region,
            "sex": rng.integers(1, 3, N),
            "age": rng.normal(40, 12, N),
            "works": (rng.uniform(size=N) < 0.3 + 0.1 * region).astype(int),
            "income": rng.normal(30000, 5000, N) + 3000 * region,
            "visits": rng.poisson(1.5, N),
            "trust": rng.integers(1, 4, N),
        }
    )
    s = svy.Sample(data, svy.Design(psu="psu", wgt="w"))
    s.meta.set_value_labels(
        {
            "region": {1: "North", 2: "South", 3: "East"},
            "sex": {1: "Men", 2: "Women"},
            "trust": {1: "Low", 2: "Mid", 3: "High"},
        }
    )
    return s


@pytest.fixture(scope="module")
def binary(sample):
    return sample.glm.binary("works", x=X)


@pytest.fixture(scope="module")
def ordinal(sample):
    return sample.glm.ordinal("trust", x=X)


def dots(ax):
    return [np.column_stack(ln.get_data()) for ln in ax.lines if ln.get_linestyle() == "None"]


def whiskers(ax):
    return np.array([[s[0, 0], s[1, 0]] for c in ax.collections for s in c.get_segments()])


def curves(ax):
    return [np.column_stack(ln.get_data()) for ln in ax.lines if ln.get_linestyle() == "-"]


def bands(ax):
    """Each band's (x, low, high), one row per x."""
    out = []
    for band in ax.collections:
        xy = band.get_paths()[0].vertices
        out.append([(x, *_ends(xy[xy[:, 0] == x, 1])) for x in np.unique(xy[:, 0])])
    return np.array(out)


def _ends(values):
    return values.min(), values.max()


def zero_lines(ax):
    return [ln for ln in ax.lines if ln.get_linestyle() == "--"]


def row_names(ax):
    return [t.get_text() for t in ax.get_yticklabels()]


def legend_names(legend):
    return [t.get_text() for t in legend.get_texts()]


# ---- predictions ----------------------------------------------------------------


def test_predictions_at_levels_are_dots_in_rows(binary):
    m = binary.margins(at={"region": None})
    ax = m.plot()
    (series,) = dots(ax)
    np.testing.assert_array_equal(series, np.column_stack([m.est, range(3)]))
    np.testing.assert_array_equal(whiskers(ax), np.column_stack([m.lci, m.uci]))
    assert row_names(ax) == ["North", "South", "East"]
    assert ax.get_xlabel() == "Predicted probability of works (95% CI)"
    assert ax.get_ylabel() == "region"
    assert zero_lines(ax) == []
    assert all(t.get_text().endswith("%") for t in ax.get_xticklabels())


@pytest.mark.parametrize(
    ("kind", "y", "percent", "title"),
    [
        ("continuous", "income", False, "Predicted mean of income (95% CI)"),
        ("count", "visits", False, "Predicted mean of visits (95% CI)"),
        ("binary", "works", True, "Predicted probability of works (95% CI)"),
    ],
)
def test_axis_names_what_the_model_predicts(sample, kind, y, percent, title):
    ax = getattr(sample.glm, kind)(y, x=X).margins(at={"region": None}).plot()
    ax.figure.canvas.draw()
    assert ax.get_xlabel() == title
    assert {t.get_text().endswith("%") for t in ax.get_xticklabels()} == {percent}


def test_a_numeric_variable_goes_across_as_a_curve(binary):
    m = binary.margins(at={"age": AGES})
    ax = m.plot()
    (curve,) = curves(ax)
    np.testing.assert_array_equal(curve, np.column_stack([AGES, m.est]))
    np.testing.assert_array_equal(bands(ax)[0], np.column_stack([AGES, m.lci, m.uci]))
    assert ax.get_xlabel() == "age"
    assert ax.get_ylabel() == "Predicted probability of works (95% CI)"
    assert dots(ax) == []


def test_curve_runs_left_to_right_whatever_the_order_asked(binary):
    asked = binary.margins(at={"age": [60, 20, 40]})
    (curve,) = curves(asked.plot())
    np.testing.assert_array_equal(curve[:, 0], [20, 40, 60])
    np.testing.assert_array_equal(curve[:, 1], asked.est[[1, 2, 0]])


def test_curve_ticks_are_round_numbers(binary):
    ax = binary.margins(at={"age": list(range(20, 71, 10))}).plot()
    low, high = ax.get_xlim()
    assert [t for t in ax.get_xticks() if low <= t <= high] == [20, 30, 40, 50, 60, 70]


def test_rows_draws_a_numeric_variable_as_rows(binary):
    m = binary.margins(at={"age": AGES})
    ax = m.plot(rows="age")
    assert curves(ax) == []
    np.testing.assert_array_equal(dots(ax)[0][:, 0], m.est)
    assert row_names(ax) == ["20", "40", "60"]


def test_a_single_numeric_value_is_one_dot(binary):
    ax = binary.margins(at={"age": [40]}).plot()
    assert curves(ax) == []
    assert len(dots(ax)[0]) == 1
    assert row_names(ax) == ["40"]


def test_true_and_false_are_levels_not_a_scale(sample):
    s = sample.wrangling.mutate({"old": pl.col("age") > 40})
    m = s.glm.binary("works", x=["old", "age"]).margins(at={"old": [False, True]})
    ax = m.plot()
    assert curves(ax) == []
    np.testing.assert_array_equal(dots(ax)[0][:, 0], m.est)


def test_joint_cells_color_the_other_variable(binary):
    cells = [(r, a) for r in (1, 2, 3) for a in AGES]
    m = binary.margins(at={("region", "age"): cells})
    ax = m.plot()
    est = m.est.reshape(3, 3)
    for k, curve in enumerate(curves(ax)):
        np.testing.assert_array_equal(curve, np.column_stack([AGES, est[k]]))
    assert [ln.get_color() for ln in ax.lines] == list(COLORS[:3])
    assert legend_names(ax.get_legend()) == ["North", "South", "East"]


# ---- effects --------------------------------------------------------------------


def test_every_effect_in_one_chart(binary):
    ms = binary.margins()
    ax = ms.plot()
    df = ms.to_polars()
    np.testing.assert_array_equal(dots(ax)[0][:, 0], df["est"])
    np.testing.assert_array_equal(whiskers(ax), df.select("lci", "uci").to_numpy())
    assert row_names(ax) == [
        "region: South - North",
        "region: East - North",
        "sex: Women - Men",
        "age",
    ]
    (zero,) = zero_lines(ax)
    assert set(zero.get_xdata()) == {0}
    assert ax.get_xlabel() == "Average marginal effect on works (95% CI)"


def test_effects_of_one_variable_are_named_by_contrast(binary):
    ax = binary.margins(variables="region").plot()
    assert row_names(ax) == ["South - North", "East - North"]
    assert ax.get_ylabel() == "region"


def test_a_single_effect(binary):
    m = binary.margins(variables="age")
    ax = m.plot()
    np.testing.assert_array_equal(dots(ax)[0], [[m.est[0], 0]])
    assert row_names(ax) == ["age"]


def test_an_effect_along_a_numeric_variable(binary):
    m = binary.margins(variables="sex", at={"age": AGES})
    ax = m.plot()
    np.testing.assert_array_equal(curves(ax)[0], np.column_stack([AGES, m.est]))
    assert set(zero_lines(ax)[0].get_ydata()) == {0}
    assert ax.get_ylabel().replace("\n", " ") == (
        "Average marginal effect of sex (Women - Men) on works (95% CI)"
    )


def test_the_axis_title_fits_the_figure(binary):
    ax = binary.margins(variables="sex", at={"age": AGES}).plot()
    ax.figure.canvas.draw()
    box = ax.yaxis.label.get_window_extent()
    assert box.y0 >= 0 and box.y1 <= ax.figure.bbox.y1


# ---- several outcomes -----------------------------------------------------------


def test_outcomes_are_colors(ordinal):
    m = ordinal.margins(at={"sex": None})
    ax = m.plot()
    est = m.est.reshape(2, 3)
    for k, series in enumerate(dots(ax)):
        np.testing.assert_array_equal(series[:, 0], est[:, k])
    assert legend_names(ax.get_legend()) == ["Low", "Mid", "High"]
    assert ax.get_legend().get_title().get_text() == "trust"
    assert ax.get_xlabel() == "Predicted probability of trust (95% CI)"


def test_outcomes_in_panels(ordinal):
    m = ordinal.margins(at={"age": AGES})
    axes = m.plot(facet="outcome")
    est = m.est.reshape(3, 3)
    assert [a.get_title(loc="left") for a in axes] == ["trust: Low", "trust: Mid", "trust: High"]
    for k, a in enumerate(axes):
        np.testing.assert_array_equal(curves(a)[0][:, 1], est[:, k])
    assert len({a.get_ylim() for a in axes}) == 1


def test_a_third_variable_gets_panels(ordinal):
    cells = [(q, a) for q in (1, 2) for a in AGES]
    m = ordinal.margins(at={("sex", "age"): cells})
    axes = m.plot()
    est = m.est.reshape(2, 3, 3)
    assert [a.get_title(loc="left") for a in axes] == ["sex: Men", "sex: Women"]
    for i, a in enumerate(axes):
        for k, curve in enumerate(curves(a)):
            np.testing.assert_array_equal(curve[:, 1], est[i, :, k])


# ---- options and errors ---------------------------------------------------------


def test_confidence_level_is_the_margins_own(binary):
    ax = binary.margins(at={"region": None}, alpha=0.1).plot()
    assert ax.get_xlabel().endswith("(90% CI)")


def test_draws_on_the_given_axes(binary):
    _, ax = plt.subplots()
    assert binary.margins(at={"age": AGES}).plot(ax=ax) is ax
    assert len(curves(ax)) == 1


def test_too_many_variables_says_which_is_left(ordinal):
    cells = [(r, q, a) for r in (1, 2) for q in (1, 2) for a in AGES]
    m = ordinal.margins(at={("region", "sex", "age"): cells})
    with pytest.raises(VizError, match="No place is left for 'sex'"):
        m.plot()


def test_predictions_at_different_variables_do_not_share_a_chart(binary):
    ms = binary.margins(at={"region": None, "age": AGES})
    with pytest.raises(VizError, match="no level of 'age'") as exc:
        ms.plot()
    assert "ax=" in exc.value.hint


def test_unknown_variable(binary):
    with pytest.raises(VizError, match="'rows' must be one of") as exc:
        binary.margins(variables="region").plot(rows="nope")
    assert exc.value.where == "GLMMargins.plot"


def test_a_list_mixing_predictions_and_effects(binary):
    mixed = ResultList([binary.margins(variables="age"), binary.margins(at={"region": None})])
    with pytest.raises(VizError, match="differ in their kind of margin"):
        mixed.plot()


def test_a_list_mixing_responses(sample, binary):
    income = sample.glm.continuous("income", x=X)
    mixed = ResultList([binary.margins(variables="age"), income.margins(variables="sex")])
    with pytest.raises(VizError, match="differ in their response"):
        mixed.plot()


def test_a_list_mixing_results(sample, binary):
    mixed = ResultList([binary.margins(variables="age"), sample.estimation.mean("income")])
    with pytest.raises(VizError) as exc:
        mixed.plot()
    assert (exc.value.expected, exc.value.got) == ("margins only", "Estimate")


@pytest.mark.parametrize(
    ("results", "holds"),
    [
        (lambda s: ResultList(), "no results"),
        (lambda s: ResultList([s.categorical.tabulate("sex")]), "Table"),
    ],
)
def test_a_list_without_a_chart_says_what_it_holds(sample, results, holds):
    with pytest.raises(AttributeError, match=f"this one holds {holds}") as exc:
        results(sample).plot()
    assert "does not exist" not in str(exc.value)


def test_margins_list_rejects_level(binary):
    with pytest.raises(VizError) as exc:
        binary.margins().plot(level=1)
    assert (exc.value.code, exc.value.param, exc.value.where) == (
        "INVALID_VALUE",
        "level",
        "ResultList.plot",
    )
