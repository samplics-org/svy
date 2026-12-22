"""sample.viz: weight distributions, adjustment factors and trimming."""

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

from matplotlib.axes import Axes

import svy

from svy.errors import DataError, VizError, WeightingError
from svy.viz._style import COLORS


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

BASE = [10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 40.0, 100.0]


def make(base=BASE, wgt="base", **columns):
    n = len(base)
    data = pl.DataFrame({"base": base, "area": [1, 2] * (n // 2), **columns})
    s = svy.Sample(data, svy.Design(wgt=wgt))
    s.meta.set_var_labels({"area": "Area"})
    s.meta.set_value_labels({"area": {1: "North", 2: "South"}})
    return s


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def chain():
    """base, trimmed at 50, poststratified to 300 and 600, then normalized."""
    s = make().weighting.trim(upper=50, min_cell_size=1, wgt_name="cut")
    s = s.weighting.poststratify(controls={1: 300.0, 2: 600.0}, cells="area", wgt_name="ps")
    return s.weighting.normalize(wgt_name="norm")


def bars(ax):
    """(left, right, count) of the bars that hold units."""
    return [
        (p.get_x(), p.get_x() + p.get_width(), p.get_height())
        for p in ax.patches
        if p.get_height()
    ]


def dots(ax, label):
    (line,) = [ln for ln in ax.lines if ln.get_label() == label]
    return np.column_stack(line.get_data())


def bound_lines(ax):
    return [ln.get_ydata()[0] for ln in ax.lines if ln.get_linestyle() == "--"]


def title(ax):
    return (ax.get_title(loc="left") or ax.get_title()).split("\n")


# ---- weights() ------------------------------------------------------------------


def test_a_panel_per_step_first_to_last(chain):
    axes = chain.viz.weights()
    assert [title(a)[0] for a in axes] == [
        "base",
        "cut (trimming)",
        "ps (poststratification)",
        "norm (normalization)",
    ]


def test_each_panel_counts_every_weight_once(chain):
    for a in chain.viz.weights():
        assert sum(n for *_, n in bars(a)) == len(BASE)


def test_the_bars_are_where_the_weights_are():
    (a,) = make().viz.weights()
    for value, count in ((10, 4), (20, 4), (40, 1), (100, 1)):
        (n,) = [n for lo, hi, n in bars(a) if lo - 1e-9 <= value <= hi + 1e-9]
        assert n == count


def test_the_title_has_kish_deff_and_effective_n():
    # sum = 260, sum of squares = 13600: deff = 10 * 13600 / 260**2, n / deff = 4.97.
    (a,) = make().viz.weights()
    assert title(a)[1] == "10 units, Kish deff 2.01, effective n 5"


def test_zero_and_missing_weights_are_counted_not_drawn():
    s = make(w=[None, 0.0, 0.0, *BASE[3:]], wgt="base")
    (a,) = s.viz.weights("w")
    assert sum(n for *_, n in bars(a)) == 7
    assert title(a)[1].endswith("2 with zero weight, 1 without a weight")
    assert title(a)[1].startswith("7 units")


def test_relative_divides_by_the_mean(chain):
    ps, norm = chain.viz.weights(["ps", "norm"], relative=True)
    assert bars(ps) == bars(norm)
    assert norm.get_xlabel() == "Weight / mean weight"
    w = chain.data["ps"].to_numpy()
    assert bars(ps)[-1][1] == pytest.approx((w / w.mean()).max())


def test_panels_share_one_axis(chain):
    axes = chain.viz.weights(["base", "cut"])
    assert axes[0].get_xlim() == axes[1].get_xlim()
    assert axes[0].get_ylim() == axes[1].get_ylim()


def test_the_lineage_follows_the_current_weight(chain):
    back = chain.update_design(wgt="cut")
    assert [title(a)[0] for a in back.viz.weights()] == ["base", "cut (trimming)"]


def test_a_dropped_weight_leaves_the_lineage(chain):
    s = chain.wrangling.remove_columns("cut")
    assert [title(a)[0].split()[0] for a in s.viz.weights()] == ["base", "ps", "norm"]


@pytest.mark.parametrize("base", [[7.0] * 10, [7.0, 7.0]], ids=["equal", "two"])
def test_equal_weights_draw_one_bar(base):
    (a,) = make(base).viz.weights()
    ((lo, hi, n),) = bars(a)
    assert lo < 7 < hi and n == len(base)
    assert "Kish deff 1.00" in title(a)[1]


def test_negative_calibrated_weights_are_drawn():
    (a,) = make(w=[-5.0, *BASE[1:]]).viz.weights("w")
    assert bars(a)[0][0] == -5
    assert sum(n for *_, n in bars(a)) == 10


def test_a_weight_that_is_all_zero_draws_an_empty_panel():
    (a,) = make(w=[0.0] * 10).viz.weights("w", relative=True)
    assert bars(a) == []
    assert title(a)[1] == "0 units, 10 with zero weight"


def test_weights_on_the_callers_axes(chain):
    _, given = plt.subplots(2)
    axes = chain.viz.weights(["base", "cut"], ax=given)
    assert list(axes) == list(given)


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (lambda s: s.viz.weights("nope"), DataError, "nope"),
        (lambda s: s.viz.weights([]), VizError, "names no weight"),
        (lambda s: s.viz.weights("name"), VizError, "numeric column in 'name'"),
        (lambda s: s.viz.weights(["base", "area"], ax=plt.subplots()[1]), VizError, "2 panel"),
        (lambda s: s.viz.factors("nope"), DataError, "nope"),
        (lambda s: s.viz.factors(), VizError, "No adjustment that made 'base'"),
        (lambda s: s.viz.trimming(), VizError, r"No trim\(\) is recorded"),
        (lambda s: s.viz.trimming("base"), VizError, r"No trim\(\) that made 'base'"),
    ],
)
def test_errors_say_what_is_wrong(call, error, match):
    with pytest.raises(error, match=match):
        call(make(name=list("abcdefghij")))


@pytest.mark.parametrize("chart", ["weights", "factors"])
def test_a_design_without_a_weight_raises(chart):
    with pytest.raises(WeightingError, match=f"calling {chart}"):
        getattr(make(wgt=None).viz, chart)()


# ---- factors() ------------------------------------------------------------------


def test_factors_are_new_over_previous(chain):
    ps = chain.update_design(wgt="ps")
    a = ps.viz.factors()
    totals = chain.data.group_by("area").agg(pl.col("cut").sum()).sort("area")["cut"]
    low, high = 300 / totals[0], 600 / totals[1]
    first, last = bars(a)
    assert first[0] == pytest.approx(low) and first[2] == 5
    assert last[1] == pytest.approx(high) and last[2] == 5
    assert a.get_xlabel() == "Adjustment factor (ps / cut)"
    assert title(a) == ["ps (poststratification)", f"10 units, factors {low:.3g} to {high:.3g}"]


def test_factors_mark_no_change(chain):
    (line,) = chain.viz.factors().lines
    assert set(line.get_xdata()) == {1}


def test_factors_of_an_earlier_step(chain):
    a = chain.viz.factors("cut")
    assert title(a)[0] == "cut (trimming)"
    assert min(lo for lo, *_ in bars(a)) == pytest.approx(0.5)  # 100 capped at 50


def test_one_factor_for_all_draws_one_bar(chain):
    ((lo, hi, n),) = bars(chain.viz.factors("norm"))
    ratio = chain.data["norm"][0] / chain.data["ps"][0]
    assert lo < ratio < hi and n == 10


def test_nonrespondents_set_to_zero_are_counted():
    s = make(resp=["rr"] * 8 + ["nr"] * 2).weighting.adjust("resp", respondents_only=False)
    a = s.viz.factors()
    # 260 of weight, 120 of it from respondents.
    ((lo, hi, n),) = bars(a)
    assert lo < 260 / 120 < hi and n == 8
    assert title(a)[1] == "8 units, factors 2.17 to 2.17, 2 set to zero"


def test_units_without_a_previous_weight_have_no_factor():
    s = make([0.0, *BASE[1:]]).weighting.trim(upper=50, min_cell_size=1)
    a = s.viz.factors()
    assert sum(n for *_, n in bars(a)) == 9
    assert title(a)[1].endswith("1 with zero weight")


def test_factors_on_the_callers_axes(chain):
    _, given = plt.subplots()
    assert chain.viz.factors(ax=given) is given


# ---- trimming() -----------------------------------------------------------------


def test_trimming_draws_before_against_after(chain):
    a = chain.viz.trimming()
    data = chain.data
    np.testing.assert_array_equal(dots(a, "Trimmed"), [[100.0, 50.0]])
    rest = data.filter(pl.col("base") <= 50).select("base", "cut").to_numpy()
    np.testing.assert_array_equal(dots(a, "Not trimmed"), rest)
    assert bound_lines(a) == [50]
    assert a.get_xlabel() == "Weight before (base)"
    assert a.get_ylabel() == "Weight after (cut)"


def test_the_title_counts_the_trimmed_and_the_effective_n():
    s = make().weighting.trim(upper=50, redistribute=False, min_cell_size=1)
    # Before 260**2 / 13600 = 4.97; after 210**2 / 6100 = 7.23.
    assert title(s.viz.trimming()) == ["1 of 10 above 50", "Effective n 5 to 7"]


def test_capped_weights_count_when_a_floor_moves_them_off_the_cap():
    rng = np.random.default_rng(20261222)
    s = make(rng.lognormal(3, 0.6, 500)).weighting.trim(
        upper=60, lower=9, max_iter=200, wgt_name="t"
    )
    w = s.data["base"].to_numpy()
    a = s.viz.trimming()
    assert len(dots(a, "Trimmed")) == ((w > 60) | (w < 9)).sum()
    assert title(a)[:2] == [f"{(w > 60).sum()} of 500 above 60", f"{(w < 9).sum()} of 500 below 9"]
    assert sorted(bound_lines(a)) == [9, 60]


def test_a_panel_per_domain_with_its_own_bound():
    s = make().weighting.trim(
        upper=svy.Threshold("median", 2.0), by="area", min_cell_size=1, wgt_name="t"
    )
    north, south = s.viz.trimming()
    # Medians: 20 in the north (10, 10, 20, 20, 40), 20 in the south (10, 10, 20, 20, 100).
    assert title(north)[:2] == ["Area: North", "0 of 5 above 40"]
    assert title(south)[:2] == ["Area: South", "1 of 5 above 40"]
    assert len(dots(north, "Not trimmed")) == 5
    np.testing.assert_array_equal(dots(south, "Trimmed"), [[100.0, 40.0]])


@pytest.mark.filterwarnings(r"ignore:\[DOMAIN_SKIPPED\]:svy.SvyWarning")
@pytest.mark.filterwarnings(r"ignore:\[CELLS_NULL_UNADJUSTED\]:svy.SvyWarning")
def test_a_skipped_domain_and_rows_in_no_domain_keep_a_panel():
    g = ["a"] * 6 + ["b"] * 2 + [None] * 2
    s = make(g=g).weighting.trim(upper=15, lower=5, by="g", min_cell_size=3, wgt_name="t")
    a, b, none = s.viz.trimming()
    assert title(a)[0] == "g: a"
    assert title(b) == ["g: b", "Not trimmed: 2 units"]
    assert title(none) == ["In no domain", "Not trimmed: 2 units"]
    assert bound_lines(b) == bound_lines(none) == []


def test_the_last_trim_by_default_and_another_by_name():
    s = make().weighting.trim(upper=50, min_cell_size=1, wgt_name="t50")
    s = s.update_design(wgt="base").weighting.trim(upper=60, min_cell_size=1, wgt_name="t60")
    assert bound_lines(s.viz.trimming()) == [60]
    assert bound_lines(s.viz.trimming("t50")) == [50]


def test_trimming_without_updating_the_design_is_charted():
    s = make().weighting.trim(upper=50, min_cell_size=1, wgt_name="t", update_design_wgts=False)
    assert bound_lines(s.viz.trimming()) == [50]


def test_trimming_in_place_has_no_weight_from_before():
    s = make().weighting.trim(upper=50, min_cell_size=1, wgt_name=None)
    with pytest.raises(VizError, match="wgt_name=None") as e:
        s.viz.trimming()
    assert e.value.code == "PLOT_ADJUSTMENT_MISSING"


def test_domains_changed_since_the_trim_raise():
    s = make().weighting.trim(upper=35, by="area", min_cell_size=1, wgt_name="t")
    s = s.wrangling.mutate({"area": svy.col("area") + 5})
    with pytest.raises(VizError, match="domain '6' are not recorded"):
        s.viz.trimming()


def test_trimming_on_the_callers_axes(chain):
    _, given = plt.subplots()
    assert chain.viz.trimming(ax=given) is given
    assert isinstance(given, Axes)


def test_trimmed_units_have_their_own_color(chain):
    a = chain.viz.trimming()
    colors = {ln.get_label(): ln.get_markerfacecolor() for ln in a.lines}
    assert (colors["Not trimmed"], colors["Trimmed"]) == COLORS[:2]


def test_charts_leave_the_sample_alone(chain):
    before, findings = chain.data, len(chain.warnings.list())
    chain.viz.weights(), chain.viz.factors(), chain.viz.trimming()
    assert chain.data.equals(before)
    assert len(chain.warnings.list()) == findings
