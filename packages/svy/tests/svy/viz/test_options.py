"""svy.viz.set_options(): one width and one set of colors for every chart."""

import subprocess
import sys

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

from matplotlib.colors import to_hex

import svy

from svy.errors import VizError
from svy.viz._style import COLORS


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

N = 600
NAVY, RUST = "#1F4E79", "#C55A11"
POP = {"North": 52_000, "South": 31_000, "East": 9_000}


@pytest.fixture(autouse=True)
def restore():
    yield
    plt.close("all")
    svy.viz.set_options(width=None, colors=None)
    svy.set_print_options(use_labels=None)


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(20261224)
    wave = np.tile([1, 2, 3], N // 3)
    data = pl.DataFrame(
        {
            "id": np.repeat(np.arange(N // 3), 3),
            "wave": wave,
            "w": rng.uniform(1, 3, N),
            "region": rng.integers(1, 6, N),
            "sex": rng.integers(1, 3, N),
            "y": rng.normal(30_000, 9_000, N),
            "works": rng.integers(0, 2, N),
            "trust": rng.integers(1, 5, N),
            "size": rng.uniform(1, 50, N),
        }
    ).with_columns(prob=pl.col("size") / 100)
    data = data.filter((pl.col("wave") == 1) | (pl.col("id") % 4 != 0))
    s = svy.Sample(data, svy.Design(wgt="w", case_id="id", wave="wave", mos="size", prob="prob"))
    s.meta.set_var_labels({"wave": "Round", "sex": "Sex of person"})
    s.meta.set_value_labels(
        {"wave": {1: "Start", 2: "Middle", 3: "End"}, "sex": {1: "Men", 2: "Women"}}
    )
    return s


@pytest.fixture(scope="module")
def trimmed(sample):
    return sample.weighting.trim(upper=2.5, by="sex", wgt_name="cut")


def allocation():
    return svy.SampleSize().allocate(400, pop_size=POP, method="proportional")


CHARTS = {
    "estimates": lambda s, t: s.estimation.mean("y", by="region").plot(),
    "estimates in panels": lambda s, t: s.estimation.mean("y", by=["region", "sex"]).plot(
        facet="sex"
    ),
    "estimates in many panels": lambda s, t: s.estimation.mean("y", by=["region", "sex"]).plot(
        rows="sex", facet="region"
    ),
    "trend": lambda s, t: s.estimation.mean("y", by="wave").trend(),
    "reliability": lambda s, t: s.estimation.mean("y", by="region").reliability(),
    "reliability in panels": lambda s, t: s.estimation.mean("y", by=["region", "sex"]).reliability(
        facet="region", group="sex", caution=0.02
    ),
    "likert in panels": lambda s, t: s.estimation.prop("trust", by=["region", "sex"]).likert(
        rows="sex", facet="region"
    ),
    "likert": lambda s, t: s.estimation.prop("trust").likert(),
    "table": lambda s, t: s.categorical.tabulate("trust", "sex").plot(),
    "ttest": lambda s, t: s.categorical.ttest("y", group="sex").plot(),
    "glm": lambda s, t: s.glm.binary("works", x=["y", "size"]).plot(),
    "margins": lambda s, t: (
        s.glm.binary("works", x=["y"]).margins(at={"y": [20_000, 40_000]}).plot()
    ),
    "weights": lambda s, t: t.viz.weights(),
    "factors": lambda s, t: t.viz.factors(),
    "trimming": lambda s, t: t.viz.trimming(),
    "retention": lambda s, t: s.viz.retention(),
    "selection": lambda s, t: s.viz.selection(),
    "power": lambda s, t: svy.Power().test_mean(mu0=0, mu1=0.5, sigma=1, n=32).plot(),
    "sample size": lambda s, t: svy.SampleSize().estimate_mean(sigma=10, moe=1).plot(),
    "allocation": lambda s, t: allocation().plot(),
}


@pytest.fixture(params=CHARTS)
def draw(request, sample, trimmed):
    return lambda: np.atleast_1d(CHARTS[request.param](sample, trimmed))


def used(axes):
    """Every color drawn on the axes, legends and text aside."""
    found = []
    for a in axes:
        for ln in a.lines:
            found += [ln.get_color()] if ln.get_linestyle() != "None" else []
            found += [ln.get_markerfacecolor()] if ln.get_marker() != "None" else []
        for p in a.patches:
            found.append(p.get_facecolor())
        for c in a.collections:
            found += list(c.get_facecolor()) + list(c.get_edgecolor())
    return {to_hex(c).upper() for c in found if not isinstance(c, str) or c != "none"}


# ---- width ----------------------------------------------------------------------


def test_width_sets_every_figure_and_leaves_its_height(draw):
    before = draw()[0].figure.get_size_inches()
    svy.viz.set_options(width=9.5)
    after = draw()[0].figure.get_size_inches()
    assert after.tolist() == [9.5, before[1]]


def titles(axes):
    return [t for a in axes for t in (a._left_title, a.title) if t.get_text()]


@pytest.mark.filterwarnings("error:constrained_layout")
@pytest.mark.parametrize("width", [5, 6.5])
def test_text_stays_apart_and_whole_in_a_narrow_figure(draw, width):
    svy.viz.set_options(width=width)
    axes = draw()
    fig = axes[0].figure
    fig.draw_without_rendering()
    for group in ([a.get_xticklabels() for a in axes], [titles(axes)]):
        for texts in group:
            boxes = [t.get_window_extent() for t in texts if t.get_visible() and t.get_text()]
            assert not any(b.count_overlaps(boxes[:i]) for i, b in enumerate(boxes))
    assert all(t.get_window_extent().x1 <= fig.bbox.x1 for t in titles(axes))


@pytest.mark.parametrize("chart", ["weights", "factors", "selection"])
def test_facts_in_a_title_are_not_cut_off(chart):
    n = 2_000
    size = np.linspace(1, 99, n)
    data = pl.DataFrame({"w": np.linspace(1, 4, n), "size": size, "prob": size / 100})
    odd = pl.int_range(n) % 100 == 0
    data = data.with_columns(pl.when(~odd).then("size"), w=pl.when(odd).then(0).otherwise("w"))
    s = svy.Sample(data, svy.Design(wgt="w", mos="size", prob="prob"))
    s = s.weighting.trim(upper=3, wgt_name="cut")
    svy.viz.set_options(width=3.5)
    axes = np.atleast_1d(getattr(s.viz, chart)())
    axes[0].figure.draw_without_rendering()
    assert all(t.get_window_extent().x1 <= axes[0].figure.bbox.x1 for t in titles(axes))


@pytest.mark.parametrize("width, columns", [(None, 3), (12, 3), (6.2, 3), (5, 2), (4, 1)])
def test_panels_wrap_when_the_width_would_squeeze_them(sample, width, columns):
    svy.viz.set_options(width=width)
    axes = sample.estimation.mean("y", by=["region", "sex"]).plot(rows="sex", facet="region")
    assert len({a.get_subplotspec().colspan.start for a in axes}) == columns


def test_width_does_not_resize_the_callers_figure(sample):
    svy.viz.set_options(width=9.5)
    fig, ax = plt.subplots(figsize=(4, 3))
    sample.estimation.mean("y", by="region").plot(ax=ax)
    assert fig.get_size_inches().tolist() == [4, 3]


# ---- colors ---------------------------------------------------------------------


def test_colors_reach_every_chart(draw):
    assert COLORS[0] in used(draw())
    svy.viz.set_options(colors=[NAVY, RUST])
    drawn = used(draw())
    assert NAVY in drawn
    assert not drawn & set(COLORS)


def test_colors_apply_on_the_callers_axes(sample):
    svy.viz.set_options(colors=[NAVY])
    _, ax = plt.subplots()
    sample.estimation.mean("y", by="region").plot(ax=ax)
    assert used([ax]) == {NAVY}


def marks(sample):
    ax = sample.estimation.mean("y", by=["sex", "region"]).plot(group="region")
    return [to_hex(ln.get_markerfacecolor()).upper() for ln in ax.lines]


def test_svys_colors_follow_when_a_chart_needs_more(sample):
    svy.viz.set_options(colors=[NAVY, RUST])
    assert marks(sample) == [NAVY, RUST, *COLORS[:3]]


def test_a_color_of_svys_is_not_used_twice(sample):
    svy.viz.set_options(colors=[COLORS[1].lower()])
    assert marks(sample) == [COLORS[1], COLORS[0], *COLORS[2:5]]


def test_the_ends_of_a_likert_scale_take_the_first_two_colors(sample):
    svy.viz.set_options(colors=[NAVY, RUST])
    ax = sample.estimation.prop("trust").likert()
    ends = {c.get_label(): to_hex(c[0].get_facecolor()).upper() for c in ax.containers}
    assert (ends["1"], ends["4"]) == (RUST, NAVY)


@pytest.mark.parametrize(
    "colors, hexes",
    [
        ("navy", ["#000080"]),
        (("#1f4e79", "tab:red"), [NAVY, "#D62728"]),
        (["#abc"], ["#AABBCC"]),
    ],
)
def test_ways_to_name_a_color(sample, colors, hexes):
    svy.viz.set_options(colors=colors)
    assert marks(sample)[: len(hexes)] == hexes


# ---- setting them ---------------------------------------------------------------


def test_only_the_options_passed_change(sample):
    svy.viz.set_options(width=9.5, colors=NAVY)
    svy.viz.set_options(width=5)
    ax = sample.estimation.mean("y", by="region").plot()
    assert ax.figure.get_figwidth() == 5 and used([ax]) == {NAVY}
    svy.viz.set_options(colors=None)
    ax = sample.estimation.mean("y", by="region").plot()
    assert ax.figure.get_figwidth() == 5 and used([ax]) == {COLORS[0]}


def test_none_restores_the_width_each_chart_picks(draw):
    before = draw()[0].figure.get_figwidth()
    svy.viz.set_options(width=9.5)
    svy.viz.set_options(width=None)
    assert draw()[0].figure.get_figwidth() == before


@pytest.mark.parametrize(
    "kwargs, kind, code, says",
    [
        ({"width": "wide"}, TypeError, "INVALID_TYPE", "inches"),
        ({"width": True}, TypeError, "INVALID_TYPE", "inches"),
        ({"width": 0}, ValueError, "INVALID_RANGE", "inches"),
        ({"width": 3}, ValueError, "INVALID_RANGE", "inches"),
        ({"width": 640}, ValueError, "INVALID_RANGE", "inches"),
        ({"width": float("nan")}, ValueError, "INVALID_RANGE", "inches"),
        ({"colors": 3}, TypeError, "INVALID_TYPE", "colors"),
        ({"colors": [(0.1, 0.2, 0.3)]}, TypeError, "INVALID_TYPE", "colors"),
        ({"colors": {NAVY, RUST}}, TypeError, "INVALID_TYPE", "colors"),
        ({"colors": []}, ValueError, "INVALID_VALUE", "no color"),
        ({"colors": [NAVY, "nayv"]}, ValueError, "INVALID_VALUE", "'nayv'"),
        ({"colors": "none"}, ValueError, "INVALID_VALUE", "'none'"),
        ({"colors": [NAVY + "80"]}, ValueError, "INVALID_VALUE", "see-through"),
        ({"colors": ["navy", "#000080"]}, ValueError, "INVALID_VALUE", "twice"),
        ({"colors": [f"#00000{k}" for k in range(9)]}, ValueError, "INVALID_VALUE", "at most 8"),
    ],
)
def test_bad_values_are_refused_and_nothing_changes(sample, kwargs, kind, code, says):
    with pytest.raises(VizError, match=says) as e:
        svy.viz.set_options(**{"width": 9.5, "colors": [RUST], **kwargs})
    assert isinstance(e.value, kind)
    assert (e.value.code, e.value.param) == (code, next(iter(kwargs)))
    assert "viz.set_options" in e.value.where
    ax = sample.estimation.mean("y", by="region").plot()
    assert ax.figure.get_figwidth() == 6.4 and used([ax]) == {COLORS[0]}


def test_width_can_be_set_without_matplotlib_and_colors_name_the_extra():
    code = (
        "import sys; sys.modules['matplotlib'] = None; sys.modules['matplotlib.pyplot'] = None\n"
        "import warnings; warnings.simplefilter('ignore')\n"
        "import svy; svy.viz.set_options(width=5)\n"
        "try: svy.viz.set_options(colors='navy')\n"
        "except ImportError as e: print(e.code)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "VIZ_UNAVAILABLE"


# ---- labels follow the print options --------------------------------------------


def test_retention_shows_codes_without_labels(sample):
    def names(ax):
        return [t.get_text() for t in ax.get_xticklabels()], ax.get_xlabel()

    assert names(sample.viz.retention()) == (["Start", "Middle", "End"], "Round")
    svy.set_print_options(use_labels=False)
    assert names(sample.viz.retention()) == (["1", "2", "3"], "wave")


def test_retention_names_starting_waves_by_code_without_labels():
    rows = {"id": [1, 1, 2], "wave": [1, 2, 2]}
    s = svy.Sample(pl.DataFrame(rows), svy.Design(case_id="id", wave="wave"))
    s.meta.set_value_labels({"wave": {1: "Start", 2: "End"}})

    def names():
        return [t.get_text() for t in s.viz.retention().get_legend().get_texts()]

    assert names() == ["Start (1 cases)", "End (1 cases)"]
    svy.set_print_options(use_labels=False)
    assert names() == ["1 (1 cases)", "2 (1 cases)"]


def test_trimming_names_domains_by_code_without_labels(trimmed):
    def names():
        return [a.get_title(loc="left").split("\n")[0] for a in trimmed.viz.trimming()]

    assert names() == ["Sex of person: Men", "Sex of person: Women"]
    svy.set_print_options(use_labels=False)
    assert names() == ["sex: 1", "sex: 2"]
