"""svy.set_print_options sets svy-wide print defaults; style() overrides them per object."""

import re

import polars as pl
import pytest

import svy

from svy.errors import Code, UnknownNameError, UsageError


ANSI = re.compile(r"\x1b\[[0-9;]*m")


@pytest.fixture(autouse=True)
def _restore():
    yield
    svy.set_print_options(width=None, decimals=None, use_labels=None)


@pytest.fixture
def sample():
    df = pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "w": [1.0, 1.0, 2.0, 2.0], "g": [1, 1, 2, 2]})
    s = svy.Sample(df, svy.Design(wgt="w"))
    s.meta.set_value_labels({"g": {1: "One", 2: "Two"}})
    return s


def _plain(obj) -> str:
    return ANSI.sub("", str(obj))


def _widest(obj) -> int:
    return max(len(line) for line in _plain(obj).splitlines())


# Weighted mean of y: (1 + 2 + 2*3 + 2*4) / 6 = 17/6 = 2.8333...
def test_decimals_apply_to_every_unstyled_estimate(sample):
    svy.set_print_options(decimals=1)
    shown = _plain(sample.estimation.mean("y"))
    assert "2.8 " in shown and "2.83" not in shown


def test_style_beats_the_global_default(sample):
    svy.set_print_options(decimals=1)
    assert "2.833" in _plain(sample.estimation.mean("y").style(decimals=3))


def test_width_applies_until_restored(sample):
    fit = sample.glm.continuous("y", x=["g"])
    default = _widest(fit)
    svy.set_print_options(width=60)
    assert _widest(fit) == 60 < default
    svy.set_print_options(width=None)
    assert _widest(fit) == default


def test_only_the_options_passed_change(sample):
    svy.set_print_options(decimals=1, use_labels=False)
    svy.set_print_options(width=70)
    est = sample.estimation.mean("y")
    assert est.use_labels is False and "2.8 " in _plain(est)
    assert _widest(sample.glm.continuous("y", x=["g"])) == 70


def test_use_labels_switches_codes_and_label_columns(sample):
    labelled = sample.estimation.prop("g")
    assert "One" in _plain(labelled) and "g_label" in labelled.to_polars().columns
    svy.set_print_options(use_labels=False)
    coded = sample.estimation.prop("g")
    assert "One" not in _plain(coded) and "g_label" not in coded.to_polars().columns
    assert "g_label" in sample.categorical.tabulate("g").to_polars(use_labels=True).columns


def test_none_restores_use_labels():
    svy.set_print_options(use_labels=False)
    svy.set_print_options(use_labels=None)
    assert svy.Sample(pl.DataFrame({"y": [1.0]})).estimation.mean("y").use_labels is True


@pytest.mark.parametrize(
    "kwargs, kind, code, param",
    [
        ({"width": 20}, ValueError, Code.INVALID_RANGE, "width"),
        ({"width": True}, TypeError, Code.INVALID_TYPE, "width"),
        ({"decimals": -1}, ValueError, Code.INVALID_RANGE, "decimals"),
        ({"decimals": 1.5}, TypeError, Code.INVALID_TYPE, "decimals"),
        ({"use_labels": "no"}, TypeError, Code.INVALID_TYPE, "use_labels"),
    ],
    ids=["width 20", "width bool", "decimals negative", "decimals float", "use_labels text"],
)
def test_bad_values_are_refused_and_nothing_changes(kwargs, kind, code, param):
    with pytest.raises(UsageError) as e:
        svy.set_print_options(**{"use_labels": False, **kwargs})
    assert isinstance(e.value, kind) and e.value.code == code and e.value.param == param
    assert svy.Sample(pl.DataFrame({"y": [1.0]})).estimation.mean("y").use_labels is True


def test_glm_style_returns_a_styled_copy(sample):
    fit = sample.glm.continuous("y", x=["g"])
    styled = fit.style(decimals=2, print_width=60)
    assert styled is not fit and fit._decimals is None and fit._print_width is None
    assert _widest(styled) == 60
    # Slope of y on g under w: 2.0 (hand fit: groups means 1.5 and 3.5).
    assert "2.00 " in _plain(styled) and "2.00000" in _plain(fit)


def test_glm_style_exponentiates(sample):
    df = pl.DataFrame(
        {"y": [0, 1, 0, 1, 1, 0], "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "w": [1.0] * 6}
    )
    fit = svy.Sample(df, svy.Design(wgt="w")).glm.binary("y", x=["x"])
    assert "Odds ratio" in fit.style(exponentiate=True).__plain_str__()
    assert "Odds ratio" not in fit.__plain_str__()


@pytest.mark.parametrize(
    "get, says",
    [
        (lambda s: s.set_print_width, "svy.set_print_options(width=...)"),
        (lambda s: s.design.set_default_print_width, "svy.set_print_options(width=...)"),
        (lambda s: s.estimation.mean("y").set_print_width, "style(print_width=...)"),
        (lambda s: s.estimation.mean("y").set_default_use_labels, "use_labels=..."),
        (lambda s: s.categorical.tabulate("g").show, "print(...)"),
        (lambda s: s.categorical.tabulate("g").set_decimals, "style(decimals=...)"),
        (lambda s: s.glm.continuous("y", x=["g"]).show, "style(exponentiate=True)"),
    ],
    ids=["sample", "design", "estimate", "estimate labels", "table show", "table decimals", "glm"],
)
def test_removed_knobs_point_to_their_replacement(sample, get, says):
    with pytest.raises(UnknownNameError) as e:
        get(sample)
    assert says in e.value.detail
