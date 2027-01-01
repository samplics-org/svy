# tests/svy/estimation/test_contrast_shared_labels.py
"""Contrasts written with value labels when several levels share one.

Expected values are worked by hand from four rows of weight 1.
"""

from __future__ import annotations

import math

import polars as pl
import pytest

import svy

from svy import estd
from svy.errors import EstimationError


LABELS = {1: "Yes", 2: "Yes", 3: "No"}


def _sample(x, labels, **columns) -> svy.Sample:
    df = pl.DataFrame({"x": x, **columns, "w": [1.0] * len(x)})
    s = svy.Sample(df, svy.Design(wgt="w"))
    s.meta.set_value_labels({"x": labels})
    return s


@pytest.fixture()
def sample() -> svy.Sample:
    s = _sample([1, 2, 2, 3], LABELS, g=["a", "a", "b", "b"], v=[1.0, 2.0, 4.0, 10.0])
    s.meta.set_value_labels({"g": {"a": "A", "b": "B"}})
    return s


# Each result with its estimates by label name.
RESULTS = {
    "prop": (
        lambda s: s.estimation.prop("x"),
        {"Yes (1)": 0.25, "Yes (2)": 0.5, "No": 0.25},
    ),
    "total of levels": (
        lambda s: s.estimation.total("x", as_factor=True),
        {"Yes (1)": 1.0, "Yes (2)": 2.0, "No": 1.0},
    ),
    "mean by x": (
        lambda s: s.estimation.mean("v", by="x"),
        {"Yes (1)": 1.0, "Yes (2)": 3.0, "No": 10.0},
    ),
    "mean by g and x": (
        lambda s: s.estimation.mean("v", by=["g", "x"]),
        {("A", "Yes (1)"): 1.0, ("A", "Yes (2)"): 2.0, ("B", "Yes (2)"): 4.0, ("B", "No"): 10.0},
    ),
    "prop by g": (
        lambda s: s.estimation.prop("x", by="g"),
        {
            ("A", "Yes (1)"): 0.5,
            ("A", "Yes (2)"): 0.5,
            ("A", "No"): 0.0,
            ("B", "Yes (1)"): 0.0,
            ("B", "Yes (2)"): 0.5,
            ("B", "No"): 0.5,
        },
    ),
}


def _est(result, contrast) -> float:
    return result.contrast(contrast).estimates[0].est


def _ambiguous(result, contrast) -> str:
    with pytest.raises(EstimationError, match="Ambiguous contrast key") as e:
        result.contrast(contrast)
    assert isinstance(e.value, ValueError)
    assert e.value.code == "CONTRAST_KEY_AMBIGUOUS"
    return str(e.value)


@pytest.mark.parametrize(("estimate", "expected"), RESULTS.values(), ids=RESULTS)
def test_every_label_name_gives_its_own_row(sample, estimate, expected):
    result = estimate(sample)
    assert result.keys(labels=True) == list(expected)
    found = {k: _est(result, {k: 1}) for k in expected}
    assert found == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("name", "shared", "other", "levels"),
    [
        ("prop", "Yes", "No", "[1, 2]"),
        ("total of levels", "Yes", "No", "[1, 2]"),
        ("mean by x", "Yes", "No", "[1, 2]"),
        ("mean by g and x", ("A", "Yes"), ("B", "No"), "[('a', 1), ('a', 2)]"),
        ("prop by g", ("B", "Yes"), ("B", "No"), "[('b', 1), ('b', 2)]"),
    ],
)
@pytest.mark.parametrize(
    "form",
    [
        lambda a, b: {a: 1, b: -1},
        lambda a, b: estd(a) - estd(b),
        lambda a, b: estd(b) / estd(a),
        lambda a, b: {"gap": {a: 1, b: -1}},
        lambda a, b: {"gap": estd(a) - estd(b)},
    ],
    ids=["dict", "expression", "ratio", "named dict", "named expression"],
)
def test_shared_label_raises_naming_the_levels(sample, name, shared, other, levels, form):
    text = _ambiguous(RESULTS[name][0](sample), form(shared, other))
    assert repr(shared) in text
    assert levels in text


def test_standard_error_follows_the_named_level(sample):
    result = sample.estimation.prop("x")
    one = result.contrast(estd("Yes (1)") - estd("No")).estimates[0]
    two = result.contrast(estd("Yes (2)") - estd("No")).estimates[0]
    # n / (n - 1) * sum((d - mean(d))**2) / n**2, d = 1, 0, 0, -1 then 0, 1, 1, -1
    assert (one.est, one.se) == pytest.approx((0.0, math.sqrt(4 / 3 * 2 / 16)), abs=1e-12)
    assert (two.est, two.se) == pytest.approx((0.25, math.sqrt(4 / 3 * 2.75 / 16)), abs=1e-12)


def test_label_that_names_one_row_is_accepted(sample):
    by_both = sample.estimation.mean("v", by=["g", "x"])
    assert _est(by_both, {("B", "Yes"): 1, ("B", "No"): -1}) == pytest.approx(-6.0)

    without_2 = sample.estimation.mean("v", by="x", where=pl.col("x") != 2)
    assert without_2.keys(labels=True) == ["Yes", "No"]
    assert _est(without_2, {"Yes": 1, "No": -1}) == pytest.approx(-9.0)


@pytest.mark.parametrize(
    ("x", "labels", "names"),
    [
        (["01", "1", "1", "2"], {"01": "One", "1": "One"}, ["One (01)", "One (1)", "2"]),
        ([True, False, False, False], {True: "Yes", False: "Yes"}, ["Yes (false)", "Yes (true)"]),
        ([1, 2, 2, 3], {1: "Yes", 2: "Yes", 3: "Yes"}, ["Yes (1)", "Yes (2)", "Yes (3)"]),
    ],
    ids=["text", "bool", "one label for all"],
)
def test_names_by_type_of_code(x, labels, names):
    result = _sample(x, labels).estimation.prop("x")
    assert result.keys(labels=True) == names
    shares = [x.count(level) / 4 for level in result.keys()]
    assert [_est(result, {k: 1}) for k in names] == pytest.approx(shares)


def test_code_is_used_before_the_label_of_another_level():
    result = _sample(["No", "a", "a", "b"], {"a": "No"}).estimation.prop("x")
    assert _est(result, {"No": 1}) == pytest.approx(0.25)
    assert _est(result, {"No (a)": 1}) == pytest.approx(0.5)


def test_label_spelled_like_another_level_raises():
    number = _sample([1, 2, 2, 3], {1: "2"}).estimation.prop("x")
    assert "[1, 2]" in _ambiguous(number, {"2": 1})

    name = _sample([1, 2, 2, 3], {1: "Yes", 2: "Yes", 3: "Yes (1)"}).estimation.prop("x")
    assert "[1, 3]" in _ambiguous(name, {"Yes (1)": 1})


def test_every_ambiguous_key_is_listed():
    result = _sample([1, 2, 3, 4], {1: "Yes", 2: "Yes", 3: "No", 4: "No"}).estimation.prop("x")
    text = _ambiguous(result, {"Yes": 1, "No": -1})
    assert "[1, 2]" in text and "[3, 4]" in text
