# tests/svy/estimation/test_contrast_repeated_keys.py
"""Dict contrasts that name one estimate by several keys: the coefficients add up.

Expected values are worked by hand; with n rows of weight 1, the variance of a
mean of scores d is sum((d - mean(d))**2) / (n * (n - 1)).
"""

from __future__ import annotations

import math

import polars as pl
import pytest

import svy

from svy import estd


LABELS = {1: "One", 2: "Two", 3: "Three"}


@pytest.fixture()
def prop():
    df = pl.DataFrame({"x": [1, 2, 2, 3], "w": [1.0] * 4})
    s = svy.Sample(df, svy.Design(wgt="w"))
    s.meta.set_value_labels({"x": LABELS})
    return s.estimation.prop("x")


def _row(result, contrast):
    (row,) = result.contrast(contrast).estimates
    return row


# Scores per row of x = 1, 2, 2, 3 in the comments.
CASES = {
    "code and text": ({2: 1, "2": 1}, 1.0, math.sqrt(4 / 12)),  # 0, 2, 2, 0
    "code and label": ({2: 1, "Two": 1}, 1.0, math.sqrt(4 / 12)),  # 0, 2, 2, 0
    "three keys": ({2: 1, "2": 1, "Two": -0.5}, 0.75, math.sqrt(2.25 / 12)),  # 0, 1.5, 1.5, 0
    "cancel": ({2: 1, "Two": -1}, 0.0, 0.0),  # 0, 0, 0, 0
    "zero last": ({2: 1, "Two": 0}, 0.5, math.sqrt(1 / 12)),  # 0, 1, 1, 0
    "with another level": ({2: 1, "Two": 1, 1: -1}, 0.75, math.sqrt(6.75 / 12)),  # -1, 2, 2, 0
}


@pytest.mark.parametrize(("contrast", "est", "se"), CASES.values(), ids=CASES)
@pytest.mark.parametrize("order", [list, reversed], ids=["as written", "reversed"])
def test_coefficients_add_up_in_any_order(prop, contrast, est, se, order):
    row = _row(prop, dict(order(contrast.items())))
    assert (row.est, row.se) == pytest.approx((est, se), abs=1e-12)


@pytest.mark.parametrize(
    ("as_dict", "as_expression"),
    [
        ({2: 1, "2": 1}, estd(2) + estd("2")),
        ({2: 1, "Two": -1}, estd(2) - estd("Two")),
        ({2: 2, "Two": 1, 3: -1}, 2 * estd(2) + estd("Two") - estd(3)),
    ],
)
def test_dict_agrees_with_expression(prop, as_dict, as_expression):
    a, b = _row(prop, as_dict), _row(prop, as_expression)
    fields = ("est", "se", "lci", "uci", "t", "p_value", "df")
    assert [getattr(a, f) for f in fields] == pytest.approx(
        [getattr(b, f) for f in fields], abs=1e-12, nan_ok=True
    )


def test_named_contrasts_add_up_separately(prop):
    c = prop.contrast({"twice": {2: 1, "Two": 1}, "none": {2: 1, "Two": -1}, "once": {2: 1}})
    got = {r.contrast: (r.est, r.se) for r in c.estimates}
    se = math.sqrt(1 / 12)
    assert got["twice"] == pytest.approx((1.0, 2 * se), abs=1e-12)
    assert got["none"] == pytest.approx((0.0, 0.0), abs=1e-12)
    assert got["once"] == pytest.approx((0.5, se), abs=1e-12)


@pytest.mark.parametrize(
    ("contrast", "est"),
    [
        ({2: 1, "Two": 1}, math.nan),
        ({2: 1, "Two": 0, 1: 1}, math.nan),
        ({2: 1, "Two": -1, 1: 1}, math.nan),
        ({2: 0, "Two": 0, 1: 1}, 2.0),
        ({1: 1, "One": 1}, 4.0),
    ],
    ids=["sum", "zero last", "cancel", "only zeros", "other level"],
)
def test_undefined_estimate_stays_undefined_when_coefficients_cancel(contrast, est):
    # Level 2 has no weight, so its mean is undefined; the mean of level 1 is 2.
    df = pl.DataFrame(
        {
            "x": [1, 1, 2, 2, 3, 3],
            "y": [1.0, 3.0, 5.0, 6.0, 10.0, 14.0],
            "w": [1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        }
    )
    s = svy.Sample(df, svy.Design(wgt="w"))
    s.meta.set_value_labels({"x": LABELS})
    row = _row(s.estimation.mean("y", by="x"), contrast)
    assert row.est == pytest.approx(est, abs=1e-12, nan_ok=True)
    assert math.isnan(row.se) == math.isnan(est)


def test_correlation_pair_in_both_orders():
    df = pl.DataFrame({"a": [1.0, 2.0, 4.0, 10.0], "b": [2.0, 1.0, 5.0, 7.0], "w": [1.0] * 4})
    r = svy.Sample(df, svy.Design(wgt="w")).estimation.corr(("a", "b"))
    row = _row(r, {("a", "b"): 1, ("b", "a"): 1})
    assert row.est == pytest.approx(2 * 30.25 / math.sqrt(48.75 * 22.75), abs=1e-12)
    assert row.se == pytest.approx(2 * r.estimates[0].se, rel=1e-12)


@pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")
def test_imputed_variable():
    df = pl.DataFrame({"x1": [1, 2, 2, 3], "x2": [2, 2, 2, 3], "w": [1.0] * 4})
    s = svy.Sample(df, svy.Design(wgt="w")).imputation.declare("x", y_imputed=["x1", "x2"])
    r = s.estimation.prop("x")
    once, twice = _row(r, {2: 1}), _row(r, {2: 1, "2": 1})
    # Shares 1/2 and 3/4: within = mean(p * (1 - p) / 3), between = 1/32, factor 1 + 1/2.
    total = (1 / 12 + 1 / 16) / 2 + 1.5 / 32
    assert (twice.est, twice.se) == pytest.approx((1.25, 2 * math.sqrt(total)), abs=1e-12)
    assert twice.df == pytest.approx(once.df, rel=1e-12)
