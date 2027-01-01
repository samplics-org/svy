# tests/svy/metadata/test_labels_of_equal_numbers.py
"""In a result with both "01" and "1", the label of "1" is not shown for "01"."""

from __future__ import annotations

import polars as pl
import pytest

import svy


KEYS = {"text": {"1": "One"}, "integer": {1: "One"}, "float": {1.0: "One"}}


def _sample(x, labels) -> svy.Sample:
    n = len(x)
    df = pl.DataFrame(
        {
            "x": x,
            "y": [float(i % 5) for i in range(n)],
            "g": ["a", "b"] * (n // 2),
            "w": [1.0] * n,
        }
    )
    s = svy.Sample(df, svy.Design(wgt="w"))
    s.meta.set_value_labels({"x": labels})
    return s


@pytest.fixture(params=list(KEYS))
def both(request) -> svy.Sample:
    """A quarter of the rows are "01", half "1" and a quarter "10"; only "1" has a label."""
    return _sample(["01", "1", "1", "10"] * 4, KEYS[request.param])


def _label_rows(result) -> list[tuple]:
    return result.to_polars(use_labels=True).select("x", "x_label", "est").rows()


def _printed(result) -> list[str]:
    return [line.split()[0] for line in result.__plain_str__().splitlines() if "0." in line]


SHARES = [("01", "01", 0.25), ("1", "One", 0.5), ("10", "10", 0.25)]


def test_proportions(both):
    est = both.estimation.prop("x")
    assert _label_rows(est) == SHARES
    assert _printed(est) == ["01", "One", "10"]
    assert est.keys(labels=True) == ["01", "One", "10"]


def test_domains(both):
    est = both.estimation.mean("y", by=["g", "x"])
    frame = est.to_polars(use_labels=True)
    assert set(frame.select("x", "x_label").rows()) == {("01", "01"), ("1", "One"), ("10", "10")}


def test_contrast_by_label():
    est = _sample(["1", "1", "1.0", "10"], {"1": "One"}).estimation.prop("x")
    assert est.contrast({"One": 1, "1.0": -1}).to_polars()["est"].to_list() == [0.25]


def test_tables(both):
    t = both.categorical.tabulate("x")
    assert _label_rows(t) == SHARES
    assert t.crosstab().rows() == [("01", 0.25), ("One", 0.5), ("10", 0.25)]
    assert _printed(t) == ["01", "One", "10"]
    assert both.categorical.tabulate("g", "x").crosstab().columns == ["g", "01", "One", "10"]


def test_ttest_and_ranktest(both):
    ranks = both.categorical.ranktest("y", group="x")
    assert (ranks.levels, ranks.level_labels) == (("01", "1", "10"), ("01", "One", "10"))
    two = both.categorical.ttest("y", group="x", where=pl.col("x") != "10").groups
    assert (two.levels, two.labels) == (("01", "1"), ("01", "One"))


def test_models(both):
    fit = both.glm.continuous(y="y", x=[svy.Cat("x")])
    assert [c.label for c in fit.coefs[1:]] == ["x_One", "x_10"]
    by_label = both.glm.continuous(y="y", x=[svy.Cat("x", ref="One")])
    by_code = both.glm.continuous(y="y", x=[svy.Cat("x", ref="1")])
    assert [c.est for c in by_label.coefs] == [c.est for c in by_code.coefs]
    assert [c.label for c in by_label.coefs[1:]] == ["x_01", "x_10"]


@pytest.mark.parametrize("labels", KEYS.values(), ids=KEYS)
@pytest.mark.parametrize(
    "codes, shown",
    [
        (["01", "02"], ["One", "02"]),
        (["1.0", "2"], ["One", "2"]),
        (["01", "001"], ["One", "One"]),
        ([1, 2], ["One", "2"]),
        ([1.0, 2.0], ["One", "2.0"]),
        ([True, False], ["One", "false"]),
    ],
    ids=["zeros", "decimal text", "two spellings, no 1", "integers", "floats", "booleans"],
)
def test_a_code_still_finds_the_label_of_its_number(codes, shown, labels):
    est = _sample(codes * 4, labels).estimation.prop("x")
    found = dict(est.to_polars(use_labels=True).select("x", "x_label").rows())
    assert [found[c] for c in codes] == shown


@pytest.mark.parametrize("labels", [None, {"10": "Ten"}], ids=["no labels", "one label"])
def test_codes_without_a_label_are_shown_as_held(labels):
    est = _sample(["01", "02", "01", "10"], labels or {}).estimation.prop("x")
    shown = ["01", "02", "Ten" if labels else "10"]
    assert est.keys(labels=True) == shown
    assert _printed(est) == shown


def test_a_labelled_code_keeps_its_own_label():
    est = _sample(["01", "1", "1", "10"], {"01": "Alabama", "1": "One"}).estimation.prop("x")
    assert est.keys(labels=True) == ["Alabama", "One", "10"]
