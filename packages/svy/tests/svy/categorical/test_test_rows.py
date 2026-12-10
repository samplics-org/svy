"""A t-test and a rank test are one result each, with a row of tests per domain; they save as svy-result/1.0."""

import json
import math

import numpy as np
import polars as pl
import pytest

import svy

from svy.categorical import RankTest, RankTestRow, TTest, TTestEst, TTestRow
from svy.errors import Code, SerializationError, UnknownNameError
from svy.serialize import SCHEMA_VERSION, from_dict, from_json, to_dict, to_json, to_polars


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(5)
    n = 120
    df = pl.DataFrame(
        {
            "y": rng.normal(10.0, 2.0, n),
            "g": np.tile([1, 2], n // 2),
            "k": np.tile([1, 2, 3], n // 3),
            "a": np.repeat(["p", "q"], n // 2),
            "b": np.tile(np.repeat(["x", "z"], 3), n // 6),
            "w": rng.uniform(1.0, 2.0, n),
        }
    )
    s = svy.Sample(df, svy.Design(wgt="w"))
    s.meta.set_value_labels({"g": {1: "Men", 2: "Women"}, "a": {"p": "Pea", "q": "Queue"}})
    return s


@pytest.fixture
def srs():
    return svy.Sample(pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}))


# ---- shape ----------------------------------------------------------------------


def test_one_sample_test_by_hand(srs):
    t = srs.categorical.ttest("y", mean_h0=3)
    assert type(t) is TTest and t.groups is None and t.by is None
    (row,) = t.tests
    (est,) = t.estimates
    # Mean 3.5; s^2 = 17.5 / 5; with-replacement SE = sqrt(s^2 / 6); df = degf - 1, as R's svyttest.
    se = math.sqrt(3.5 / 6)
    assert type(row) is TTestRow and type(est) is TTestEst
    assert (est.est, row.diff) == pytest.approx((3.5, 0.5))
    assert (row.se, row.t, row.df) == pytest.approx((se, 0.5 / se, 4))
    assert row.by_level is None and est.group_level is None


def test_two_group_test_has_an_estimate_per_group(sample):
    t = sample.categorical.ttest("y", group="g")
    assert (t.groups.var, t.groups.levels, t.groups.labels) == ("g", (1, 2), ("Men", "Women"))
    assert [e.group_level for e in t.estimates] == [1, 2]
    (row,) = t.tests
    # Second level minus first, as R's svyttest coefficient.
    assert row.diff == pytest.approx(t.estimates[1].est - t.estimates[0].est)


@pytest.mark.parametrize("by", ["a", ["a", "b"]], ids=["one", "two"])
def test_by_domains_are_rows(sample, by):
    t = sample.categorical.ttest("y", group="g", by=by)
    names = (by,) if isinstance(by, str) else tuple(by)
    assert t.by == names
    levels = [r.by_level for r in t.tests]
    expected = (
        [("p",), ("q",)] if len(names) == 1 else [("p", "x"), ("p", "z"), ("q", "x"), ("q", "z")]
    )
    assert levels == expected
    assert [e.by_level for e in t.estimates] == [lv for lv in expected for _ in (1, 2)]


def test_a_domain_row_is_the_test_on_that_domain(sample):
    by = sample.categorical.ttest("y", group="g", by="a")
    alone = sample.categorical.ttest("y", group="g", where=svy.col("a") == "q")
    assert by.tests[1].t == pytest.approx(alone.tests[0].t, rel=1e-12)
    assert by.tests[1].p_value == pytest.approx(alone.tests[0].p_value, rel=1e-12)


def test_rank_tests_fill_the_columns_of_the_test_that_ran(sample):
    two = sample.categorical.ranktest("y", group="g")
    k = sample.categorical.ranktest("y", group="k")
    (r2,) = two.tests
    (rk,) = k.tests
    assert type(two) is RankTest and type(r2) is RankTestRow
    assert r2.f is None and None not in (r2.diff, r2.t, r2.df)
    assert rk.diff is None and rk.t is None and (rk.df_num, rk.levels) == (2.0, (1, 2, 3))
    assert "f" not in two.to_polars().columns and "est" in two.to_polars().columns
    assert "est" not in k.to_polars().columns and "f" in k.to_polars().columns


def test_domains_comparing_other_levels_say_which(sample):
    drop = ((svy.col("a") == "p") & (svy.col("k") == 1)) | (
        (svy.col("a") == "q") & (svy.col("k") == 3)
    )
    r = sample.categorical.ranktest("y", group="k", by="a", where=~drop)
    p, q = r.tests
    assert (r.levels, p.levels, q.levels) == ((1, 2, 3), (2, 3), (1, 2))
    shown = r.__plain_str__()
    assert "Groups: k (3 levels)" in shown
    assert "k = [3 - 2]" in shown and "k = [2 - 1]" in shown


@pytest.mark.parametrize(
    "kw, score",
    [
        ({}, "kruskal-wallis"),
        ({"score": "vander-waerden"}, "vander-waerden"),
        ({"score": "median"}, "median"),
    ],
)
def test_score_holds_the_score_name(sample, kw, score):
    r = sample.categorical.ranktest("y", group="g", **kw)
    assert r.score == score
    assert r.to_polars()["score"].to_list() == [score]


def test_a_score_function_is_named_by_its_name(sample):
    def ranks(r, n):
        return r / n

    assert sample.categorical.ranktest("y", group="g", score_fn=ranks).score == "ranks"


# ---- print ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        lambda s: s.categorical.ttest("y", group="g", by="a"),
        lambda s: s.categorical.ranktest("y", group="g", by="a"),
    ],
    ids=["ttest", "ranktest"],
)
def test_style_prints_codes(sample, build):
    res = build(sample)
    shown, coded = res.__plain_str__(), res.style(use_labels=False).__plain_str__()
    assert "[Women - Men]" in shown and "a = Pea" in shown
    assert "[2 - 1]" in coded and "a = p " in coded and "Pea" not in coded
    assert res._use_labels is None


def test_style_refuses_a_non_bool(sample):
    with pytest.raises(TypeError) as e:
        sample.categorical.ttest("y", group="g").style(use_labels="no")
    assert e.value.code == Code.INVALID_TYPE and e.value.param == "use_labels"


def test_style_reaches_the_frame(sample):
    t = sample.categorical.ttest("y", group="g", by="a").style(use_labels=False)
    assert "a_label" not in t.to_polars().columns
    assert "a_label" in t.to_polars(use_labels=True).columns


# ---- old names ------------------------------------------------------------------


@pytest.mark.parametrize(
    "get, says",
    [
        (lambda s: s.categorical.ttest("y").stats, "Use tests: a row per domain"),
        (lambda s: s.categorical.ttest("y").diff, "Use tests: a row per domain"),
        (lambda s: s.categorical.ttest("y", by="a").results, "Use tests and estimates"),
        (lambda s: s.categorical.ranktest("y", group="g").method_name, "Use score."),
        (lambda s: s.categorical.ranktest("y", group="g").group_var, "Use group."),
        (lambda s: s.categorical.ranktest("y", group="g").group_levels, "Use levels."),
        (lambda s: s.categorical.ranktest("y", group="g").groups, "Use group and levels."),
        (lambda s: s.categorical.ranktest("y", group="g").estimates, "Use tests: a rank test"),
        (lambda s: svy.categorical.TTestOneGroup, "Use svy.categorical.TTest."),
        (lambda s: svy.categorical.TTestByResult, "Use svy.categorical.TTest: by= domains"),
        (lambda s: svy.categorical.RankTestKSample, "Use svy.categorical.RankTest."),
        (lambda s: svy.TTestTwoGroups, "Use svy.categorical.TTest."),
    ],
)
def test_old_names_point_to_the_new(sample, get, says):
    with pytest.raises(UnknownNameError) as e:
        get(sample)
    assert e.value.detail.startswith(says)


# ---- svy-result/1.0 -------------------------------------------------------------


def test_the_saved_formats_are_1_0():
    assert SCHEMA_VERSION == "svy-result/1.0"
    assert svy.serialize.DESIGN_SCHEMA_VERSION == "svy-design/1.0"


@pytest.mark.parametrize(
    "build, kind",
    [
        (lambda s: s.categorical.ttest("y", mean_h0=10), "ttest"),
        (lambda s: s.categorical.ttest("y", group="g", by=["a", "b"]), "ttest"),
        (lambda s: s.categorical.ranktest("y", group="k", by="a"), "ranktest"),
    ],
)
def test_tests_save_as_one_kind(sample, build, kind):
    res = build(sample)
    data = from_json(to_json(res))
    assert data.kind == kind
    assert to_polars(data).equals(res.to_polars())


def test_saved_fields_take_their_1_0_names(sample):
    est = json.loads(to_json(sample.estimation.quantile("y", p=0.5, where=svy.col("g") == 1)))
    assert {"variance", "where", "quantile_rule"} <= est.keys()
    assert not {"method", "where_clause", "q_method"} & est.keys()
    assert "p" in est["estimates"][0] and "prob" not in est["estimates"][0]
    table = json.loads(to_json(sample.categorical.tabulate("a", "g")))
    assert {"row", "col", "row_levels", "col_levels"} <= table.keys() and "type" not in table
    pred = json.loads(to_json(sample.glm.continuous("y", x=["k"]).predict(sample.data.head(2))))
    assert "est" in pred and "yhat" not in pred


@pytest.mark.parametrize("version", ["svy-result/0.13", "svy-result/0.2"])
def test_a_0_x_payload_is_refused(sample, version):
    payload = to_dict(sample.estimation.mean("y"))
    payload["schema_version"] = version
    with pytest.raises(SerializationError) as e:
        from_dict(payload)
    assert e.value.code == Code.PAYLOAD_SCHEMA_MISMATCH
    assert "by svy before 2026.0" in e.value.detail
    assert "svy < 2026.0" in e.value.hint


def test_another_major_names_no_release(sample):
    payload = to_dict(sample.estimation.mean("y"))
    payload["schema_version"] = "svy-result/2.0"
    with pytest.raises(SerializationError) as e:
        from_dict(payload)
    assert "2026.0" not in e.value.detail
