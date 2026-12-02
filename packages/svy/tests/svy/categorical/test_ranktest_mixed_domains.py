"""by= domains comparing three groups and two groups give an F row and a t row, each matching R."""

import numpy as np
import polars as pl
import pytest

import svy


@pytest.fixture(scope="module")
def result():
    rng = np.random.default_rng(5)
    n = 120
    df = pl.DataFrame(
        {
            "y": rng.normal(10, 2, n),
            "k": np.tile([1, 2, 3], n // 3),
            "a": np.repeat(["p", "q"], n // 2),
            "w": rng.uniform(1, 2, n),
        }
    )
    s = svy.Sample(df, svy.Design(wgt="w"))
    # Domain q keeps levels 1 and 2 of k only.
    drop = (svy.col("a") == "q") & (svy.col("k") == 3)
    return s.categorical.ranktest("y", group="k", by="a", where=~drop)


def test_three_group_domain_matches_r(result):
    p = result.tests[0]
    # R: svyranktest(y ~ factor(k), subset(des, keep & a == "p")); chisq 2.6546384581902647 on 2 df.
    assert (p.by_level, p.levels, p.diff) == (("p",), (1, 2, 3), None)
    assert p.f * p.df_num == pytest.approx(2.6546384581902647, rel=1e-9)
    assert p.df_num == 2
    assert p.p_value == pytest.approx(0.27325818188977979, rel=1e-9)


def test_two_group_domain_matches_r(result):
    q = result.tests[1]
    # R: svyranktest(y ~ factor(k), subset(des, keep & a == "q")).
    assert (q.by_level, q.levels, q.f) == (("q",), (1, 2), None)
    assert q.diff == pytest.approx(0.0085567098768666063, rel=1e-9)
    assert q.t == pytest.approx(0.091343208069469953, rel=1e-9)
    assert q.df == 38
    assert q.p_value == pytest.approx(0.92769971255374784, rel=1e-9)


def test_frame_carries_both_tests_columns(result):
    frame = result.to_polars()
    assert {"est", "t", "df", "f", "df_num", "df_den"} <= set(frame.columns)
    assert frame["f"].null_count() == 1 and frame["t"].null_count() == 1
