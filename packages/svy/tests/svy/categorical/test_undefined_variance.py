"""A variance that cannot be estimated is NaN in tests and tables, not a standard error of 0."""

import math

import numpy as np
import polars as pl
import pytest

import svy


# Group "b" has no weight in replicate r1, so its mean there is 0/0.
REPLICATES = pl.DataFrame(
    {
        "g": ["a", "a", "a", "b", "b", "b"],
        "c": ["u", "v", "u", "v", "u", "v"],
        "k": ["x", "x", "z", "z", "z", "x"],
        "y": [1.0, 2.0, 4.0, 3.0, 5.0, 9.0],
        "same": [1.0, 2.0, 4.0, 5.0, 5.0, 5.0],
        "w": [1.0] * 6,
        "r1": [1.0, 2.0, 1.0, 0.0, 0.0, 0.0],
        "r2": [1.0, 1.0, 1.0, 2.0, 0.0, 1.0],
        "r3": [0.0, 1.0, 2.0, 1.0, 1.0, 1.0],
    }
)
IN_B = svy.col("g") == "b"

# Bootstrap variance: mean squared deviation of the replicate means from their average.
# Group a: replicate means 9/4, 7/3, 10/3, average 95/36, variance 157/648.
SE_A = math.sqrt(157 / 648)


def _replicate_cat(data=REPLICATES):
    reps = svy.BootstrapWgts(prefix="r", n_reps=3)
    return svy.Sample(data, svy.Design(wgt="w", rep_wgts=reps)).categorical


def _all_nan(row, *names) -> bool:
    return all(math.isnan(getattr(row, n)) for n in names)


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_two_sample_ttest_with_a_group_missing_from_a_replicate(alternative):
    res = _replicate_cat().ttest("y", group="g", method="replication", alternative=alternative)

    a, b = res.estimates
    assert (a.group_level, a.est, a.se) == ("a", pytest.approx(7 / 3), pytest.approx(SE_A))
    assert (b.group_level, b.est, b.n) == ("b", pytest.approx(17 / 3), 3)
    assert _all_nan(b, "se", "cv", "lci", "uci")
    (diff,) = res.tests
    assert (diff.diff, diff.df) == (pytest.approx(10 / 3), 1)
    assert _all_nan(diff, "se", "lci", "uci", "t", "p_value")


def test_one_sample_ttest_by_a_domain_missing_from_a_replicate():
    res = _replicate_cat().ttest("y", by="g", mean_h0=2, method="replication")

    assert res.estimates[0].se == pytest.approx(SE_A)
    assert res.tests[0].t == pytest.approx((7 / 3 - 2) / SE_A)
    assert res.estimates[1].est == pytest.approx(17 / 3)
    assert _all_nan(res.estimates[1], "se", "cv", "lci", "uci")
    assert _all_nan(res.tests[1], "se", "lci", "uci", "t", "p_value")


def test_one_sample_ttest_where_a_replicate_has_no_weight():
    res = _replicate_cat().ttest("y", where=IN_B, method="replication")

    assert res.estimates[0].est == pytest.approx(17 / 3)
    assert _all_nan(res.estimates[0], "se", "cv", "lci", "uci")
    assert _all_nan(res.tests[0], "se", "lci", "uci", "t", "p_value")


def test_a_variance_of_zero_keeps_a_standard_error_of_zero():
    # Every replicate mean of "same" in group b is 5 once r1 has weight there.
    data = REPLICATES.with_columns(r1=pl.lit(1.0))
    b = _replicate_cat(data).ttest("same", group="g", method="replication").estimates[1]

    assert (b.est, b.se, b.lci, b.uci) == (5, 0, 5, 5)


@pytest.mark.parametrize(
    ("scaling", "total"),
    [
        ({"units": "proportion"}, 1),
        ({"units": "percent"}, 100),
        ({"units": "count", "count_total": 60}, 60),
    ],
)
def test_shares_where_a_replicate_has_no_weight(scaling, total):
    table = _replicate_cat().tabulate("c", where=IN_B, method="replication", **scaling)

    assert [c.est for c in table.estimates] == pytest.approx([total / 3, 2 * total / 3])
    assert all(_all_nan(c, "se", "cv", "lci", "uci") for c in table.estimates)


def test_two_way_shares_where_a_replicate_has_no_weight():
    table = _replicate_cat().tabulate("c", "k", where=IN_B, method="replication")

    assert [c.est for c in table.estimates] == pytest.approx([1 / 3] * 3)
    assert all(_all_nan(c, "se", "cv", "lci", "uci") for c in table.estimates)
    assert _all_nan(table.stats.f, "value", "p_value")


def test_a_share_of_one_where_a_replicate_has_no_weight():
    table = _replicate_cat().tabulate("g", where=IN_B, method="replication")

    assert table.estimates[0].est == 1
    assert _all_nan(table.estimates[0], "se", "cv", "lci", "uci")


def test_counts_where_a_replicate_has_no_weight():
    # A total of no weight is 0, not 0/0: u is 0, 0, 1 over the replicates and v is 0, 3, 2.
    table = _replicate_cat().tabulate("c", where=IN_B, units="count", method="replication")

    assert [c.est for c in table.estimates] == [1, 2]
    assert [c.se for c in table.estimates] == pytest.approx([math.sqrt(2) / 3, math.sqrt(14) / 3])


@pytest.mark.parametrize("method", ["taylor", "replication"])
def test_ranktest_with_an_infinite_score(method):
    def score(ranks, n):
        return np.where(ranks == ranks.max(), np.inf, ranks / n)

    data = REPLICATES.with_columns(st=pl.lit(1), psu=pl.int_range(6))
    design = svy.Design(
        stratum="st", psu="psu", wgt="w", rep_wgts=svy.BootstrapWgts(prefix="r", n_reps=3)
    )
    cat = svy.Sample(data, design).categorical
    (row,) = cat.ranktest("y", group="g", score_fn=score, method=method).tests

    assert _all_nan(row, "diff", "se", "lci", "uci", "t", "p_value")


# R survey 4.5, options(survey.lonely.psu = "average"), gives NaN for each of these:
#   s <- subset(svydesign(ids = ~psu, strata = ~st, weights = ~w, data = d), h == 1)
#   svymean(~y, s); svyby(~y, ~g, s, svymean); svyglm(y ~ g, s); svyranktest(y ~ g, s)
#   svymean(~c, s); svytotal(~c, s)
SINGLETONS = pl.DataFrame(
    {
        "st": [1, 1, 1, 1, 2, 2, 3, 3],
        "psu": [1, 1, 2, 2, 3, 3, 4, 4],
        "h": [0, 0, 0, 0, 1, 1, 1, 1],
        "g": ["a", "b"] * 4,
        "c": ["u", "v", "v", "u", "u", "v", "v", "u"],
        "y": [1.0, 2.0, 4.0, 3.0, 5.0, 9.0, 2.0, 7.0],
        "w": [1.0] * 8,
    }
)


class TestScaleWithOnlySingletonStrata:
    WHERE = svy.col("h") == 1

    @pytest.fixture
    def cat(self):
        design = svy.Design(stratum="st", psu="psu", wgt="w", singleton="scale")
        return svy.Sample(SINGLETONS, design).categorical

    def test_one_sample_ttest(self, cat):
        res = cat.ttest("y", where=self.WHERE)

        assert res.estimates[0].est == 5.75
        assert _all_nan(res.estimates[0], "se", "lci", "uci")
        assert _all_nan(res.tests[0], "se", "lci", "uci", "t", "p_value")

    def test_two_sample_ttest(self, cat):
        res = cat.ttest("y", group="g", where=self.WHERE)

        assert [e.est for e in res.estimates] == pytest.approx([3.5, 8])
        assert all(_all_nan(e, "se", "lci", "uci") for e in res.estimates)
        assert res.tests[0].diff == pytest.approx(4.5)
        assert _all_nan(res.tests[0], "se", "lci", "uci", "t", "p_value")

    def test_ranktest(self, cat):
        (row,) = cat.ranktest("y", group="g", where=self.WHERE).tests

        assert row.diff == pytest.approx(0.5)
        assert _all_nan(row, "se", "lci", "uci", "t", "p_value")

    @pytest.mark.parametrize(("units", "est"), [("proportion", 0.5), ("count", 2)])
    def test_tabulate(self, cat, units, est):
        table = cat.tabulate("c", where=self.WHERE, units=units)

        assert [c.est for c in table.estimates] == pytest.approx([est, est])
        assert all(_all_nan(c, "se", "cv", "lci", "uci") for c in table.estimates)

    def test_full_sample_uses_the_other_strata(self, cat):
        # Stratum 1 (PSU totals 3 and 7 less twice the mean 33/8) is the only reference: factor 3.
        psu = np.array([3, 7]) - 2 * 33 / 8
        want = math.sqrt(3 * 2 * ((psu - psu.mean()) ** 2).sum()) / 8

        assert cat.ttest("y").estimates[0].se == pytest.approx(want)
