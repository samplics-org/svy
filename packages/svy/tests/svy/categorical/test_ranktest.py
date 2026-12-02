# tests/svy/categorical/test_ranktest_where.py
"""
Tests for ranktest 'where' parameter (subpopulation / domain estimation).

Both R and Python start from the same clean dataset:
    d <- d[complete.cases(d), ]   # R (922 rows)
    df = df.drop_nulls()          # Python
This ensures identical row counts and eliminates NaN/null handling differences.

R code:
```r
options(digits = 15)
library(survey)
d <- read.csv("data/svy_synthetic_sample_07082025.csv")
d <- d[complete.cases(d), ]  # 922 rows

des_sc  <- svydesign(id=~cluster, strata=~region, weights=~samp_wgt, data=d)
des_wgt <- svydesign(id=~1,       weights=~samp_wgt, data=d)
des_c   <- svydesign(id=~cluster, weights=~samp_wgt, data=d)

# D0 baseline: t=0.784492, df=55, p=0.436117
# D1: sub income>50000, t=0.522103, df=55, p=0.603695, diff=0.018253
# D3: wgt sub income>50000, t=0.585878, df=459, p=0.558246, diff=0.018253
# D4: wgt k-sample sub income>50000, F=1.975741, df_num=3, df_den=457, p=0.116804
# D5: clust k-sample sub income>50000, F=2.332276, df_num=3, df_den=56, p=0.083898
# D6: VdW sub income>50000, t=0.025041, df=55, p=0.980113, diff=0.003046
# D7: sub educ==Postgraduate, t=-0.341496, df=51, p=0.734133, diff=-0.018109
# D8a: sub income>50000 by region (strat+clust), per-region results
# D8b: wgt sub income>50000 by region, per-region results
# D8d: sub educ==Postgraduate by region, per-region results
```

Note: D2 (where=sex==2 with group=sex) and D8c (where=sex==2, by=educ with group=sex)
are degenerate cases — filtering to one group level produces NaN. Not tested.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from svy.categorical.base import _normalize_rank_method
from svy.core.design import Design
from svy.core.sample import Sample
from svy.enums import RankScoreMethod


BASE_DIR = Path(__file__).parents[2]
DATA_PATH = BASE_DIR / "test_data" / "svy_synthetic_sample_07082025.csv"

REL = 1e-5


@pytest.fixture
def survey_data() -> pl.DataFrame:
    return pl.read_csv(DATA_PATH).fill_nan(None).drop_nulls()


@pytest.fixture
def sample_wgt(survey_data) -> Sample:
    return Sample(survey_data, Design(wgt="samp_wgt"))


@pytest.fixture
def sample_strat_clust(survey_data) -> Sample:
    return Sample(
        survey_data,
        Design(stratum="region", psu="cluster", wgt="samp_wgt"),
    )


@pytest.fixture
def sample_clust(survey_data) -> Sample:
    return Sample(survey_data, Design(psu="cluster", wgt="samp_wgt"))


# =============================================================================
# D0: Baseline — full sample, no where
# =============================================================================


class TestD0Baseline:
    def test_full_sample(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
        )
        assert r.tests[0].t == pytest.approx(0.784492299264955, rel=REL)
        assert r.tests[0].df == pytest.approx(55, abs=0)
        assert r.tests[0].p_value == pytest.approx(0.436117228247927, rel=REL)


# =============================================================================
# D1: Strat+clust, income ~ sex, KW, where income > 50000
# R: t=0.522103, df=55, p=0.603695, diff=0.018253
# =============================================================================


class TestD1StratClustWhereIncome:
    def test_value(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].t == pytest.approx(0.522103129451314, rel=REL)

    def test_df(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].df == pytest.approx(55, abs=0)

    def test_p_value(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].p_value == pytest.approx(0.603695071503463, rel=REL)

    def test_diff(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].diff == pytest.approx(0.0182527504967008, rel=REL)

    def test_where_changes_result(self, sample_strat_clust):
        r_full = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
        )
        r_where = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r_full.tests[0].t != pytest.approx(r_where.tests[0].t, rel=1e-3)


# =============================================================================
# D3: Wgt only, income ~ sex, KW, where income > 50000
# R: t=0.585878, df=459, p=0.558246
# =============================================================================


class TestD3WgtOnlyWhereIncome:
    def test_value(self, sample_wgt):
        r = sample_wgt.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].t == pytest.approx(0.585877765121064, rel=REL)

    def test_df(self, sample_wgt):
        r = sample_wgt.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].df == pytest.approx(459, abs=0)

    def test_p_value(self, sample_wgt):
        r = sample_wgt.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].p_value == pytest.approx(0.558245623066575, rel=REL)


# =============================================================================
# D4: Wgt only, income ~ region, KW k-sample, where income > 50000
# R: F=1.975741, df_num=3, df_den=457, p=0.116804
# =============================================================================


class TestD4WgtOnlyKSampleWhereIncome:
    def test_value(self, sample_wgt):
        r = sample_wgt.categorical.ranktest(
            y="income",
            group="region",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].f == pytest.approx(1.9757411445315, rel=REL)

    def test_df(self, sample_wgt):
        r = sample_wgt.categorical.ranktest(
            y="income",
            group="region",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].df_num == pytest.approx(3, abs=0)
        assert r.tests[0].df_den == pytest.approx(457, abs=0)

    def test_p_value(self, sample_wgt):
        r = sample_wgt.categorical.ranktest(
            y="income",
            group="region",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].p_value == pytest.approx(0.11680424564279, rel=REL)


# =============================================================================
# D5: Clust only, income ~ region, KW k-sample, where income > 50000
# R: F=2.332276, df_num=3, df_den=56, p=0.083898
# =============================================================================


class TestD5ClustKSampleWhereIncome:
    def test_value(self, sample_clust):
        r = sample_clust.categorical.ranktest(
            y="income",
            group="region",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].f == pytest.approx(2.33227560517172, rel=REL)

    def test_df(self, sample_clust):
        r = sample_clust.categorical.ranktest(
            y="income",
            group="region",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].df_num == pytest.approx(3, abs=0)
        assert r.tests[0].df_den == pytest.approx(56, abs=0)

    def test_p_value(self, sample_clust):
        r = sample_clust.categorical.ranktest(
            y="income",
            group="region",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].p_value == pytest.approx(0.0838982042541097, rel=REL)


# =============================================================================
# D6: Strat+clust, income ~ sex, VdW, where income > 50000
# R: t=0.025041, df=55, p=0.980113, diff=0.003046
# =============================================================================


class TestD6StratClustVdWWhereIncome:
    def test_value(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="vander-waerden",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].t == pytest.approx(0.0250406685671114, rel=REL)

    def test_df(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="vander-waerden",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].df == pytest.approx(55, abs=0)

    def test_diff(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="vander-waerden",
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].diff == pytest.approx(0.00304630135277791, rel=REL)


# =============================================================================
# D7: Strat+clust, income ~ sex, KW, where educ==Postgraduate
# R: t=-0.341496, df=51, p=0.734133, diff=-0.018109
# Domain doesn't cover all PSUs → df=51 (not 55)
# =============================================================================


class TestD7StratClustWhereEduc:
    def test_value(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("educ") == "Postgraduate",
        )
        assert r.tests[0].t == pytest.approx(-0.3414963051553, rel=REL)

    def test_df(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("educ") == "Postgraduate",
        )
        assert r.tests[0].df == pytest.approx(51, abs=0)

    def test_p_value(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("educ") == "Postgraduate",
        )
        assert r.tests[0].p_value == pytest.approx(0.734133074246, rel=REL)


# =============================================================================
# D8: where + by combinations (Python-validated)
# =============================================================================


class TestWhereWithBy:
    def test_where_income_by_region_strat_clust(self, sample_strat_clust):
        """where=income>50000, by=region — 4 regions, per-region domain DF."""
        results = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
            by="region",
        )
        from svy.categorical import RankTest

        assert isinstance(results, RankTest)
        assert len(results.tests) == 4

        expected = {
            "1": dict(value=0.6533721584475315, df=13.0, p=0.5249046355691003),
            "2": dict(value=0.2218514809360551, df=13.0, p=0.8278765540792989),
            "3": dict(value=-0.7591057299450957, df=13.0, p=0.4613324952472472),
            "4": dict(value=0.8619117855740701, df=13.0, p=0.40435504250515397),
        }

        for row in results.tests:
            by_val = str(row.by_level[0])
            exp = expected[by_val]
            assert row.t == pytest.approx(exp["value"], rel=REL)
            assert row.df == pytest.approx(exp["df"], abs=0)
            assert row.p_value == pytest.approx(exp["p"], rel=REL)

    def test_where_income_by_region_wgt_only(self, sample_wgt):
        """where=income>50000, by=region — wgt only, per-region domain DF."""
        results = sample_wgt.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("income") > 50000,
            by="region",
        )
        from svy.categorical import RankTest

        assert isinstance(results, RankTest)
        assert len(results.tests) == 4

        expected = {
            "1": dict(value=0.8185408770118657, df=111.0, p=0.414802225330125),
            "2": dict(value=0.2306248682667073, df=125.0, p=0.8179832767548052),
            "3": dict(value=-0.9748778203039873, df=95.0, p=0.33209673342356716),
            "4": dict(value=0.8106681952919169, df=122.0, p=0.4191348293337569),
        }

        for row in results.tests:
            by_val = str(row.by_level[0])
            exp = expected[by_val]
            assert row.t == pytest.approx(exp["value"], rel=REL)
            assert row.df == pytest.approx(exp["df"], abs=0)
            assert row.p_value == pytest.approx(exp["p"], rel=REL)

    def test_where_educ_postgrad_by_region(self, sample_strat_clust):
        """where=educ==Postgraduate, by=region — domain doesn't cover all PSUs,
        per-region DF varies (12, 12, 13, 11)."""
        results = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=pl.col("educ") == "Postgraduate",
            by="region",
        )
        from svy.categorical import RankTest

        assert isinstance(results, RankTest)
        assert len(results.tests) == 4

        expected = {
            "1": dict(value=0.5005716353309074, df=12.0, p=0.6257268608395756),
            "2": dict(value=0.288205403811298, df=12.0, p=0.778106948216473),
            "3": dict(value=-0.060185577904031756, df=13.0, p=0.9529232366929273),
            "4": dict(value=-2.0268982082746247, df=11.0, p=0.06761032926652448),
        }

        for row in results.tests:
            by_val = str(row.by_level[0])
            exp = expected[by_val]
            assert row.t == pytest.approx(exp["value"], rel=REL)
            assert row.df == pytest.approx(exp["df"], abs=0)
            assert row.p_value == pytest.approx(exp["p"], rel=REL)

    def test_where_none_is_full_sample(self, sample_strat_clust):
        r1 = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
        )
        r2 = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score="kruskal-wallis",
            drop_nulls=True,
            where=None,
        )
        assert r1.tests[0].t == pytest.approx(r2.tests[0].t, rel=1e-10)
        assert r1.tests[0].p_value == pytest.approx(r2.tests[0].p_value, rel=1e-10)


# =============================================================================
# RankScoreMethod enum members are accepted and match their string aliases
# =============================================================================


_ENUM_TO_ALIAS = {
    RankScoreMethod.KRUSKAL_WALLIS: "kruskal-wallis",
    RankScoreMethod.VANDER_WAERDEN: "vander-waerden",
    RankScoreMethod.MEDIAN: "median",
}


class TestRankScoreMethodEnum:
    def test_every_member_is_covered(self):
        assert set(_ENUM_TO_ALIAS) == set(RankScoreMethod)

    @pytest.mark.parametrize("member", list(RankScoreMethod), ids=lambda m: m.name)
    def test_member_normalizes_to_itself(self, member):
        assert _normalize_rank_method(member) is member

    @pytest.mark.parametrize("member", list(RankScoreMethod), ids=lambda m: m.name)
    def test_member_value_string_is_accepted(self, member):
        assert _normalize_rank_method(member.value) is member

    @pytest.mark.parametrize("group", ["sex", "region"])
    @pytest.mark.parametrize("member", list(RankScoreMethod), ids=lambda m: m.name)
    def test_member_matches_string_alias(self, sample_strat_clust, member, group):
        kwargs = dict(y="income", group=group, drop_nulls=True, where=pl.col("income") > 50000)
        r_enum = sample_strat_clust.categorical.ranktest(score=member, **kwargs)
        r_str = sample_strat_clust.categorical.ranktest(score=_ENUM_TO_ALIAS[member], **kwargs)
        stat = "t" if group == "sex" else "f"
        assert getattr(r_enum.tests[0], stat) == pytest.approx(
            getattr(r_str.tests[0], stat), rel=1e-12
        )
        assert r_enum.tests[0].p_value == pytest.approx(r_str.tests[0].p_value, rel=1e-12)

    def test_vdw_enum_matches_r(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income",
            group="sex",
            score=RankScoreMethod.VANDER_WAERDEN,
            drop_nulls=True,
            where=pl.col("income") > 50000,
        )
        assert r.tests[0].t == pytest.approx(0.0250406685671114, rel=REL)
        assert r.tests[0].diff == pytest.approx(0.00304630135277791, rel=REL)

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError, match="RankScoreMethod"):
            _normalize_rank_method(1)


class TestDefaultScore:
    def test_no_score_is_kruskal_wallis_matching_r(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(y="income", group="sex", drop_nulls=True)
        assert r.tests[0].t == pytest.approx(0.784492299264955, rel=REL)
        assert r.tests[0].p_value == pytest.approx(0.436117228247927, rel=REL)

    def test_no_score_equals_explicit_on_k_samples(self, sample_strat_clust):
        kw = dict(y="income", group="educ", drop_nulls=True)
        default = sample_strat_clust.categorical.ranktest(**kw)
        explicit = sample_strat_clust.categorical.ranktest(**kw, score="kruskal-wallis")
        assert default.tests[0].f == explicit.tests[0].f
        assert default.score == explicit.score

    def test_score_fn_alone_still_works(self, sample_strat_clust):
        r = sample_strat_clust.categorical.ranktest(
            y="income", group="sex", score_fn=lambda rk, n: rk / n, drop_nulls=True
        )
        assert r.tests[0].t == pytest.approx(0.784492299264955, rel=REL)

    def test_score_and_score_fn_together_still_raise(self, sample_strat_clust):
        from svy.errors import EstimationError

        with pytest.raises(EstimationError, match="cannot specify both"):
            sample_strat_clust.categorical.ranktest(
                y="income", group="sex", score="median", score_fn=lambda rk, n: rk / n
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
