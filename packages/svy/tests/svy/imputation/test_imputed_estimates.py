# tests/svy/imputation/test_imputed_estimates.py
"""Estimates that use an imputed variable.

Estimates and standard errors come from R (scripts/gen_r_imputed_reference.R).
The data are simulated: 5 strata of 4 PSUs, ``pv1``-``pv5`` five imputations of
a score, ``hi1``-``hi5`` whether each reaches 520.
"""

import json
import math

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from scipy import stats

import svy

from svy.errors import DataError, EstimationError
from svy.serialize import from_json, to_json, to_polars


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

HERE = Path(__file__).parent
DATA = pl.read_csv(HERE.parents[1] / "test_data" / "plausible_values_24122026.csv")
R = json.loads((HERE / "imputed_r_reference.json").read_text())
DESIGN = svy.Design(stratum="st", psu="psu", wgt="w")
PV = [f"pv{i}" for i in range(1, 6)]
HI = [f"hi{i}" for i in range(1, 6)]


@pytest.fixture
def plain():
    return svy.Sample(DATA, DESIGN)


@pytest.fixture
def sample(plain):
    return plain.imputation.declare("pv", y_imputed=PV).imputation.declare("hi", y_imputed=HI)


def _rubin(runs):
    """Rubin's rules and Barnard and Rubin's df, written out for one estimate."""
    m = len(runs)
    est = np.mean([r.est for r in runs])
    within = np.mean([r.se**2 for r in runs])
    between = np.var([r.est for r in runs], ddof=1)
    total = within + (1 + 1 / m) * between
    lam = (1 + 1 / m) * between / total
    complete = min(r.df for r in runs)
    old = (m - 1) / lam**2
    observed = (complete + 1) / (complete + 3) * complete * (1 - lam)
    df = old * observed / (old + observed)
    r = (1 + 1 / m) * between / within
    return est, math.sqrt(total), df, (r + 2 / (df + 3)) / (1 + r)


def _check(result, reference):
    assert [p.est for p in result.estimates] == pytest.approx(reference["est"], rel=1e-10)
    assert [p.se for p in result.estimates] == pytest.approx(reference["se"], rel=1e-8)


# ── Against R ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "call"),
    [
        ("mean", lambda e: e.mean("pv")),
        ("mean_by_g", lambda e: e.mean("pv", by="g")),
        ("total", lambda e: e.total("pv")),
        ("prop", lambda e: e.prop("hi")),
        ("ratio", lambda e: e.ratio("pv", "x")),
        ("mean_x_by_hi", lambda e: e.mean("x", by="hi")),
        ("mean_x_where_pv", lambda e: e.mean("x", where=svy.col("pv") > 520)),
    ],
)
def test_matches_r(sample, name, call):
    _check(call(sample.estimation), R[name])


def test_jackknife_matches_r(sample):
    result = sample.weighting.create_jk_wgts().estimation.mean("pv", method="replication")
    _check(result, R["mean_jackknife"])
    assert result.variance == "Jackknife + MI"


def test_quantiles_match_r(sample):
    results = sample.estimation.quantile("pv", p=(0.25, 0.5))
    assert [r.estimates[0].est for r in results] == pytest.approx(R["quantiles"]["est"])
    assert [r.estimates[0].se for r in results] == pytest.approx(R["quantiles"]["se"], rel=1e-8)
    assert sample.estimation.median("pv").estimates[0].se == pytest.approx(R["quantiles"]["se"][1])


def test_contrasts_match_r(sample):
    by_g = sample.estimation.mean("pv", by="g")
    result = by_g.contrast(
        {"difference": svy.estd(2) - svy.estd(1), "ratio": svy.estd(2) / svy.estd(1)}
    )
    for row, reference in zip(result.estimates, (R["difference"], R["ratio_of_means"])):
        assert row.est == pytest.approx(reference["est"][0], rel=1e-10)
        assert row.se == pytest.approx(reference["se"][0], rel=1e-8)


# ── Degrees of freedom, intervals and missing information ────────────────────


@pytest.mark.parametrize(
    "call",
    [
        lambda e, y: e.mean(y),
        lambda e, y: e.total(y, by="g"),
        lambda e, y: e.ratio(y, "x"),
        lambda e, y: e.cov((y, "x")),
        lambda e, y: e.median(y),
    ],
    ids=["mean", "total by", "ratio", "cov", "median"],
)
def test_df_interval_and_fmi_follow_the_published_rules(plain, sample, call):
    runs = [call(plain.estimation, c).estimates for c in PV]
    for i, row in enumerate(call(sample.estimation, "pv").estimates):
        est, se, df, fmi = _rubin([r[i] for r in runs])
        half = stats.t.ppf(0.975, df) * se
        assert (row.est, row.se, row.df, row.fmi) == pytest.approx((est, se, df, fmi), rel=1e-9)
        assert (row.lci, row.uci) == pytest.approx((est - half, est + half), rel=1e-9)
        assert row.cv == pytest.approx(se / est)


def test_a_proportion_keeps_its_logit_interval(plain, sample):
    runs = [plain.estimation.prop(c).estimates for c in HI]
    row = sample.estimation.prop("hi", alpha=0.1).estimates[1]
    est, se, df, _ = _rubin([r[1] for r in runs])
    half = stats.t.ppf(0.95, df) * se / (est * (1 - est))
    center = math.log(est / (1 - est))
    expected = [1 / (1 + math.exp(-(center + s * half))) for s in (-1, 1)]
    assert [row.lci, row.uci] == pytest.approx(expected, rel=1e-9)


def test_a_correlation_keeps_its_fisher_interval(plain, sample):
    runs = [plain.estimation.corr((c, "x")).estimates for c in PV]
    row = sample.estimation.corr(("pv", "x")).estimates[0]
    est, se, df, _ = _rubin([r[0] for r in runs])
    half = stats.t.ppf(0.975, df) * se / (1 - est**2)
    expected = [math.tanh(math.atanh(est) + s * half) for s in (-1, 1)]
    assert [row.lci, row.uci] == pytest.approx(expected, rel=1e-9)


def test_each_contrast_has_its_own_df(plain, sample):
    diff = svy.estd(2) - svy.estd(1)
    # The contrast's df is the whole design's, 20 PSUs less 5 strata.
    runs = [plain.estimation.mean(c, by="g").contrast(diff).estimates[0] for c in PV]
    assert {r.df for r in runs} == {15.0}
    result = sample.estimation.mean("pv", by="g").contrast(
        {"diff": diff, "ratio": svy.estd(2) / svy.estd(1)}
    )
    est, se, df, _ = _rubin(runs)
    row = result.estimates[0]
    assert (row.est, row.se, row.df) == pytest.approx((est, se, df), rel=1e-9)
    assert row.p_value == pytest.approx(2 * stats.t.sf(est / se, df), rel=1e-9)
    assert row.uci == pytest.approx(est + stats.t.ppf(0.975, df) * se, rel=1e-9)
    assert result.df == min(r.df for r in result.estimates)
    text = str(result)
    assert "df=" not in text and f"{row.df:g}" in text


@pytest.mark.parametrize("ci_method", ["logit", "wilson", "korn-graubard"])
def test_almost_no_df_gives_the_whole_range(plain, ci_method):
    # Everyone is "a" in one imputation and nearly no one in the other.
    d = DATA.with_columns(
        a1=pl.lit("a"),
        a2=pl.when(pl.int_range(pl.len()) < 1).then(pl.lit("a")).otherwise(pl.lit("b")),
    )
    s = svy.Sample(d, DESIGN).imputation.declare("a", y_imputed=["a1", "a2"])
    row = s.estimation.prop("a", ci_method=ci_method).estimates[0]
    assert 0 < row.df < 0.1
    assert (row.lci, row.uci) == pytest.approx((0.0, 1.0), abs=1e-12)


# ── Which imputations are used ───────────────────────────────────────────────


def test_two_imputed_variables_are_matched_imputation_by_imputation(plain, sample):
    runs = [plain.estimation.mean(p, by=h).estimates for p, h in zip(PV, HI)]
    result = sample.estimation.mean("pv", by="hi").estimates
    for i, row in enumerate(result):
        est, se, df, fmi = _rubin([r[i] for r in runs])
        assert (row.est, row.se, row.df, row.fmi) == pytest.approx((est, se, df, fmi), rel=1e-9)
        assert row.n == min(r[i].n for r in runs)


def test_an_estimate_without_imputed_variables_is_unchanged(plain, sample):
    before, after = plain.estimation.mean("x", by="g"), sample.estimation.mean("x", by="g")
    assert after.to_polars().equals(before.to_polars())
    assert after.to_dicts() == before.to_dicts()
    assert to_json(after) == to_json(before)
    assert after.to_polars(tidy=False).equals(before.to_polars(tidy=False))


def test_a_list_combines_only_the_imputed_members(plain, sample):
    pv, x = sample.estimation.mean(["pv", "x"])
    assert pv.estimates[0].se == pytest.approx(R["mean"]["se"][0])
    assert x.to_polars().equals(plain.estimation.mean("x").to_polars())


def test_names_given_as_an_iterator(sample):
    pv, x = sample.estimation.mean(c for c in ("pv", "x"))
    assert (pv.variance, x.variance) == ("Taylor + MI", "Taylor")


def test_identical_imputations_equal_one_column(plain):
    s = plain.wrangling.mutate({"x2": svy.col("x")}).imputation.declare("z", y_imputed=["x", "x2"])
    one, both = plain.estimation.mean("x", by="g"), s.estimation.mean("z", by="g")
    for a, b in zip(one.estimates, both.estimates):
        assert (b.est, b.se, b.lci, b.uci, b.df) == (a.est, a.se, a.lci, a.uci, a.df)
        assert b.fmi == 0.0


def test_the_order_of_the_imputations_does_not_matter(plain, sample):
    reverse = plain.imputation.declare("pv", y_imputed=PV[::-1]).estimation.mean("pv", by="g")
    for a, b in zip(sample.estimation.mean("pv", by="g").estimates, reverse.estimates):
        assert (a.est, a.se, a.df) == pytest.approx((b.est, b.se, b.df), rel=1e-12)


def test_the_incomplete_variable_may_carry_the_name(plain):
    d = DATA.with_columns(
        score=pl.when(pl.col("g") == 1).then("pv1"),
        s1=pl.col("pv1"),
        s2=pl.when(pl.col("g") == 1).then("pv1").otherwise("pv2"),
    )
    s = svy.Sample(d, DESIGN).imputation.declare("score", y_imputed=["s1", "s2"])
    observed, imputed = s.estimation.mean("score", by="g").estimates
    assert observed.fmi == 0.0
    assert observed.se == plain.estimation.mean("pv1", by="g").estimates[0].se
    assert imputed.fmi > 0


def test_estimating_leaves_the_sample_alone(sample):
    before = sample.data.clone()
    sample.estimation.mean("pv", by="hi")
    assert sample.data.equals(before)
    assert "pv" not in sample.data.columns and "pv" not in sample.meta


# ── Levels and domains missing from an imputation ────────────────────────────


@pytest.fixture
def uneven():
    """``z`` is 2 for g=2; for g=1 it is 3 in the first imputation and 1 in the second."""
    d = DATA.with_columns(
        z1=pl.when(pl.col("g") == 1).then(3).otherwise(2),
        z2=pl.when(pl.col("g") == 1).then(1).otherwise(2),
    )
    return svy.Sample(d, DESIGN).imputation.declare("z", y_imputed=["z1", "z2"])


def test_a_category_nobody_has_counts_as_zero(uneven, plain):
    share = plain.estimation.prop("g").estimates[0]
    rows = uneven.estimation.prop("z").estimates
    assert [p.y_level for p in rows] == [1, 2, 3]
    assert [p.est for p in rows] == pytest.approx([share.est / 2, 1 - share.est, share.est / 2])
    # W is half the variance of the share, and B half its square.
    se = math.sqrt(share.se**2 / 2 + 1.5 * share.est**2 / 2)
    assert rows[0].se == pytest.approx(se)


@pytest.mark.parametrize(
    ("call", "domain", "imputation"),
    [
        (lambda e: e.mean("x", by="z"), "z=1", 1),
        (lambda e: e.prop("g", by="z"), "z=1", 1),
        (lambda e: e.median("x", by="z"), "z=1", 1),
        (lambda e: e.mean("x", where=svy.col("z") == 3), "where=", 2),
    ],
    ids=["mean", "prop", "median", "where"],
)
def test_a_domain_nobody_is_in_raises(uneven, call, domain, imputation):
    with pytest.raises(EstimationError, match=f"imputation {imputation}") as err:
        call(uneven.estimation)
    assert err.value.code == "IMPUTATION_DOMAIN_ABSENT"
    assert domain in err.value.detail


def test_the_total_of_an_empty_domain_is_zero(uneven, plain):
    full = plain.estimation.total("x", where=svy.col("g") == 1).estimates[0]
    by = uneven.estimation.total("x", by="z").estimates[2]
    where = uneven.estimation.total("x", where=svy.col("z") == 3).estimates[0]
    se = math.sqrt(full.se**2 / 2 + 1.5 * full.est**2 / 2)
    for row in (by, where):
        assert (row.est, row.se) == pytest.approx((full.est / 2, se))
        assert math.isnan(row.lci) and math.isnan(row.uci)


# ── Refusals ─────────────────────────────────────────────────────────────────


def test_design_effects_are_refused(sample):
    with pytest.raises(EstimationError, match="simple random sample") as err:
        sample.estimation.mean("pv", deff="wr")
    assert err.value.code == "IMPUTATION_DEFF_UNDEFINED"
    assert sample.estimation.mean("x", deff="wr").estimates[0].deff > 0


def test_different_numbers_of_imputations_are_refused(plain):
    s = plain.imputation.declare("pv", y_imputed=PV).imputation.declare("hi", y_imputed=HI[:3])
    with pytest.raises(DataError, match="'pv' has 5, 'hi' has 3") as err:
        s.estimation.mean("pv", by="hi")
    assert err.value.code == "IMPUTATION_COUNT_MISMATCH"
    assert s.estimation.mean("pv").variance == "Taylor + MI"


def test_contrasts_of_an_imputed_correlation_matrix_are_refused(sample):
    with pytest.raises(EstimationError, match="no covariance"):
        sample.estimation.corr(["pv", "x", "w"]).contrast({0: 1, 1: -1})


# ── What the result says ─────────────────────────────────────────────────────


def test_the_result_says_it_combines_imputations(sample):
    result = sample.estimation.mean("pv")
    frame = result.to_polars()
    assert frame["variance"].to_list() == ["Taylor + MI"]
    assert frame.columns[frame.columns.index("df") + 1] == "fmi"
    assert "TAYLOR + MI, imputations=5" in str(result)
    assert "fmi" not in str(result)
    assert "imputations=5" in str(sample.estimation.quantile("pv", p=(0.25, 0.5)))


def test_a_saved_result_reads_back_as_the_same_table(sample):
    result = sample.estimation.mean("pv", by="hi")
    assert to_polars(from_json(to_json(result))).equals(result.to_polars())


def test_levels_take_the_labels_of_the_first_imputation(sample):
    sample.meta.set_value_labels({"hi1": {0: "below", 1: "at or above"}})
    frame = sample.estimation.prop("hi").to_polars()
    assert frame["hi_label"].to_list() == ["below", "at or above"]


def test_a_finding_is_reported_once():
    # The domain keeps one PSU of stratum 1, which every imputation finds.
    d = DATA.with_columns(a=(pl.col("st") > 1) | (pl.col("psu") == 11))
    s = svy.Sample(d, DESIGN).imputation.declare("pv", y_imputed=PV)
    result = s.estimation.mean("pv", where=svy.col("a"))
    assert [f.code for f in result.findings] == ["DOMAIN_SINGLETON_PSU"]
    assert [f.code for f in s.warnings] == ["DOMAIN_SINGLETON_PSU"]


def test_the_findings_of_an_ordinary_member_reach_the_sample(sample):
    s = sample.wrangling.mutate({"all": svy.lit(1)})
    hi, everyone = s.estimation.prop(["hi", "all"])
    assert hi.findings == []
    assert [f.code for f in everyone.findings] == ["PROP_CI_BOUNDARY"]
    assert [f.code for f in s.warnings] == ["PROP_CI_BOUNDARY"]


def test_an_undefined_interval_is_reported_for_the_combined_estimate_only(uneven):
    # For g=1, z=3 has share 1 in the first imputation, 0 in the second and 0.5 combined.
    (finding,) = uneven.estimation.prop("z", by="g").findings
    assert finding.code == "PROP_CI_BOUNDARY"
    assert "z=2 in g=2 (p=1)" in finding.detail
    assert "z=3 in g=1" not in finding.detail
