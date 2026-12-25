# tests/svy/imputation/test_imputed_categorical.py
"""Tables and tests that use an imputed variable.

Estimates, standard errors, degrees of freedom and the joint tests come from R
(scripts/gen_r_imputed_categorical_reference.R). What R does not give is worked
out here from one run per imputation. The data are those of
test_imputed_estimates.py.
"""

import json
import math

from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal
from scipy import stats

import svy

from svy.errors import DataError, EstimationError, SvyError
from svy.imputation._rubin import joint_df
from svy.serialize import from_json, to_json, to_polars


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

HERE = Path(__file__).parent
M = 5
DATA = pl.read_csv(HERE.parents[1] / "test_data" / "plausible_values_24122026.csv").with_columns(
    *(
        (1 + (pl.col(f"pv{i}") > 480).cast(pl.Int64) + (pl.col(f"pv{i}") > 540)).alias(f"band{i}")
        for i in range(1, M + 1)
    ),
    third=1 + (10 * pl.col("x")).floor().cast(pl.Int64) % 4 % 3,
    x100=100 * pl.col("x"),
)
R = json.loads((HERE / "imputed_categorical_r_reference.json").read_text())
DESIGN = svy.Design(stratum="st", psu="psu", wgt="w")
HIGH = svy.col("hi") == 1


@pytest.fixture
def plain():
    return svy.Sample(DATA, DESIGN)


@pytest.fixture
def sample(plain):
    return _declare(plain)


def _declare(s, order=range(1, M + 1)):
    for y in ("pv", "hi", "band"):
        s = s.imputation.declare(y, y_imputed=[f"{y}{i}" for i in order])
    return s


def _rubin(est, se, complete):
    """Rubin's rules, Barnard and Rubin's df and the FMI, for each column of (M, k) arrays."""
    est, var = np.array(est), np.array(se) ** 2
    within, between = var.mean(axis=0), est.var(axis=0, ddof=1)
    total = within + (1 + 1 / M) * between
    lam = (1 + 1 / M) * between / total
    df = 1 / (lam**2 / (M - 1) + (complete + 3) / ((complete + 1) * complete * (1 - lam)))
    return est.mean(axis=0), np.sqrt(total), df, lam + (1 - lam) * 2 / (df + 3)


def _numbers(rows, *fields):
    return np.array([[getattr(r, f) for r in rows] for f in fields])


# Each analysis on a name: the imputed variable, or one imputation's own column.
CALLS = {
    "ttest": lambda c, v: c.ttest(v("pv"), group="g"),
    "ttest mean_h0": lambda c, v: c.ttest(v("pv"), group="g", mean_h0=10),
    "ttest one sample": lambda c, v: c.ttest(v("pv"), mean_h0=500, by=["g", "third"]),
    "ttest paired": lambda c, v: c.ttest(v("pv"), y_pair="x100", alternative="less"),
    "ttest pair": lambda c, v: c.ttest("x100", y_pair=v("pv")),
    "ttest group": lambda c, v: c.ttest("x", group=v("hi"), alternative="greater", alpha=0.1),
    "ttest by": lambda c, v: c.ttest("x", group="g", by=v("hi")),
    "ttest where": lambda c, v: c.ttest("x", group="g", where=svy.col(v("hi")) == 1),
    "ranktest": lambda c, v: c.ranktest(v("pv"), group="g"),
    "ranktest group": lambda c, v: c.ranktest("x", group=v("hi"), by="g", alternative="less"),
    "ranktest score": lambda c, v: c.ranktest(v("pv"), group="g", score="median", alpha=0.1),
    "ranktest score_fn": lambda c, v: c.ranktest(v("pv"), group="g", score_fn=np.divide),
    "ranktest several": lambda c, v: c.ranktest(v("pv"), group="third", by="g"),
    "ranktest several groups": lambda c, v: c.ranktest("x", group=v("band")),
    "tabulate one-way": lambda c, v: c.tabulate(v("band")),
    "tabulate": lambda c, v: c.tabulate("third", v("band")),
    "tabulate where": lambda c, v: c.tabulate("third", "g", where=svy.col(v("hi")) == 1),
    "tabulate count": lambda c, v: c.tabulate(v("band"), "g", units="count"),
    "tabulate count_total": lambda c, v: c.tabulate(v("band"), "g", count_total=5000),
    "tabulate row shares": lambda c, v: c.tabulate(
        v("hi"), "third", share_of="row", units="percent"
    ),
}
each_call = pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)


def _each(plain, call):
    """The analysis of each imputation's own columns."""
    return [call(plain.categorical, lambda y: f"{y}{i}") for i in range(1, M + 1)]


def _tables(result):
    """All the numbers of a result but the FMI."""
    parts = [result.to_polars()]
    if isinstance(result, svy.categorical.TTest):
        parts.append(result.to_polars("estimates"))
    if isinstance(result, svy.categorical.Table) and result.stats is not None:
        tests = (result.stats.f, result.stats.chisq)
        parts += [pl.DataFrame([msgspec.to_builtins(t)]) for t in tests]
    return [p.select(pl.selectors.numeric().exclude("fmi")) for p in parts]


# ── Against R ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "call"),
    {
        "ttest": lambda s: s.categorical.ttest("pv", group="g"),
        "ttest_group": lambda s: s.categorical.ttest("x", group="hi"),
        "ttest_one_sample": lambda s: s.categorical.ttest("pv", mean_h0=500),
        "ttest_paired": lambda s: s.categorical.ttest("pv", y_pair="x100"),
        "ttest_domain": lambda s: s.categorical.ttest("pv", group="g", where=HIGH),
        "ttest_jackknife": lambda s: s.weighting.create_jk_wgts().categorical.ttest(
            "pv", group="g", method="replication"
        ),
        "rank": lambda s: s.categorical.ranktest("pv", group="g"),
        "rank_group": lambda s: s.categorical.ranktest("x", group="hi"),
        "rank_normal": lambda s: s.categorical.ranktest("pv", group="g", score="vander-waerden"),
        "rank_median": lambda s: s.categorical.ranktest("pv", group="g", score="median"),
        "rank_jackknife": lambda s: s.weighting.create_jk_wgts().categorical.ranktest(
            "pv", group="g", method="replication"
        ),
    }.items(),
)
def test_a_difference_matches_r(sample, name, call):
    (row,) = call(sample).tests
    est, se, df, fmi = (R[name][k][0] for k in ("est", "se", "df", "fmi"))
    assert (row.diff, row.se) == pytest.approx((est, se), rel=1e-8)
    assert (row.df, row.fmi) == pytest.approx((df, fmi), rel=1e-6)
    assert row.t == pytest.approx(est / se, rel=1e-8)
    assert row.p_value == pytest.approx(2 * stats.t.sf(abs(est / se), df), rel=1e-6)


def test_group_means_match_r(sample):
    means = sample.categorical.ttest("pv", group="g").estimates
    reference = R["ttest_means"]
    est, se, fmi = _numbers(means, "est", "se", "fmi")
    assert [m.group_level for m in means] == [1, 2]
    assert est == pytest.approx(reference["est"], rel=1e-10)
    assert se == pytest.approx(reference["se"], rel=1e-8)
    assert fmi == pytest.approx(reference["fmi"], rel=1e-6)
    half = stats.t.ppf(0.975, reference["df"]) * reference["se"]
    lci, uci = _numbers(means, "lci", "uci")
    assert (lci, uci) == (pytest.approx(est - half), pytest.approx(est + half))


def test_a_rank_test_of_several_groups_matches_r(sample):
    (row,) = sample.categorical.ranktest("pv", group="third").tests
    (f,), (increase,) = R["rank_several"]["f"], R["rank_several"]["increase"]
    df = joint_df(increase, 2, M, 15 - 2)
    assert row.f == pytest.approx(f, rel=1e-8)
    assert (row.df_num, row.df_den) == (2, pytest.approx(df, rel=1e-8))
    assert row.p_value == pytest.approx(stats.f.sf(f, 2, df), rel=1e-7)
    assert row.fmi is None


@pytest.mark.parametrize(
    ("name", "variables", "shape"),
    [
        ("table", ("g", "hi"), (2, 2)),
        ("table_larger", ("third", "band"), (3, 3)),
        ("table_jackknife", ("third", "band"), (3, 3)),
    ],
)
def test_a_table_matches_r(sample, name, variables, shape):
    options = {}
    if name.endswith("jackknife"):
        sample, options = sample.weighting.create_jk_wgts(), {"method": "replication"}
    reference = R[name]
    for units, key in (("proportion", "shares"), ("count", "totals")):
        table = sample.categorical.tabulate(*variables, units=units, **options)
        got = _numbers(table.estimates, "est", "se", "fmi").reshape(3, *shape)
        for values, field in zip(got, ("est", "se", "fmi")):
            # R lists the cells by column.
            assert values.T.ravel() == pytest.approx(reference[key][field], rel=1e-7), field
        f, chisq = table.stats.f, table.stats.chisq
        want = {k: v[0] for k, v in reference["test"].items()}
        assert (chisq.value, f.value) == pytest.approx((want["chisq"], want["f"]), rel=1e-8)
        assert chisq.df == (shape[0] - 1) * (shape[1] - 1)
        assert chisq.p_value == pytest.approx(want["p_chisq"], rel=1e-7)
        assert (f.df_num, f.df_den) == pytest.approx((want["df_num"], want["df_den"]), rel=1e-6)
        assert f.p_value == pytest.approx(stats.f.sf(f.value, f.df_num, f.df_den), rel=1e-7)


# ── The published rules, from one run per imputation ─────────────────────────


@pytest.mark.parametrize("name", [n for n in CALLS if "test" in n and "several" not in n])
def test_differences_and_means_follow_the_published_rules(plain, sample, name):
    result, runs = CALLS[name](sample.categorical, str), _each(plain, CALLS[name])
    df = np.min([_numbers(r.tests, "df")[0] for r in runs], axis=0)
    est, se, nu, fmi = _rubin(
        *(np.array([_numbers(r.tests, f)[0] for r in runs]) for f in ("diff", "se")), df
    )
    want = {"diff": est, "se": se, "df": nu, "fmi": fmi}
    half = stats.t.ppf(1 - result.alpha / 2, nu) * se
    two_sample = getattr(result, "groups", None) is not None
    t = (est - (result.mean_h0 if two_sample else 0)) / se
    p = {"two-sided": 2 * stats.t.sf(abs(t), nu), "less": stats.t.cdf(t, nu)}
    p["greater"] = stats.t.sf(t, nu)
    want |= {"t": t, "lci": est - half, "uci": est + half, "p_value": p[result.alternative]}
    for field, values in want.items():
        assert _numbers(result.tests, field)[0] == pytest.approx(values, rel=1e-8), field
    if isinstance(result, svy.categorical.RankTest):
        return
    df = np.repeat(df, 2 if two_sample else 1)
    est, se, nu, fmi = _rubin(
        *(np.array([_numbers(r.estimates, f)[0] for r in runs]) for f in ("est", "se")), df
    )
    half = stats.t.ppf(1 - result.alpha / 2, nu) * se
    want = {"est": est, "se": se, "cv": abs(se / est), "lci": est - half, "uci": est + half}
    want |= {"fmi": fmi, "n": np.min([_numbers(r.estimates, "n")[0] for r in runs], axis=0)}
    for field, values in want.items():
        assert _numbers(result.estimates, field)[0] == pytest.approx(values, rel=1e-8), field


@pytest.mark.parametrize(
    ("options", "scale"),
    [({}, 1), ({"units": "percent"}, 100), ({"count_total": 5000}, 5000), ({"units": "count"}, 0)],
    ids=["proportion", "percent", "count_total", "count"],
)
def test_cells_follow_the_published_rules(plain, sample, options, scale):
    def table(c, v):
        return c.tabulate("third", v("band"), alpha=0.1, **options)

    cells, runs = table(sample.categorical, str).estimates, _each(plain, table)
    est, se, df, fmi = _rubin(
        *(np.array([_numbers(r.estimates, f)[0] for r in runs]) for f in ("est", "se")), 15
    )
    t = stats.t.ppf(0.95, df)
    lci, uci = est - t * se, est + t * se
    if scale:
        p = est / scale
        half = t * se / scale / (p * (1 - p))
        lci, uci = (scale / (1 + np.exp(-np.log(p / (1 - p)) - s * half)) for s in (-1, 1))
    want = {"est": est, "se": se, "cv": se / est, "lci": lci, "uci": uci, "fmi": fmi}
    for field, values in want.items():
        assert _numbers(cells, field)[0] == pytest.approx(values, rel=1e-8), field
    assert {c.n for c in cells} == {240}


def test_an_imputed_domain_reports_its_smallest_size(sample):
    table = sample.categorical.tabulate("g", "third", where=HIGH)
    n = min(DATA[f"hi{i}"].sum() for i in range(1, M + 1))
    assert {c.n for c in table.estimates} == {n}
    p = _numbers(table.estimates, "est").reshape(2, 3)
    expected = np.outer(p.sum(axis=1), p.sum(axis=0))
    chisq = n * ((p - expected) ** 2 / expected).sum()
    assert table.stats.chisq.value == pytest.approx(chisq, rel=1e-10)


def test_a_one_way_table_is_the_proportions(sample):
    cells = sample.categorical.tabulate("band").estimates
    props = sample.estimation.prop("band").estimates
    fields = ("est", "se", "lci", "uci", "cv", "fmi", "n")
    assert _numbers(cells, *fields) == pytest.approx(_numbers(props, *fields), rel=1e-10)
    assert sample.categorical.tabulate("band").stats is None


@pytest.mark.parametrize(("share_of", "y", "by"), [("row", "hi", "third"), ("col", "third", "hi")])
def test_row_and_column_shares_are_proportions_by_domain(sample, share_of, y, by):
    table = sample.categorical.tabulate("third", "hi", share_of=share_of, units="percent")
    props = {
        (p.by_level[0], p.y_level) if share_of == "row" else (p.y_level, p.by_level[0]): p
        for p in sample.estimation.prop(y, by=by).estimates
    }
    assert len(table.estimates) == len(props) == 6
    for cell in table.estimates:
        p = props[int(cell.row), int(cell.col)]
        assert (cell.est, cell.se, cell.uci) == pytest.approx(
            (100 * p.est, 100 * p.se, 100 * p.uci)
        )
        assert (cell.fmi, cell.n) == (p.fmi, p.n)
    assert table.stats == sample.categorical.tabulate("third", "hi").stats


def test_the_test_of_a_table_does_not_depend_on_its_layout(sample):
    a, b = (sample.categorical.tabulate(*v).stats for v in (("third", "band"), ("band", "third")))
    for x, y in ((a.f, b.f), (a.chisq, b.chisq)):
        assert (x.value, x.p_value) == pytest.approx((y.value, y.p_value), rel=1e-9)
    assert a.f.df_den == pytest.approx(b.f.df_den, rel=1e-9)


def test_imputation_takes_from_the_evidence_against_independence(plain, sample):
    # The averaged table is as far from independence as the imputed ones, with more uncertainty.
    one = [r.stats.f for r in _each(plain, lambda c, v: c.tabulate("g", v("hi")))]
    f = sample.categorical.tabulate("g", "hi").stats.f
    assert f.value < np.mean([o.value for o in one])
    assert f.df_den < min(o.df_den for o in one)


@each_call
def test_identical_imputations_equal_one_column(plain, call):
    copies = DATA.with_columns(pl.col(f"{y}1").alias(f"{y}_copy") for y in ("pv", "hi", "band"))
    s = svy.Sample(copies, DESIGN)
    for y in ("pv", "hi", "band"):
        s = s.imputation.declare(y, y_imputed=[f"{y}1", f"{y}_copy"])
    combined, one = call(s.categorical, str), call(plain.categorical, lambda y: f"{y}1")
    for a, b in zip(_tables(combined), _tables(one), strict=True):
        b = b.rename({f"{y}1": y for y in ("pv", "hi", "band")}, strict=False)
        assert_frame_equal(a, b, rel_tol=1e-9, abs_tol=1e-12)


@each_call
def test_the_order_of_the_imputations_does_not_matter(plain, call):
    a, b = (
        call(_declare(plain, order).categorical, str) for order in (range(1, 6), (4, 1, 5, 3, 2))
    )
    for x, y in zip(_tables(a), _tables(b), strict=True):
        assert_frame_equal(x, y, rel_tol=1e-9)


# ── What it leaves alone ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.ttest("x", group="g", by="third"),
        lambda c: c.ranktest("x", group="third"),
        lambda c: c.tabulate("g", "third"),
    ],
    ids=["ttest", "ranktest", "tabulate"],
)
def test_an_analysis_without_imputed_variables_is_unchanged(plain, sample, call):
    a, b = call(sample.categorical), call(plain.categorical)
    assert a.variance == "Taylor"
    assert_frame_equal(a.to_polars(), b.to_polars())
    assert "fmi" not in a.to_polars().columns
    assert to_json(a) == to_json(b)
    assert b"fmi" not in to_json(a)


def test_analyzing_leaves_the_sample_alone(sample):
    before = (sample.data.columns, sample.imputation.records, len(sample.warnings))
    sample.categorical.tabulate("g", "hi")
    sample.categorical.ttest("pv", group="hi")
    assert (sample.data.columns, sample.imputation.records, len(sample.warnings)) == before


def test_the_incomplete_variable_may_carry_the_name(plain):
    data = DATA.with_columns(
        hi=pl.when(pl.all_horizontal(pl.col(f"hi{i}") == pl.col("hi1") for i in range(2, 6))).then(
            "hi1"
        )
    )
    s = _declare(svy.Sample(data, DESIGN))
    a, b = (t.categorical.tabulate("g", "hi") for t in (s, _declare(plain)))
    assert_frame_equal(a.to_polars(), b.to_polars())


def test_domains_given_as_an_iterator(sample):
    names = ["g", "third"]
    a, b = (sample.categorical.ttest("pv", by=by) for by in (iter(names), names))
    assert_frame_equal(a.to_polars(), b.to_polars())


# ── Domains, groups and cells an imputation leaves empty ─────────────────────


@pytest.fixture
def uneven():
    """``a``: level 3 only in imputation 1. ``b``: only level 1 in imputation 2.

    ``c`` and ``d`` have two and three levels, but only level 1 where g=0 in imputation 2.
    """
    n = 40
    data = pl.DataFrame({"i": range(n)}).with_columns(
        w=pl.lit(1.0),
        g=pl.col("i") % 2,
        x=(pl.col("i") * 7 % 11).cast(pl.Float64),
        a1=pl.when(pl.col("i") < 4).then(3).otherwise(pl.col("i") // 2 % 2),
        a2=pl.col("i") // 2 % 2,
        b1=pl.col("i") // 4 % 2,
        b2=pl.lit(1, pl.Int64),
        c1=pl.col("i") // 4 % 2,
        d1=pl.col("i") % 3,
    )
    first = pl.col("g") == 0
    data = data.with_columns(
        pl.when(first).then(1).otherwise(f"{y}1").alias(f"{y}2") for y in ("c", "d")
    )
    s = svy.Sample(data, svy.Design(wgt="w"))
    for y in "abcd":
        s = s.imputation.declare(y, y_imputed=[f"{y}1", f"{y}2"])
    return s


def test_a_cell_nobody_is_in_counts_as_zero(uneven):
    table = uneven.categorical.tabulate("a", "g")
    assert table.row_levels == [0, 1, 3]
    assert [(c.row, c.col) for c in table.estimates] == [
        (r, c) for r in ("0", "1", "3") for c in ("0", "1")
    ]
    cell = table.estimates[4]
    p1 = 2 / 40
    within = p1 * (1 - p1) / 39 / 2
    assert cell.est == pytest.approx(p1 / 2)
    assert cell.se == pytest.approx(math.sqrt(within + 1.5 * p1**2 / 2))
    # Three rows by two columns, whichever imputation has the third row.
    assert table.stats.chisq.df == 2
    assert sum(c.est for c in table.estimates) == pytest.approx(1)


def test_levels_keep_the_order_of_their_type():
    order = pl.Enum(["low", "mid", "high"])
    data = pl.DataFrame({"i": range(30)}).with_columns(
        w=pl.lit(1.0),
        z1=pl.Series(["low", "high"] * 15, dtype=order),
        z2=pl.Series(["mid", "high", "low"] * 10, dtype=order),
    )
    s = svy.Sample(data, svy.Design(wgt="w")).imputation.declare("z", y_imputed="z{}")
    table = s.categorical.tabulate("z")
    assert table.row_levels == ["low", "mid", "high"]
    assert [c.row for c in table.estimates] == ["low", "mid", "high"]


@pytest.mark.parametrize(
    ("call", "says"),
    [
        (lambda c: c.ttest("x", by="a"), "a=3 in imputation 2"),
        (lambda c: c.ttest("x", group="c", by="g"), "g=0, c=0 in imputation 2"),
        (lambda c: c.ttest("x", group="b"), "Imputation 2 cannot be analyzed .* found 1"),
        (lambda c: c.ttest("x", group="a"), "Imputation 1 cannot be analyzed .* found 3"),
        (lambda c: c.ttest("x", where=svy.col("a") == 3), "Imputation 2 cannot be analyzed"),
        (lambda c: c.ranktest("x", group="a"), "a=3 in imputation 2"),
        (lambda c: c.ranktest("x", group="b"), "Imputation 2 cannot be analyzed .* found 1"),
        (lambda c: c.ranktest("x", group="g", by="a"), "a=3 in imputation 2"),
        (lambda c: c.ranktest("x", group="a", by="g"), "g=0, a=3 in imputation 2"),
        (
            lambda c: c.ranktest("x", group="c", by="g"),
            "Imputation 2 cannot be analyzed .* two levels of 'c' have records in g=0",
        ),
        (
            lambda c: c.ranktest("x", group="d", by="g"),
            "Imputation 2 cannot be analyzed .* two levels of 'd' have records in g=0",
        ),
        (lambda c: c.tabulate("g", where=svy.col("a") == 3), "Imputation 2 cannot be analyzed"),
        (lambda c: c.tabulate("a", "g", share_of="row"), "a=3 in imputation 2"),
    ],
)
def test_a_domain_or_group_an_imputation_leaves_empty_raises(uneven, call, says):
    with pytest.raises(EstimationError, match=says) as err:
        call(uneven.categorical)
    assert err.value.code == "IMPUTATION_DOMAIN_ABSENT"


def test_a_group_every_imputation_leaves_empty_raises_as_one_column_does(uneven):
    with pytest.raises(EstimationError, match="found 0") as err:
        uneven.categorical.ttest("x", group="g", where=svy.col("a") > 5)
    assert err.value.code == "TEST_GROUP_COUNT"


def test_a_domain_without_weight_in_every_imputation_has_no_test(sample):
    zero = pl.when(pl.col("g") == 2).then(0.0).otherwise("w")
    s = _declare(svy.Sample(DATA.with_columns(w=zero), DESIGN))
    for result in (
        s.categorical.ranktest("pv", group="third", by="g"),
        s.categorical.ranktest("x", group="hi", by="g"),
        s.categorical.ttest("x", group="hi", by="g"),
    ):
        first, second = result.tests
        assert 0 < first.p_value < 1
        assert math.isnan(second.p_value)


# ── Refusals ─────────────────────────────────────────────────────────────────


def test_different_numbers_of_imputations_are_refused(plain):
    s = plain.imputation.declare("pv", y_imputed=["pv1", "pv2"])
    s = s.imputation.declare("hi", y_imputed="hi{}")
    for call in (
        lambda c: c.ttest("pv", group="hi"),
        lambda c: c.ranktest("pv", group="hi"),
        lambda c: c.tabulate("hi", where=svy.col("pv") > 500),
    ):
        with pytest.raises(DataError, match="'pv' has 2, 'hi' has 5") as err:
            call(s.categorical)
        assert err.value.code == "IMPUTATION_COUNT_MISMATCH"


@pytest.mark.parametrize(
    "call",
    [
        lambda c, v: c.tabulate(v("hi"), share_of="row"),
        lambda c, v: c.tabulate(v("hi"), "g", share_of="cell"),
        lambda c, v: c.tabulate(v("hi"), "g", share_of="row", units="count"),
        lambda c, v: c.tabulate(v("hi"), "g", alpha=2),
        lambda c, v: c.ttest(v("pv"), alternative="both"),
        lambda c, v: c.ttest(v("pv"), group="nope"),
        lambda c, v: c.ranktest(v("pv"), group="third", score_fn=np.divide),
        lambda c, v: c.ranktest(v("pv"), group="g", method="replication"),
    ],
)
def test_wrong_arguments_raise_as_without_imputations(sample, plain, call):
    with pytest.raises(SvyError) as one:
        call(plain.categorical, lambda y: f"{y}1")
    with pytest.raises(type(one.value)) as err:
        call(sample.categorical, str)
    assert (err.value.code, err.value.detail) == (one.value.code, one.value.detail)


# ── What the result says ─────────────────────────────────────────────────────


@each_call
def test_the_result_says_it_combines_imputations(plain, sample, call):
    result, one = call(sample.categorical, str), call(plain.categorical, lambda y: f"{y}1")
    assert (result.variance, one.variance) == ("Taylor + MI", "Taylor")
    frame, ordinary = result.to_polars(), one.to_polars()
    several = isinstance(result, svy.categorical.RankTest) and result.tests[0].f is not None
    assert [c for c in frame.columns if c != "fmi"] == [
        {f"{y}1": y for y in ("pv", "hi", "band")}.get(c, c) for c in ordinary.columns
    ]
    assert ("fmi" in frame.columns) is not several
    assert "fmi" not in ordinary.columns
    assert result.to_polars(tidy=False).height == frame.height


@each_call
def test_a_saved_result_reads_back_as_the_same_table(sample, call):
    result = call(sample.categorical, str)
    saved = from_json(to_json(result))
    assert_frame_equal(to_polars(saved), result.to_polars())
    if isinstance(result, svy.categorical.TTest):
        means = to_polars(saved, component="estimates")
        assert_frame_equal(means, result.to_polars("estimates"))


def test_a_variable_named_fmi_clashes_only_when_combined():
    data = DATA.rename({"third": "fmi"})
    s = _declare(svy.Sample(data, DESIGN))
    assert s.categorical.ttest("x", by="fmi").to_polars()["fmi"].to_list() == [1, 2, 3]
    with pytest.raises(EstimationError) as err:
        s.categorical.ttest("pv", by="fmi").to_polars()
    assert err.value.code == "RESULT_COLUMN_CLASH"


def test_levels_print_with_the_labels_of_the_first_imputation(plain):
    plain.meta.set_value_labels({"hi1": {0: "Below", 1: "Above"}})
    s = _declare(plain)
    for result in (
        s.categorical.tabulate("g", "hi"),
        s.categorical.ttest("x", group="hi"),
        s.categorical.ranktest("x", group="hi"),
        s.categorical.ttest("x", by="hi"),
    ):
        assert "Above" in str(result) and "Above" in result.__plain_str__()


def test_the_printed_test_has_the_combined_numbers(sample):
    table = sample.categorical.tabulate("g", "hi")
    assert "F(1, 11.42) = 2.16, p = 0.169" in table.__plain_str__()
    test = sample.categorical.ttest("pv", group="g")
    assert "diff=16.8352, t=1.5423, df=11.9816, p_value=0.1490" in test.__plain_str__()


def test_a_crosstab_of_the_missing_information(sample):
    table = sample.categorical.tabulate("g", "hi")
    wide = table.crosstab("fmi")
    assert wide["1"].to_list() == [c.fmi for c in table.estimates if c.col == "1"]


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.tabulate("g", "hi", where=svy.col("a")),
        lambda c: c.tabulate("a", "hi", share_of="row"),
        lambda c: c.ttest("pv", group="g", where=svy.col("a")),
        lambda c: c.ranktest("pv", group="g", where=svy.col("a")),
    ],
    ids=["tabulate", "row shares", "ttest", "ranktest"],
)
def test_a_finding_is_reported_once(call):
    # The domain keeps one PSU of stratum 1, which every imputation finds.
    data = DATA.with_columns(a=(pl.col("st") > 1) | (pl.col("psu") == 11))
    s = _declare(svy.Sample(data, DESIGN))
    assert [f.code for f in call(s.categorical).findings] == ["DOMAIN_SINGLETON_PSU"]
    assert [f.code for f in s.warnings] == ["DOMAIN_SINGLETON_PSU"]


def test_plots_draw_the_combined_numbers(sample):
    pytest.importorskip("matplotlib").use("Agg")
    assert sample.categorical.tabulate("g", "hi").plot() is not None
    assert len(sample.categorical.ttest("pv", group="g").plot()) == 2
