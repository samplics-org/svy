# tests/svy/imputation/test_imputed_models.py
"""Models that use an imputed variable.

Coefficients, standard errors, degrees of freedom and the model F come from R
(scripts/gen_r_imputed_glm_reference.R). What R does not give is worked out here
from one fit per imputation. The data are those of test_imputed_estimates.py.
"""

import json
import pickle

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal
from scipy import stats

import svy

from svy.core.result_list import ResultList
from svy.errors import DataError, ModelError, ModelWarning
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
    *((pl.col(f"pv{i}") // 60).cast(pl.Int64).alias(f"n{i}") for i in range(1, M + 1)),
)
R = json.loads((HERE / "imputed_glm_r_reference.json").read_text())
G = svy.Cat("g")


@pytest.fixture
def plain():
    return svy.Sample(DATA, svy.Design(stratum="st", psu="psu", wgt="w"))


@pytest.fixture
def sample(plain):
    return _declare(plain)


def _declare(s, order=range(1, M + 1)):
    for y in ("pv", "hi", "band", "n"):
        s = s.imputation.declare(y, y_imputed=[f"{y}{i}" for i in order])
    return s


def _rubin(est, se, complete):
    """Rubin's rules and Barnard and Rubin's df, for each column of (M, k) arrays."""
    est, var = np.array(est), np.array(se) ** 2
    within, between = var.mean(axis=0), est.var(axis=0, ddof=1)
    total = within + (1 + 1 / M) * between
    lam = (1 + 1 / M) * between / total
    df = 1 / (lam**2 / (M - 1) + (complete + 3) / ((complete + 1) * complete * (1 - lam)))
    return est.mean(axis=0), np.sqrt(total), df


def _joint(est, cov):
    """The joint F of Li, Raghunathan and Rubin (1991), and the variance increase."""
    est, k = np.array(est), len(est[0])
    within, mean = np.mean(cov, axis=0), est.mean(axis=0)
    dev = est - mean
    between = sum(np.outer(d, d) for d in dev) / (M - 1)
    r = (1 + 1 / M) * np.trace(between @ np.linalg.inv(within)) / k
    return mean @ np.linalg.inv(within) @ mean / k / (1 + r), r


def _rows(fit):
    if isinstance(fit.coefs, dict):
        return [c for rows in fit.coefs.values() for c in rows]
    return [*fit.coefs, *getattr(fit, "cuts", [])]


# Each outcome method, the imputed variable first as the outcome, then as a predictor.
MODELS = {
    "continuous": lambda s, v: s.glm.continuous(v("pv"), x=["x", G]),
    "binary": lambda s, v: s.glm.binary(v("hi"), x=["x", G]),
    "count": lambda s, v: s.glm.count(v("n"), x=["x"]),
    "ordinal": lambda s, v: s.glm.ordinal(v("band"), x=["x", G]),
    "multinomial": lambda s, v: s.glm.multinomial(v("band"), x=["x"]),
    "predictor": lambda s, v: s.glm.continuous("x", x=[v("pv"), G]),
    "categorical predictor": lambda s, v: s.glm.continuous("x", x=[svy.Cat(v("band"))]),
    "cross": lambda s, v: s.glm.continuous("x", x=[svy.Cross(v("pv"), G)]),
    "domain": lambda s, v: s.glm.continuous("x", x=[G], where=svy.col(v("pv")) > 500),
    "offset": lambda s, v: s.glm.count("psu", x=["x"], offset=v("hi")),
}
each_model = pytest.mark.parametrize("model", MODELS.values(), ids=MODELS)


def _each(plain, model):
    """The model fitted to each imputation's own columns."""
    return [model(plain, lambda y: f"{y}{i}") for i in range(1, M + 1)]


# ── Against R ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "fit"),
    {
        "outcome": lambda s: s.glm.continuous("pv", x=["x", G]),
        "predictor": lambda s: s.glm.continuous("x", x=["pv", G]),
        "categorical_predictor": lambda s: s.glm.continuous("x", x=[svy.Cat("hi"), G]),
        "binary": lambda s: s.glm.binary("hi", x=["x", G], tol=1e-12),
        "count": lambda s: s.glm.count("psu", x=["pv", "x"], tol=1e-12),
        "jackknife": lambda s: s.weighting.create_jk_wgts().glm.continuous(
            "pv", x=["x", G], method="replication"
        ),
        "domain": lambda s: s.glm.continuous("x", x=[G], where=svy.col("pv") > 500),
        "ordinal": lambda s: s.glm.ordinal("band", x=["x", "g"], tol=1e-12),
    }.items(),
)
def test_matches_r(sample, name, fit):
    result, reference = fit(sample), R[name]
    rows = _rows(result)
    # svyglm and svyolr stop on the deviance, which leaves their variances a few 1e-8 away.
    assert [c.est for c in rows] == pytest.approx(reference["est"], rel=1e-7)
    assert [c.se for c in rows] == pytest.approx(reference["se"], rel=1e-7)
    assert [c.wald.df for c in rows] == pytest.approx(reference["df"], rel=1e-7)
    assert result.stats.wald.value == pytest.approx(reference["f"][0], rel=1e-7)


# ── Against the published rules, from one fit per imputation ─────────────────


@each_model
def test_coefficients_follow_the_published_rules(plain, sample, model):
    fits = [_rows(f) for f in _each(plain, model)]
    est, se, df = _rubin(
        [[c.est for c in f] for f in fits],
        [[c.se for c in f] for f in fits],
        min(f[0].wald.df for f in fits),
    )
    rows, half = _rows(model(sample, str)), stats.t.ppf(0.975, df) * se
    assert [c.est for c in rows] == pytest.approx(est, rel=1e-9)
    assert [c.se for c in rows] == pytest.approx(se, rel=1e-9)
    assert [c.wald.df for c in rows] == pytest.approx(df, rel=1e-9)
    assert [c.lci for c in rows] == pytest.approx(est - half, rel=1e-8, abs=1e-9)
    assert [c.uci for c in rows] == pytest.approx(est + half, rel=1e-8, abs=1e-9)
    assert [c.wald.value for c in rows] == pytest.approx(est / se, rel=1e-8)
    assert [c.wald.p_value for c in rows] == pytest.approx(
        2 * stats.t.sf(abs(est / se), df), rel=1e-7
    )


@pytest.mark.parametrize(
    ("model", "slopes"),
    [
        (MODELS["continuous"], [1, 2]),
        (MODELS["ordinal"], [0, 1]),
        (MODELS["multinomial"], [1, 3]),
        (MODELS["categorical predictor"], [1, 2]),
    ],
    ids=["continuous", "ordinal", "multinomial", "categorical predictor"],
)
def test_the_model_f_and_its_adjusted_form(plain, sample, model, slopes):
    fits, at = _each(plain, model), np.ix_(slopes, slopes)
    f, r = _joint(
        [[_rows(m)[i].est for i in slopes] for m in fits], [m.covariance[at] for m in fits]
    )
    d = min(m.stats.wald.df_den for m in fits)
    result = model(sample, str).stats
    assert (result.wald.df_num, result.wald.value) == pytest.approx((2, f), rel=1e-9)
    assert result.wald.df_den == pytest.approx(joint_df(r, 2, M, d))
    assert result.wald_adj.value == pytest.approx(f * (d - 1) / d, rel=1e-9)
    assert result.wald_adj.df_den == pytest.approx(joint_df(r, 2, M, d - 1))
    assert result.wald_adj.p_value == pytest.approx(
        stats.f.sf(f * (d - 1) / d, 2, joint_df(r, 2, M, d - 1))
    )


def test_a_term_test_is_joint_over_the_term(sample):
    fit = sample.glm.continuous("x", x=[svy.Cat("band"), G])
    # The other term's coefficients are left out, so this is not the model F.
    pooled = fit.contrast({"b2": svy.estd("band_2"), "b3": svy.estd("band_3")})
    test = fit.term_test("band")
    assert test.df_num == 2
    assert 0 < test.value != fit.stats.wald.value
    assert test.value < max(e.t**2 for e in pooled.estimates)
    one = fit.term_test("g")
    g = fit.coefs[-1].wald
    assert (one.value, one.df_den, one.p_value) == pytest.approx((g.value**2, g.df, g.p_value))


def test_the_dispersion_is_combined_on_the_log_scale(plain):
    rng = np.random.default_rng(5)
    counts = {f"k{i}": rng.negative_binomial(2, 0.3, DATA.height) for i in range(1, M + 1)}
    s = plain.wrangling.mutate({k: pl.Series(v) for k, v in counts.items()})
    fits = [s.glm.count(k, x=["x"], family="negative_binomial").stats for k in counts]
    est, se, _ = _rubin(
        [[np.log(f.theta)] for f in fits], [[f.theta_se / f.theta] for f in fits], 1e9
    )
    result = (
        s.imputation.declare("k", y_imputed="k{}")
        .glm.count("k", x=["x"], family="negative_binomial")
        .stats
    )
    assert result.theta == pytest.approx(np.exp(est[0]), rel=1e-9)
    assert result.theta_se == pytest.approx(np.exp(est[0]) * se[0], rel=1e-9)


def test_a_dispersion_given_by_the_user_is_kept(sample):
    fit = sample.glm.count("n", x=["x"], family="negative_binomial", theta=2.5)
    assert (fit.stats.theta, fit.stats.theta_se) == (2.5, None)


@pytest.mark.parametrize(
    ("model", "contrast"),
    [
        (MODELS["continuous"], lambda: svy.estd("x") - 3 * svy.estd("g_2")),
        (MODELS["ordinal"], lambda: svy.estd("2|3") - svy.estd("1|2")),
        (MODELS["multinomial"], lambda: svy.estd(3, "x") - svy.estd(2, "x")),
    ],
    ids=["continuous", "ordinal", "multinomial"],
)
def test_contrasts_follow_the_published_rules(plain, sample, model, contrast):
    fits = _each(plain, model)
    runs = [f.contrast(contrast()).estimates[0] for f in fits]
    est, se, df = _rubin([[r.est] for r in runs], [[r.se] for r in runs], min(r.df for r in runs))
    row = model(sample, str).contrast(contrast()).estimates[0]
    assert (row.est, row.se, row.df) == pytest.approx((est[0], se[0], df[0]), rel=1e-9)


# ── Predictions and margins ──────────────────────────────────────────────────


NEW = pl.DataFrame({"x": [3.0, 5.0, 7.5], "g": [1, 2, 2], "pv": [450.0, 500.0, 610.0]})


def test_a_predicted_mean_is_combined_on_the_link_scale(plain, sample):
    fits = [f.predict(NEW) for f in _each(plain, MODELS["binary"])]
    eta = [np.log(p.est / (1 - p.est)) for p in fits]
    slope = [p.est * (1 - p.est) for p in fits]
    est, se, df = _rubin(eta, [p.se / d for p, d in zip(fits, slope)], fits[0].df)
    result = MODELS["binary"](sample, str).predict(NEW)
    half = stats.t.ppf(0.975, df) * se
    mean = 1 / (1 + np.exp(-est))
    assert result.est == pytest.approx(mean, rel=1e-9)
    assert result.se == pytest.approx(se * mean * (1 - mean), rel=1e-8)
    assert result.df == pytest.approx(df, rel=1e-8)
    assert result.lci == pytest.approx(1 / (1 + np.exp(-(est - half))), rel=1e-8)
    assert result.uci == pytest.approx(1 / (1 + np.exp(-(est + half))), rel=1e-8)


def test_a_prediction_uses_the_offset(plain, sample):
    # The offset is the imputed variable itself: new_data gives it under its declared name.
    new = NEW.with_columns(hi=pl.lit(1))
    each = [
        f.predict(new.rename({"hi": f"hi{i}"})).est
        for i, f in enumerate(_each(plain, MODELS["offset"]), start=1)
    ]
    result = MODELS["offset"](sample, str).predict(new)
    assert result.est == pytest.approx(np.exp(np.log(each).mean(axis=0)), rel=1e-9)


@pytest.mark.parametrize("name", ["ordinal", "multinomial"])
def test_predicted_probabilities_follow_the_published_rules(plain, sample, name):
    runs = [f.predict(NEW, alpha=0.1) for f in _each(plain, MODELS[name])]
    est, se, df = _rubin([r.est for r in runs], [r.se for r in runs], runs[0].df)
    result = MODELS[name](sample, str).predict(NEW, alpha=0.1)
    assert result.est == pytest.approx(est, rel=1e-9)
    assert result.est.reshape(3, 3).sum(axis=1) == pytest.approx(1.0)
    assert result.se == pytest.approx(se, rel=1e-9)
    assert result.uci == pytest.approx(est + stats.t.ppf(0.95, df) * se, rel=1e-9)
    assert result.level.tolist() == [1, 2, 3] * 3


@pytest.mark.parametrize(
    ("model", "options"),
    [
        (MODELS["binary"], {"variables": "x"}),
        (MODELS["binary"], {"at": {"x": [3, 6]}}),
        (MODELS["binary"], {"at": {("x", "g"): [(3, 1), (6, 2)]}}),
        (MODELS["binary"], {"variables": ["x"], "at": {"g": [1, 2]}}),
        (MODELS["ordinal"], {"variables": "g", "outcome": 3}),
        (MODELS["multinomial"], {"at": {"x": [3, 6]}}),
        # The rows averaged over hold the imputed predictor.
        (lambda s, v: s.glm.count("psu", x=[v("pv"), "x"]), {"variables": "x"}),
    ],
    ids=["effect", "at", "joint at", "effect at", "ordinal", "multinomial", "imputed predictor"],
)
def test_margins_follow_the_published_rules(plain, sample, model, options):
    def only(result):
        return result[0] if isinstance(result, ResultList) else result

    runs = [only(f.margins(**options)) for f in _each(plain, model)]
    est, se, df = _rubin([r.est for r in runs], [r.se for r in runs], runs[0].df)
    result = only(model(sample, str).margins(**options))
    assert result.est == pytest.approx(est, rel=1e-9)
    assert result.se == pytest.approx(se, rel=1e-9)
    assert result.df == pytest.approx(df, rel=1e-8)
    assert result.lci == pytest.approx(est - stats.t.ppf(0.975, df) * se, rel=1e-8)
    assert result.variance == "Taylor + MI"


def test_the_effect_of_an_imputed_predictor(plain, sample):
    fit = sample.glm.continuous("x", x=["pv", G])
    margin = fit.margins(variables="pv")
    assert (margin.est[0], margin.se[0]) == pytest.approx((fit.coefs[1].est, fit.coefs[1].se))


def test_margins_of_every_predictor(sample):
    result = MODELS["continuous"](sample, str).margins()
    assert [m.term for m in result] == ["x", "g"]
    assert all(m.fmi is not None for m in result)


# ── The parallel-lines test ──────────────────────────────────────────────────


def test_the_parallel_lines_test_follows_the_published_rules(plain, sample):
    # One slope and three levels: b_2 - b_1, with its jackknife variance refitted here.
    reps = plain.weighting.create_jk_wgts()
    columns = reps.design.rep_wgts.columns
    diffs, variances = [], []
    for i in range(1, M + 1):
        frame = reps.data.with_columns(
            c1=(pl.col(f"band{i}") > 1).cast(pl.Int64), c2=(pl.col(f"band{i}") > 2).cast(pl.Int64)
        )

        def difference(weight):
            s = svy.Sample(frame, svy.Design(wgt=weight))
            slope = [s.glm.binary(c, x=["x"], tol=1e-12).coefs[1].est for c in ("c1", "c2")]
            return slope[1] - slope[0]

        spread = np.array([difference(c) for c in columns])
        diffs.append([difference("w")])
        variances.append([[0.75 * ((spread - spread.mean()) ** 2).sum()]])
    f, _ = _joint(diffs, variances)
    s = _declare(plain).weighting.create_jk_wgts()
    fit = s.glm.ordinal("band", x=["x"], method="replication", tol=1e-12)
    result = {t.term: t.wald for t in fit.parallel_test().tests}
    assert result["x"].value == pytest.approx(f, rel=1e-5)
    _, _, df = _rubin(diffs, np.sqrt(variances)[:, 0], 15)
    assert result["x"].df_den == pytest.approx(df[0], rel=1e-5)
    assert result["_all_"].value == pytest.approx(result["x"].value)


def test_parallel_test_findings_are_reported_once():
    rng = np.random.default_rng(7)
    g, x = rng.choice(["a", "b", "c"], 240), rng.normal(size=240)
    d = {"x": x, "g": g, "psu": np.repeat(np.arange(24), 10)}
    for i in (1, 2, 3):
        y = 1 + (x + rng.logistic(size=240) > np.array([[-1], [0], [1]])).sum(axis=0)
        # Level c only in y = 1, 2: the splits at 2|3 and 3|4 cannot place it.
        d[f"y{i}"] = np.where(g == "c", np.minimum(y, 2), y)
    s = svy.Sample(pl.DataFrame(d), svy.Design(psu="psu"))
    s = s.imputation.declare("y", y_imputed="y{}")
    fit = s.glm.ordinal("y", x=["x", G])
    with pytest.warns(ModelWarning, match="ORDINAL_PARALLEL_SEPARATION") as raised:
        result = fit.parallel_test()
    tests = {t.term: t.wald_adj for t in result.tests}
    assert np.isnan([tests["_all_"].value, tests["g"].value]).all()
    assert np.isfinite(tests["x"].value)
    assert len([w for w in raised if w.category is ModelWarning]) == 1
    code = "ORDINAL_PARALLEL_SEPARATION"
    assert [f.code for f in result.findings].count(code) == 1
    assert [w.code for w in s.warnings].count(code) == 1


# ── Which imputations are used ───────────────────────────────────────────────


@each_model
def test_identical_imputations_equal_one_column(plain, model):
    s = plain
    for y in ("pv", "hi", "band", "n"):
        copies = {f"{y}_{i}": pl.col(f"{y}1") for i in range(3)}
        s = s.wrangling.mutate(copies).imputation.declare(y, y_imputed=list(copies))
    one, combined = model(plain, lambda y: f"{y}1"), model(s, str)
    numbers = ("est", "se", "lci", "uci")
    for a, b in zip(_rows(one), _rows(combined), strict=True):
        assert [getattr(b, f) for f in numbers] == pytest.approx([getattr(a, f) for f in numbers])
        assert (b.wald.df, b.fmi) == (a.wald.df, 0.0)
    assert combined.stats.n == one.stats.n
    for f in ("wald", "wald_adj"):
        a, b = getattr(one.stats, f), getattr(combined.stats, f)
        assert (b.value, b.df_num, b.df_den) == pytest.approx((a.value, a.df_num, a.df_den))


def test_the_order_of_the_imputations_does_not_matter(plain):
    a, b = (
        MODELS["ordinal"](_declare(plain, order), str)
        for order in (range(1, M + 1), range(M, 0, -1))
    )
    assert_frame_equal(a.to_polars(), b.to_polars(), rel_tol=1e-9)
    assert a.stats.wald.value == pytest.approx(b.stats.wald.value)


def test_a_domain_reports_its_smallest_size(sample):
    n = [DATA.filter(pl.col(f"pv{i}") > 500).height for i in range(1, M + 1)]
    assert len(set(n)) > 1
    assert MODELS["domain"](sample, str).stats.n == min(n)


@pytest.mark.parametrize("name", ["continuous", "ordinal", "multinomial"])
def test_a_model_without_imputed_variables_is_unchanged(plain, sample, name):
    def fit(s):
        return MODELS[name](s, lambda y: f"{y}1")

    assert_frame_equal(fit(sample).to_polars(), fit(plain).to_polars())
    assert to_json(fit(sample)) == to_json(fit(plain))
    assert "fmi" not in fit(sample).to_polars().columns


def test_predictors_given_as_an_iterator(sample):
    a = sample.glm.continuous("pv", x=iter(["x", G]))
    assert_frame_equal(a.to_polars(), MODELS["continuous"](sample, str).to_polars())


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_the_deprecated_fit_combines_too(sample):
    a = sample.glm.fit("n", x=["x"], family="poisson")
    assert_frame_equal(a.to_polars(), MODELS["count"](sample, str).to_polars())


def test_a_pickled_fit_still_knows_its_imputations(sample):
    fit = MODELS["ordinal"](sample, str)
    copy = pickle.loads(pickle.dumps(fit))
    assert_frame_equal(copy.parallel_test().to_polars(), fit.parallel_test().to_polars())
    assert_frame_equal(copy.predict(NEW).to_polars(), fit.predict(NEW).to_polars())


def test_the_incomplete_variable_may_carry_the_name(plain):
    incomplete = pl.when(pl.all_horizontal(pl.col("pv1") == pl.col(f"pv{i}") for i in (2, 3)))
    s = plain.wrangling.mutate({"math": incomplete.then(pl.col("pv1"))})
    s = s.imputation.declare("math", y_imputed=["pv1", "pv2", "pv3"])
    fit = s.glm.continuous("math", x=["x"])
    assert fit.stats.n == DATA.height


def test_fitting_leaves_the_sample_alone(sample):
    before, columns = sample.data.clone(), sample.data.columns
    MODELS["multinomial"](sample, str)
    assert sample.data.columns == columns
    assert_frame_equal(sample.data, before)
    assert len(sample._imputation) == 4


# ── Imputations that do not match ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("second", "fit", "levels"),
    [
        ([1, 2, 1, 2, 1, 2], lambda s: s.glm.continuous("x", x=[svy.Cat("c")]), "[1, 2]"),
        # The reference changes and the coefficient names do not.
        ([2, 3, 2, 3, 2, 3], lambda s: s.glm.continuous("x", x=[svy.Cat("c")]), "[2, 3]"),
        ([1, 2, 3, 4, 3, 4], lambda s: s.glm.ordinal("c", x=["x"]), "[1, 2, 3, 4]"),
        ([1, 2, 3, 4, 3, 4], lambda s: s.glm.multinomial("c", x=["x"]), "[1, 2, 3, 4]"),
    ],
    ids=["level absent", "reference absent", "ordinal", "multinomial"],
)
def test_levels_that_differ_are_refused(second, fit, levels):
    n = 120
    first = [1, 3, 1, 3, 1, 3] if levels == "[2, 3]" else [1, 2, 3, 1, 2, 3]
    d = pl.DataFrame({"c1": first * (n // 6), "c2": second * (n // 6)}).with_columns(
        x=pl.Series(np.random.default_rng(1).normal(size=n))
    )
    s = svy.Sample(d).imputation.declare("c", y_imputed=["c1", "c2"])
    with pytest.raises(ModelError) as err:
        fit(s)
    assert err.value.code == "IMPUTATION_LEVELS_DIFFER"
    assert "'c' takes the levels" in err.value.detail
    assert f"{levels} in imputation 2" in err.value.detail


def test_different_numbers_of_imputations_are_refused(plain):
    s = plain.imputation.declare("pv", y_imputed="pv{}")
    s = s.imputation.declare("hi", y_imputed=["hi1", "hi2"])
    with pytest.raises(DataError, match="'pv' has 5, 'hi' has 2") as err:
        s.glm.binary("hi", x=["pv"])
    assert err.value.code == "IMPUTATION_COUNT_MISMATCH"
    assert err.value.where == "GLM.binary"


@pytest.mark.filterwarnings("ignore:\\[GLM_SEPARATION\\]")
def test_a_coefficient_one_imputation_does_not_identify_has_no_se():
    rng = np.random.default_rng(3)
    g, x = np.tile(["a", "b", "c"], 60), rng.normal(size=180)
    y = [rng.integers(0, 2, 180) for _ in range(3)]
    y[1] = np.where(g == "c", 1, y[1])
    d = pl.DataFrame({"g": g, "x": x} | {f"y{i}": v for i, v in enumerate(y, start=1)})
    s = svy.Sample(d).imputation.declare("y", y_imputed="y{}")
    fit = s.glm.binary("y", x=[svy.Cat("g"), "x"])
    se = {c.term: c.se for c in fit.coefs}
    assert np.isnan(se.pop("g_c"))
    assert all(np.isfinite(list(se.values())))
    assert np.isnan(fit.stats.wald.value)
    assert np.isnan(fit.term_test("g").value)
    assert np.isfinite(fit.term_test("x").value)
    assert [f.code for f in fit.findings] == ["GLM_SEPARATION"]
    assert [w.code for w in s.warnings].count("GLM_SEPARATION") == 1


# ── What the result says ─────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["continuous", "ordinal", "multinomial"])
def test_the_result_says_it_combines_imputations(plain, sample, name):
    fit = MODELS[name](sample, str)
    assert fit.variance == "Taylor + MI"
    assert repr(fit).endswith("imputations=5)")
    for text in (str(fit), fit.__plain_str__()):
        assert "Imputations" in text
        assert "Deviance" not in text
        assert "Iterations" not in text
    st = fit.to_polars(component="stats").row(0, named=True)
    assert (st["n"], st["deviance"], st["iterations"]) == (DATA.height, None, None)
    assert "Imputations" not in str(MODELS[name](plain, lambda y: f"{y}1"))


def test_tables_give_a_df_and_a_missing_information_for_each_row(sample):
    fit = MODELS["binary"](sample, str)
    results = {"p_value": fit, "df": fit.predict(NEW)}
    for before, result in (*results.items(), ("df", fit.margins(at={"x": [3, 6]}))):
        table = result.to_polars()
        assert table["df"].n_unique() == table.height
        assert table["fmi"].is_between(0, 1, closed="none").all()
        assert table.columns[table.columns.index("fmi") - 1] == before


def test_the_printed_df_of_predictions_is_a_range(sample):
    result = MODELS["continuous"](sample, str).predict(NEW)
    low, high = result.df.min(), result.df.max()
    assert f"{low:.1f} to {high:.1f}" in str(result)
    assert f"df={low:.1f} to {high:.1f}" in repr(result)


@pytest.mark.parametrize("name", ["binary", "count", "ordinal", "multinomial"])
def test_a_saved_result_reads_back_as_the_same_table(sample, name):
    fit = MODELS[name](sample, str)
    for result in (fit, fit.predict(NEW), fit.margins(at={"x": [3, 6]})):
        assert_frame_equal(to_polars(from_json(to_json(result))), result.to_polars())
    saved = to_polars(from_json(to_json(fit)), component="stats")
    assert_frame_equal(saved, fit.to_polars(component="stats"))
