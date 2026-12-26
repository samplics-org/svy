# tests/svy/imputation/test_reimputed_analyses.py
"""Models, tables and tests of a variable svy imputed once, imputed again in each replicate.

Reference values come from R (scripts/gen_r_reimputation_reference.R). What R does not give is
worked out from the definition: the analysis under each replicate weight, on values imputed with it.
"""

import json
import pickle

from pathlib import Path

import msgspec
import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal
from scipy import stats

import svy

from svy.errors import DataError, ExperimentalWarning, ModelError, SvyError


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

HERE = Path(__file__).parent
DATA = pl.read_csv(HERE.parents[1] / "test_data" / "imputation_24122026.csv").with_columns(
    k=pl.col("x").floor().cast(pl.Int64) % 3,
    bin=(pl.col("x") > 8).cast(pl.Int64),
    two=(pl.col("e") == 1).cast(pl.Int64),
)
R = json.loads((HERE / "reimputation_r_reference.json").read_text())
REP = {"method": "replication"}
IMPUTERS = {
    "mean": {"method": "mean", "cells": "g"},
    "hotdeck": {"method": "hotdeck", "cells": "g", "rng": 1},
    "random_regression": {
        "method": "regression",
        "x": ["x", svy.Cat("g"), svy.Cross("x", svy.Cat("g"))],
        "add_residual": True,
        "rng": 1,
    },
}


def _sample(replicates="bootstrap", data=DATA):
    sample = svy.Sample(data, svy.Design(stratum="st", psu="psu", wgt="w"))
    if replicates == "jackknife":
        return sample.weighting.create_jk_wgts()
    return sample.update_design(rep_wgts=svy.BootstrapWgts(prefix="b", n_reps=20))


def _imputed(name):
    how, _, jackknife = name.partition("_jackknife")
    replicates = "jackknife" if name.endswith("_jackknife") else "bootstrap"
    return _sample(replicates).imputation.impute("y", **IMPUTERS[how])


def _covariance(rep, full, each):
    each = np.array(each)
    deviations = each - (full if rep.variance_center == "estimate" else each.mean(axis=0))
    return deviations.T @ np.diag(rep.coefficients()) @ deviations


def _by_definition(imputations, estimate, data=DATA):
    """The covariance of ``estimate(sample, name)`` over imputations made with each b1 to b20."""

    def under(weight):
        sample = svy.Sample(data, svy.Design(wgt=weight))
        for y, how in imputations.items():
            sample = sample.imputation.impute(y, **how)
        return np.array(estimate(sample, lambda v: f"{v}_imp"))

    rep = svy.BootstrapWgts(prefix="b", n_reps=20)
    return _covariance(rep, None, [under(f"b{i}") for i in range(1, 21)])


def _ests(fit):
    return [c.est for c in fit._coef_rows()]


# ── Models ───────────────────────────────────────────────────────────────────

G = svy.Cat("g")
MODELS = {
    "outcome": lambda m, y="y", **o: m.continuous(y, x=["x", G], **o),
    "predictor": lambda m, y="y", **o: m.continuous("x", x=[y, G], **o),
    "domain": lambda m, y="y", **o: m.continuous("x", x=[G], where=svy.col(y) > 20, **o),
    "binary": lambda m, y="y", **o: m.binary("bin", x=[y], tol=1e-12, **o),
    "count": lambda m, y="y", **o: m.count("k", x=["x"], offset=y, tol=1e-12, **o),
    "ordinal": lambda m, y="y", **o: m.ordinal("k", x=[y], tol=1e-12, **o),
    "multinomial": lambda m, y="y", **o: m.multinomial("k", x=[y], tol=1e-12, **o),
}


@pytest.mark.parametrize(
    "imputer, model",
    [(i, m) for i in R["models"] if i != "level" for m in R["models"][i] if m != "splits"],
)
def test_a_model_matches_r(imputer, model):
    expected = R["models"][imputer][model]
    fit = MODELS[model](_imputed(imputer).glm, **REP)
    # polr() and multinom() stop at the precision of their numerical optimisers.
    rel = 1e-6 if model in ("ordinal", "multinomial") else 1e-9
    assert _ests(fit) == pytest.approx(expected["est"], rel=rel)
    np.testing.assert_allclose(fit.covariance, expected["cov"], rtol=rel)
    se = np.sqrt(np.diag(expected["cov"]))
    assert [c.se for c in fit._coef_rows()] == pytest.approx(se, rel=rel)


def test_an_imputed_category_as_a_predictor_matches_r():
    sample = _sample().imputation.impute("e", method="hotdeck", cells="g", rng=2)
    fit = sample.glm.continuous("x", x=[svy.Cat("e")], **REP)
    assert _ests(fit) == pytest.approx(R["models"]["level"]["est"], rel=1e-10)
    np.testing.assert_allclose(fit.covariance, R["models"]["level"]["cov"], rtol=1e-9)


@pytest.mark.parametrize("imputer", ["mean", "hotdeck", "random_regression", "mean_jackknife"])
def test_the_parallel_lines_test_matches_r(imputer):
    expected = R["models"][imputer]["splits"]
    test = MODELS["ordinal"](_imputed(imputer).glm, **REP).parallel_test()
    v = np.array(expected["cov"])
    difference = expected["est"][1] - expected["est"][0]
    row = next(t for t in test.tests if t.term == "y")
    assert row.wald.value == pytest.approx(
        difference**2 / (v[0, 0] + v[1, 1] - 2 * v[0, 1]), rel=1e-6
    )
    assert test.variance.endswith(" + imputation")


@pytest.mark.parametrize("model", MODELS)
def test_a_model_is_refitted_on_each_replicates_own_values(model):
    data = DATA.with_columns(y=pl.col("y") / 10) if model == "count" else DATA
    sample = _sample(data=data).imputation.impute("y", **IMPUTERS["hotdeck"])
    fit = MODELS[model](sample.glm, **REP)
    v = _by_definition(
        {"y": IMPUTERS["hotdeck"]}, lambda s, name: _ests(MODELS[model](s.glm, name("y"))), data
    )
    np.testing.assert_allclose(fit.covariance, v, rtol=1e-6)


def test_rows_missing_a_predictor_leave_every_refit():
    data = DATA.with_columns(z=pl.when(pl.col("x") > 5).then(pl.col("x").sqrt()))
    how = {"y": IMPUTERS["hotdeck"]}
    sample = _sample(data=data).imputation.impute("y", **how["y"])
    fit = sample.glm.continuous("y", x=["z"], drop_nulls=True, **REP)

    def estimate(s, name):
        return _ests(s.glm.continuous(name("y"), x=["z"], where=svy.col("x") > 5))

    np.testing.assert_allclose(fit.covariance, _by_definition(how, estimate, data), rtol=1e-9)


def test_several_variables_imputed_one_from_the_other():
    how = {
        "e": {"method": "hotdeck", "cells": "g", "rng": 2},
        "y": {"method": "regression", "x": ["x", svy.Cat("e")]},
    }
    sample = _sample()
    for y, options in how.items():
        sample = sample.imputation.impute(y, **options)
    fit = sample.glm.continuous("y", x=["x", svy.Cat("e")], **REP)
    v = _by_definition(how, lambda s, n: _ests(s.glm.continuous(n("y"), x=["x", svy.Cat(n("e"))])))
    np.testing.assert_allclose(fit.covariance, v, rtol=1e-8)


def test_a_model_differs_from_the_ordinary_one_only_in_its_variance():
    sample = _imputed("mean")
    ours, naive = (MODELS["outcome"](sample.glm, v, **REP) for v in ("y", "y_imp"))
    assert (ours.variance, naive.variance) == ("Bootstrap + imputation", "Bootstrap")
    assert _ests(ours) == _ests(naive)
    for field in ("n", "deviance", "iterations", "scale", "r_squared"):
        assert getattr(ours.stats, field) == getattr(naive.stats, field)
    assert ours.stats.wald.df_den == naive.stats.wald.df_den
    b, v = np.array(_ests(ours))[1:], ours.covariance[1:, 1:]
    assert ours.stats.wald.value == pytest.approx(b @ np.linalg.solve(v, b) / len(b))
    row = ours.coefs[1]
    assert row.wald.value == pytest.approx(row.est / row.se)
    assert (row.uci - row.est) / row.se == pytest.approx(stats.t.ppf(0.975, row.wald.df))
    assert row.fmi is None


def test_what_follows_a_fit_uses_its_covariance():
    fit = MODELS["outcome"](_imputed("hotdeck").glm, **REP)
    v = fit.covariance
    # A linear model's average effect, and the difference of two levels, are its coefficients.
    effect = fit.margins(variables="x").to_polars()
    assert effect["se"].to_list() == pytest.approx([np.sqrt(v[1, 1])])
    assert effect["variance"].to_list() == ["Bootstrap + imputation"]
    difference = fit.contrast({"d": svy.estd("g_3") - svy.estd("g_2")}).estimates[0]
    assert difference.se == pytest.approx(np.sqrt(v[2, 2] + v[3, 3] - 2 * v[2, 3]))
    at = np.array([1.0, 7.0, 0.0, 1.0])
    predicted = fit.predict(pl.DataFrame({"x": [7.0], "g": [3]}))
    assert predicted.se == pytest.approx([np.sqrt(at @ v @ at)])


@pytest.mark.parametrize("center", ["rep_mean", "estimate"])
@pytest.mark.parametrize("replicates", ["bootstrap", "jackknife"])
@pytest.mark.parametrize("model", MODELS)
def test_nothing_missing_is_the_ordinary_fit(model, replicates, center):
    # Unequal strata give the jackknife's replicates different coefficients.
    data = DATA.with_columns(y=pl.col("y").fill_null(22.0) / 10).filter(pl.col("psu") != 1)
    sample = _sample(replicates, data)
    rep = msgspec.structs.replace(sample.design.rep_wgts, variance_center=center)
    sample = sample.update_design(rep_wgts=rep)
    fit = {
        **MODELS,
        "domain": lambda m, **o: m.continuous("x", x=[G], where=svy.col("y") > 2, **o),
    }
    imputed = sample.imputation.impute("y", method="mean")
    ours, ordinary = (fit[model](s.glm, **REP) for s in (imputed, sample))
    assert ours.variance == f"{ordinary.variance} + imputation"
    np.testing.assert_allclose(ours.covariance, ordinary.covariance, rtol=1e-8)
    assert_frame_equal(
        ours.to_polars().drop("variance", strict=False),
        ordinary.to_polars().drop("variance", strict=False),
        rel_tol=1e-8,
    )
    assert ours.stats.wald.p_value == pytest.approx(ordinary.stats.wald.p_value, rel=1e-6)
    assert getattr(ours.stats, "aic", None) == pytest.approx(getattr(ordinary.stats, "aic", None))


def test_a_model_without_the_imputed_variable_is_the_ordinary_one():
    fits = [s.glm.continuous("x", x=[G], **REP) for s in (_imputed("mean"), _sample())]
    assert fits[0].variance == "Bootstrap"
    np.testing.assert_array_equal(fits[0].covariance, fits[1].covariance)


def test_the_deprecated_fit_imputes_again_too():
    sample = _imputed("mean")
    with pytest.warns(DeprecationWarning):
        old = sample.glm.fit("bin", x=["y"], family="binomial", tol=1e-12, **REP)
    np.testing.assert_array_equal(old.covariance, MODELS["binary"](sample.glm, **REP).covariance)


def test_a_saved_fit_leaves_other_columns_behind_and_tests_the_same():
    sample = _sample(data=DATA.with_columns(note=pl.lit("not_in_the_model")))
    fit = MODELS["ordinal"](sample.imputation.impute("y", **IMPUTERS["hotdeck"]).glm, **REP)
    payload = pickle.dumps(fit)
    assert b"not_in_the_model" not in payload
    assert_frame_equal(
        pickle.loads(payload).parallel_test().to_polars(), fit.parallel_test().to_polars()
    )


def test_a_replicate_without_a_level_of_the_model_is_refused_as_without_imputation():
    # b1 leaves out the PSUs of stratum 1, the only ones where the level "z" is.
    data = DATA.with_columns(
        r=pl.when(pl.col("st") == 1).then(pl.lit("z")).otherwise(pl.lit("a")),
        b1=pl.when(pl.col("st") == 1).then(0.0).otherwise("b1"),
    )
    for sample in (_sample(data=data), _sample(data=data).imputation.impute("y", method="mean")):
        with pytest.raises(ModelError, match="Refit with replicate weight 'b1' failed") as err:
            sample.glm.continuous("y", x=[svy.Cat("r")], drop_nulls=True, **REP)
        assert err.value.code == "REPLICATE_FIT_FAILED"


# ── Tests of means and ranks ─────────────────────────────────────────────────


def _means(result):
    return [e.est for e in result.estimates] + [t.diff for t in result.tests]


@pytest.mark.parametrize("imputer", ["mean", "hotdeck", "mean_jackknife", "hotdeck_jackknife"])
def test_a_t_test_matches_r(imputer):
    expected = R["tests"][imputer]["ttest"]
    result = _imputed(imputer).categorical.ttest("y", group="bin", mean_h0=1, **REP)
    (test,) = result.tests
    se = np.sqrt(np.diag(expected["cov"]))
    assert _means(result) == pytest.approx(expected["est"], rel=1e-10)
    assert [e.se for e in result.estimates] + [test.se] == pytest.approx(se, rel=1e-9)
    # As without imputation, the df is one less than that of the replicates.
    df = (15 if "jackknife" in imputer else 19) - 1
    t = (expected["est"][2] - 1) / se[2]
    assert (test.t, test.df) == pytest.approx((t, df))
    assert test.p_value == pytest.approx(2 * stats.t.sf(abs(t), df))
    assert test.uci - test.diff == pytest.approx(stats.t.ppf(0.975, df) * se[2])
    low = result.estimates[0]
    assert (low.lci, low.cv) == pytest.approx(
        (low.est - stats.t.ppf(0.975, df) * se[0], abs(se[0] / low.est))
    )
    assert (test.fmi, low.fmi) == (None, None)
    assert result.variance.endswith(" + imputation")


@pytest.mark.parametrize("imputer", ["mean", "hotdeck", "mean_jackknife"])
def test_a_paired_t_test_matches_r(imputer):
    expected = R["tests"][imputer]["paired"]
    result = _imputed(imputer).categorical.ttest("y", y_pair="x", alternative="less", **REP)
    (test,) = result.tests
    assert test.diff == pytest.approx(expected["est"][0], rel=1e-10)
    assert test.se == pytest.approx(np.sqrt(expected["cov"][0][0]), rel=1e-9)
    assert test.p_value == pytest.approx(stats.t.cdf(test.diff / test.se, test.df))


def test_a_test_against_a_mean():
    (test,) = _imputed("mean").categorical.ttest("y", mean_h0=20, **REP).tests
    (mean,) = _imputed("mean").estimation.mean("y", **REP).estimates
    assert (test.diff, test.se) == pytest.approx((mean.est - 20, mean.se))
    assert test.t == pytest.approx((mean.est - 20) / mean.se)


RANKS = {
    "rank": lambda c, y="y", g="g", **o: c.ranktest(y, group="bin", **o),
    "rank_domain": lambda c, y="y", **o: c.ranktest(y, group="bin", where=svy.col("g") == 2, **o),
    "rank_normal": lambda c, y="y", **o: c.ranktest(y, group="g", score="vander-waerden", **o),
    "rank_median": lambda c, y="y", **o: c.ranktest(y, group="g", score="median", **o),
}


def _check_rank(test, expected, df):
    if test._two_sample:
        (est,), ((var,),) = expected["est"], expected["cov"]
        assert (test.diff, test.se) == pytest.approx((est, np.sqrt(var)), rel=1e-9)
        assert (test.t, test.df) == pytest.approx((est / np.sqrt(var), df - 1))
        assert test.p_value == pytest.approx(2 * stats.t.sf(abs(test.t), df - 1))
    else:
        assert test.f == pytest.approx(expected["f"][0], rel=1e-9)
        assert (test.df_num, test.df_den) == (2, df - 2)
        assert test.p_value == pytest.approx(stats.f.sf(test.f, 2, df - 2))


@pytest.mark.parametrize("rank", RANKS)
@pytest.mark.parametrize("imputer", ["mean", "hotdeck", "mean_jackknife"])
def test_a_rank_test_matches_r(imputer, rank):
    (test,) = RANKS[rank](_imputed(imputer).categorical, **REP).tests
    _check_rank(test, R["tests"][imputer][rank], 15 if "jackknife" in imputer else 19)


def test_imputed_groups_match_r():
    sample = _sample()
    for y in ("two", "e"):
        sample = sample.imputation.impute(y, method="hotdeck", cells="g", rng=2)
    cat, expected = sample.categorical, R["tests"]["group"]
    result = cat.ttest("x", group="two", **REP)
    assert _means(result) == pytest.approx(expected["ttest"]["est"], rel=1e-10)
    se = np.sqrt(np.diag(expected["ttest"]["cov"]))
    assert [*(e.se for e in result.estimates), result.tests[0].se] == pytest.approx(se, rel=1e-9)
    _check_rank(cat.ranktest("x", group="two", **REP).tests[0], expected["rank"], 19)
    _check_rank(cat.ranktest("x", group="e", **REP).tests[0], expected["rank_several"], 19)


def test_a_score_of_the_users_own():
    cat = _imputed("hotdeck").categorical
    ours = cat.ranktest("y", group="bin", score_fn=lambda rank, n: rank / n, by="g", **REP)
    named = cat.ranktest("y", group="bin", by="g", **REP)
    assert [t.by_level for t in ours.tests] == [(1,), (2,), (3,)]
    assert [t.se for t in ours.tests] == pytest.approx([t.se for t in named.tests])
    alone = RANKS["rank_domain"](cat, **REP).tests[0]
    assert (named.tests[1].diff, named.tests[1].se) == pytest.approx((alone.diff, alone.se))


def test_a_t_test_in_imputed_domains():
    how = {"e": {"method": "hotdeck", "cells": "g", "rng": 2}}
    sample = _sample().imputation.impute("e", **how["e"])
    call = lambda s, e: s.categorical.ttest("x", group="bin", by=[e], where=svy.col(e) < 3)  # noqa: E731
    result = sample.categorical.ttest("x", group="bin", by=["e"], where=svy.col("e") < 3, **REP)
    v = _by_definition(how, lambda s, name: _means(call(s, name("e"))))
    se = [r.se for r in (*result.estimates, *result.tests)]
    assert se == pytest.approx(np.sqrt(np.diag(v)), rel=1e-9)
    assert [t.by_level for t in result.tests] == [(1,), (2,)]


# ── Tables ───────────────────────────────────────────────────────────────────


@pytest.fixture
def categories():
    sample = _sample()
    for y in ("e", "two"):
        sample = sample.imputation.impute(y, method="hotdeck", cells="g", rng=2)
    return sample


def _by_column(table):
    return sorted(table.estimates, key=lambda c: (c.col, c.row))


def test_a_table_matches_r(categories):
    expected = R["tests"]["table"]
    table = categories.categorical.tabulate("e", "bin", **REP)
    cells, se = _by_column(table), np.sqrt(np.diag(expected["shares"]["cov"]))
    assert [c.est for c in cells] == pytest.approx(expected["shares"]["est"], rel=1e-10)
    assert [c.se for c in cells] == pytest.approx(se, rel=1e-9)
    assert table.stats.chisq.value == pytest.approx(expected["chisq"][0], rel=1e-9)
    assert table.stats.chisq.p_value == pytest.approx(expected["p_chisq"][0], rel=1e-9)
    f = table.stats.f
    assert (f.value, f.df_num) == pytest.approx((expected["f"][0], expected["df_num"][0]))
    assert f.df_den == pytest.approx(19 * f.df_num)
    assert f.p_value == pytest.approx(stats.f.sf(f.value, f.df_num, f.df_den))
    cell = cells[0]
    logit = np.log(cell.est / (1 - cell.est))
    half = stats.t.ppf(0.975, 19) * cell.se / (cell.est * (1 - cell.est))
    limits = 1 / (1 + np.exp(-(logit - half))), 1 / (1 + np.exp(-(logit + half)))
    assert (cell.lci, cell.uci) == pytest.approx(limits)
    assert cell.cv == pytest.approx(cell.se / cell.est)
    assert (cell.fmi, table.variance) == (None, "Bootstrap + imputation")


def test_the_units_of_a_table(categories):
    cat, expected = categories.categorical, R["tests"]["table"]
    totals = _by_column(cat.tabulate("e", "bin", units="count", **REP))
    se = np.sqrt(np.diag(expected["totals"]["cov"]))
    assert [c.est for c in totals] == pytest.approx(expected["totals"]["est"], rel=1e-10)
    assert [c.se for c in totals] == pytest.approx(se, rel=1e-9)
    assert totals[0].uci - totals[0].est == pytest.approx(stats.t.ppf(0.975, 19) * se[0])
    shares = _by_column(cat.tabulate("e", "bin", **REP))
    for scale, option in ((100, {"units": "percent"}), (5000, {"count_total": 5000})):
        scaled = _by_column(cat.tabulate("e", "bin", **option, **REP))
        for field in ("est", "se", "lci", "uci"):
            values = [getattr(c, field) / scale for c in scaled]
            assert values == pytest.approx([getattr(c, field) for c in shares])


@pytest.mark.parametrize("share_of", ["row", "col"])
def test_the_shares_of_a_row_or_column_are_proportions_by_domain(categories, share_of):
    table = categories.categorical.tabulate("e", "two", share_of=share_of, units="percent", **REP)
    y, by = ("two", "e") if share_of == "row" else ("e", "two")
    shares = {
        (str(p.y_level), str(p.by_level[0])): (100 * p.est, 100 * p.se)
        for p in categories.estimation.prop(y, by=by, **REP).estimates
    }
    for c in table.estimates:
        key = (c.col, c.row) if share_of == "row" else (c.row, c.col)
        assert (c.est, c.se) == pytest.approx(shares[key])
    assert [(c.row, c.col) for c in table.estimates] == [
        (e, t) for e in "123" for t in "01" if (e, t) in {(c.row, c.col) for c in table.estimates}
    ]
    assert table.share_of == share_of
    assert table.variance == "Bootstrap + imputation"
    assert table.stats == categories.categorical.tabulate("e", "two", **REP).stats


def test_a_one_way_table_is_the_proportions(categories):
    table = categories.categorical.tabulate("e", where=svy.col("two") == 0, **REP)
    shares = categories.estimation.prop("e", where=svy.col("two") == 0, **REP).estimates
    assert [c.se for c in table.estimates] == pytest.approx([p.se for p in shares])
    assert table.stats is None


CALLS = {
    "tabulate": lambda c, **o: c.tabulate("k", "bin", **o),
    "tabulate_count": lambda c, **o: c.tabulate("bin", "k", units="count", **o),
    "tabulate_row": lambda c, **o: c.tabulate("k", "bin", share_of="row", **o),
    "ttest": lambda c, **o: c.ttest("y", group="bin", alternative="greater", **o),
    "ttest_by": lambda c, **o: c.ttest("y", group="bin", by=["g", "k"], **o),
    "ttest_one": lambda c, **o: c.ttest("y", mean_h0=21, where=svy.col("k") > 0, **o),
    "rank": lambda c, **o: c.ranktest("y", group="k", by="g", **o),
    "rank_two": lambda c, **o: c.ranktest("y", group="bin", alternative="less", **o),
    "rank_own": lambda c, **o: c.ranktest("y", group="bin", score_fn=lambda r, n: r**2, **o),
}


@pytest.mark.parametrize("center", ["rep_mean", "estimate"])
@pytest.mark.parametrize("replicates", ["bootstrap", "jackknife"])
@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_nothing_missing_is_the_ordinary_result(call, replicates, center):
    data = DATA.with_columns(pl.col("y").fill_null(22.0), pl.col("k").cast(pl.Float64))
    sample = _sample(replicates, data.filter(pl.col("psu") != 1))
    rep = msgspec.structs.replace(sample.design.rep_wgts, variance_center=center)
    sample = sample.update_design(rep_wgts=rep)
    imputed = sample.imputation.impute("y", method="mean").imputation.impute("k", method="mean")
    if replicates == "bootstrap":
        imputed = imputed.imputation.impute("bin", method="hotdeck", rng=1)
    ours, ordinary = (call(s.categorical, **REP) for s in (imputed, sample))
    assert ours.variance == f"{ordinary.variance} + imputation"
    assert_frame_equal(
        ours.to_polars().drop("variance"), ordinary.to_polars().drop("variance"), rel_tol=1e-9
    )
    if getattr(ordinary, "stats", None) is not None:
        assert ours.stats.f.p_value == pytest.approx(ordinary.stats.f.p_value, rel=1e-8)
        assert ours.stats.chisq.p_value == pytest.approx(ordinary.stats.chisq.p_value, rel=1e-8)


# ── Replicates that differ from the full sample ──────────────────────────────

SMALL = pl.DataFrame(
    {
        "g": ["a", "a", "a", "b", "b", "b"],
        "y": [1.0, 2.0, 4.0, 3.0, 5.0, 9.0],
        "z": [1.0, None, 3.0, 4.0, 5.0, 6.0],
        "w": [1.0] * 6,
        "r1": [1.0, 2.0, 1.0, 0.0, 0.0, 0.0],  # nobody in b
        "r2": [1.0, 1.0, 1.0, 2.0, 0.0, 1.0],
        "r3": [0.0, 1.0, 2.0, 1.0, 1.0, 1.0],
    }
)
SMALL_DESIGN = svy.Design(wgt="w", rep_wgts=svy.BootstrapWgts(prefix="r", n_reps=3))


def test_a_group_absent_from_a_replicate_has_no_standard_error():
    sample = svy.Sample(SMALL, SMALL_DESIGN).imputation.impute("g", method="hotdeck", rng=1)
    result = sample.categorical.ttest("y", group="g", **REP)
    (test,) = result.tests
    assert test.diff == pytest.approx(17 / 3 - 7 / 3)
    assert np.isnan([test.se, test.t, test.p_value, test.lci, result.estimates[1].se]).all()
    assert result.estimates[0].se == pytest.approx(np.std([9 / 4, 7 / 3, 10 / 3]))


def test_a_domain_absent_from_a_replicate():
    sample = svy.Sample(SMALL, SMALL_DESIGN).imputation.impute("g", method="hotdeck", rng=1)
    b = {"where": svy.col("g") == "b", **REP}
    table = sample.categorical.tabulate("y", units="count", **b)
    assert [c.se for c in table.estimates] == pytest.approx(
        [np.std([0, 2, 1]), np.std([0, 0, 1]), np.std([0, 1, 1])]
    )
    assert np.isnan([c.se for c in sample.categorical.tabulate("y", **b).estimates]).all()


# The donors are the first four rows; the other eight are imputed, and compared.
DRAWN = pl.DataFrame(
    {
        "c": ["a", "a", "b", "b", *[None] * 8],
        "x": [0.0, 0.0, 0.0, 0.0, 6.0, 2.0, 8.0, 3.0, 5.0, 1.0, 7.0, 4.0],
        "g": [0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0],
        "w": [1.0] * 12,
        "r1": [2.0, 2.0, 0.0, 0.0, *[1.0, 2.0] * 4],  # nobody is imputed to b
        "r2": [1.0, 0.0, 2.0, 1.0, *[1.0, 2.0, 0.0, 1.0] * 2],
        "r3": [7.0, 1.0, 1.0, 1.0, *[2.0, 1.0] * 4],
    }
)
SHARE_OF_A = {"w": 0.5, "r1": 1.0, "r2": 0.25, "r3": 0.8}


@pytest.fixture
def drawn():
    sample = svy.Sample(DRAWN, SMALL_DESIGN).imputation.impute("c", method="hotdeck", rng=0)
    draws = sample.data["__svy_draw_c"].to_numpy()[4:]
    x, g = (DRAWN[v].to_numpy()[4:] for v in ("x", "g"))
    in_b = {r: draws >= share for r, share in SHARE_OF_A.items()}
    assert (sample.data["c_imp"][4:] == "b").to_list() == in_b["w"].tolist()
    return sample, x, g, in_b


def test_a_table_of_a_domain_nobody_was_imputed_to(drawn):
    sample, x, g, in_b = drawn
    given = {"where": (svy.col("x") > 0) & (svy.col("c") == "b"), **REP}
    counts = sample.categorical.tabulate("g", units="count", **given).estimates
    each = [
        [(DRAWN[r].to_numpy()[4:] * (in_b[r] & (g == j))).sum() for j in (0, 1)]
        for r in ("r1", "r2", "r3")
    ]
    assert each[0] == [0, 0]
    assert [c.est for c in counts] == [(in_b["w"] & (g == j)).sum() for j in (0, 1)]
    assert [c.se for c in counts] == pytest.approx(np.std(each, axis=0))
    shares = sample.categorical.tabulate("g", **given).estimates
    assert np.isnan([c.se for c in shares]).all()


def test_a_rank_test_where_replicates_lack_a_group_or_the_domain(drawn):
    sample, x, g, in_b = drawn
    full = in_b["w"]
    n = full.sum()

    def score(value):
        below, at = (x[full] < value).sum(), (x[full] == value).sum()
        return (below + at / 2) / n

    s = np.array([score(v) for v in x])
    mean = [s[full & (g == j)].mean() for j in (0, 1)]
    size = [(full & (g == j)).sum() for j in (0, 1)]
    each = []
    for r in ("r1", "r2", "r3"):
        w = DRAWN[r].to_numpy()[4:] * in_b[r]
        first, second = ((w * (s - mean[j]))[g == j].sum() / size[j] for j in (0, 1))
        each.append(second - first)
    # r1 has nobody in b, and r3 nobody of one group there.
    assert not in_b["r1"].any()
    assert len(set(g[in_b["r3"]])) == 1 and each[2] != 0
    result = sample.categorical.ranktest("x", group="g", by="c", where=svy.col("x") > 0, **REP)
    test = next(t for t in result.tests if t.by_level == ("b",))
    assert test.diff == pytest.approx(mean[1] - mean[0])
    assert test.se == pytest.approx(np.std(each))


def test_a_domain_with_one_group_has_no_test():
    data = SMALL.with_columns(d=pl.Series([1, 1, 2, 1, 1, 1]))
    sample = svy.Sample(data, SMALL_DESIGN).imputation.impute("y", method="mean")
    ordinary = svy.Sample(data, SMALL_DESIGN)
    for test in ("ttest", "ranktest"):
        ours, theirs = (
            getattr(s.categorical, test)("y", group="g", by="d", **REP) for s in (sample, ordinary)
        )
        assert np.isnan([ours.tests[1].diff, ours.tests[1].se, ours.tests[1].p_value]).all()
        assert ours.tests[1].by_level == theirs.tests[1].by_level == (2,)


INTO_DOMAIN = {
    "mean": lambda s, **o: s.estimation.mean("u", **o),
    "glm": lambda s, **o: s.glm.continuous("u", x=["x"], **o),
    "ttest": lambda s, **o: s.categorical.ttest("u", group="bin", **o),
    "ranktest": lambda s, **o: s.categorical.ranktest("u", group="g", **o),
    "tabulate": lambda s, **o: s.categorical.tabulate("v", **o),
}


@pytest.mark.parametrize("analysis", INTO_DOMAIN)
def test_a_missing_value_a_replicate_brings_into_the_domain_is_left_out(analysis):
    # u and v are complete where the completed y is above 25, but not where a replicate's is.
    sample = _imputed("hotdeck")
    above = pl.col("y_imp") > 25
    sample = sample.wrangling.mutate(
        {"u": pl.when(above).then("x"), "v": pl.when(above).then("k")}
    )
    domain = {"where": svy.col("y") > 25, **REP}
    ours, dropped = (INTO_DOMAIN[analysis](sample, drop_nulls=d, **domain) for d in (False, True))
    assert_frame_equal(ours.to_polars(), dropped.to_polars())
    assert ours.variance == "Bootstrap + imputation"


def test_a_level_from_outside_the_domain_is_not_taken_for_the_reference():
    # The donors of row 1 are rows 2 to 4; row 4, outside the domain, has the level "z".
    data = pl.DataFrame(
        {
            "e": [None, "a", "b", "z", "a", "b", "b"],
            "c": [1, 1, 1, 1, 2, 2, 2],
            "inside": [True, True, True, False, True, True, True],
            "x": [10.0, 1.0, 2.0, 50.0, 3.0, 5.0, 4.0],
            "w": [1.0] * 7,
            "r1": [1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0],
            "r2": [1.0, 0.0, 0.0, 9.0, 1.0, 1.0, 2.0],  # row 1 becomes z
            "r3": [2.0, 1.0, 1.0, 0.0, 1.0, 2.0, 1.0],
        }
    )
    sample = svy.Sample(data, SMALL_DESIGN)
    sample = sample.imputation.impute("e", method="hotdeck", cells="c", rng=1)
    drawn = sample.data["__svy_draw_e"][0]
    level = "a" if drawn < 1 / 3 else "b"
    assert drawn < 2 / 3 and (drawn < 1 / 2) == (level == "a")
    fit = sample.glm.continuous("x", x=[svy.Cat("e")], where=svy.col("inside"), **REP)
    each = []
    for r in ("r1", "r2", "r3"):
        e = data["e"].fill_null("z" if r == "r2" else level).to_numpy()
        w = data[r].to_numpy() * data["inside"].to_numpy()
        a, b = (np.average(data["x"], weights=w * (e == v)) for v in "ab")
        each.append([a, b - a])
    v = _covariance(sample.design.rep_wgts, None, each)
    np.testing.assert_allclose(fit.covariance, v, rtol=1e-9)


LOSES_DONORS = {
    "GLM.continuous": lambda s: s.glm.continuous("y", x=["x"], **REP),
    "GLM.ordinal": lambda s: s.glm.ordinal("k", x=["y"], **REP),
    "Sample.categorical.ttest": lambda s: s.categorical.ttest("y", group="bin", **REP),
    "Sample.categorical.ranktest": lambda s: s.categorical.ranktest("y", group="g", **REP),
    "Sample.categorical.tabulate": lambda s: s.categorical.tabulate("y", "bin", **REP),
}


@pytest.mark.parametrize("where", LOSES_DONORS)
def test_replicates_without_donors_are_reported_once(where):
    # In b1 and b2, the respondents of g = 1 have no weight.
    respondent = (pl.col("g") == 1) & pl.col("y").is_not_null()
    data = DATA.with_columns(
        pl.when(respondent).then(0.0).otherwise(b).alias(b) for b in ("b1", "b2")
    ).with_columns((pl.col("y") / 10).round() * 10)
    sample = _sample(data=data).imputation.impute("y", method="hotdeck", cells="g", rng=1)
    with pytest.warns(svy.errors.EstimationWarning, match="In 2 of the 20 replicates") as caught:
        LOSES_DONORS[where](sample)
    # The experimental notice comes once per process, so only when an analysis runs first.
    (lost,) = [w.message for w in caught if not isinstance(w.message, ExperimentalWarning)]
    assert (lost.code, lost.where) == ("IMPUTATION_DONORS_LOST", where)


# ── Refusals ─────────────────────────────────────────────────────────────────

ANALYSES = {
    "GLM.continuous": lambda s, **o: s.glm.continuous("y", x=["x"], **o),
    "GLM.binary": lambda s, **o: s.glm.binary("bin", x=["y"], **o),
    "GLM.count": lambda s, **o: s.glm.count("k", x=["x"], where=svy.col("y") > 20, **o),
    "GLM.ordinal": lambda s, **o: s.glm.ordinal("k", x=["y"], **o),
    "GLM.multinomial": lambda s, **o: s.glm.multinomial("k", x=["y"], **o),
    "Sample.categorical.ttest": lambda s, **o: s.categorical.ttest("y", group="bin", **o),
    "Sample.categorical.ranktest": lambda s, **o: s.categorical.ranktest("y", group="bin", **o),
    "Sample.categorical.tabulate": lambda s, **o: s.categorical.tabulate(
        "bin", where=svy.col("y") > 20, **o
    ),
}


TAYLOR_REFUSED = (
    "GLM.count",
    "GLM.ordinal",
    "GLM.multinomial",
    "Sample.categorical.ranktest",
    "Sample.categorical.tabulate",
)


@pytest.mark.parametrize("where", TAYLOR_REFUSED)
def test_taylor_is_refused(where):
    with pytest.raises(DataError, match="'y' was imputed by svy") as err:
        ANALYSES[where](_imputed("mean"))
    assert (err.value.code, err.value.where) == ("IMPUTATION_NEEDS_REPLICATION", where)
    for way_out in ('method="replication"', "n_imputations=5", "'y_imp'"):
        assert way_out in err.value.hint


@pytest.mark.parametrize("where", ANALYSES)
def test_a_design_without_replicate_weights_is_refused(where):
    sample = svy.Sample(DATA, svy.Design(wgt="w")).imputation.impute("y", **IMPUTERS["mean"])
    with pytest.raises(SvyError, match="create_") as err:
        ANALYSES[where](sample, **REP)
    assert err.value.code == "REP_WGTS_MISSING"


JACKKNIFE_REFUSED = {
    "a predictor": lambda s: s.glm.continuous("x", x=["y"], **REP),
    "a domain of a model": lambda s: s.glm.continuous("y", x=["x"], where=svy.col("y") > 9, **REP),
    "an offset": lambda s: s.glm.count("k", x=["x"], offset="y", **REP),
    "another family": lambda s: s.glm.continuous("y", x=["x"], family="gamma", **REP),
    "an ordinal outcome": lambda s: s.glm.ordinal("e", x=["x"], **REP),
    "groups": lambda s: s.categorical.ttest("x", group="two", **REP),
    "a domain of a t test": lambda s: s.categorical.ttest(
        "y", group="bin", where=svy.col("y") > 9, **REP
    ),
    "domains": lambda s: s.categorical.ttest("y", group="bin", by="e", **REP),
    "ranks": lambda s: s.categorical.ranktest("y", group="bin", **REP),
    "a table": lambda s: s.categorical.tabulate("e", **REP),
}


@pytest.mark.parametrize("call", JACKKNIFE_REFUSED.values(), ids=JACKKNIFE_REFUSED)
def test_what_a_jackknife_cannot_follow_is_refused(call):
    sample = _imputed("hotdeck_jackknife")
    for y in ("e", "two"):
        sample = sample.imputation.impute(y, method="hotdeck", cells="g", rng=2)
    with pytest.raises(DataError, match="was imputed at random") as err:
        call(sample)
    assert err.value.code == "METHOD_NOT_APPLICABLE"
    assert "create_bs_wgts" in err.value.hint


def test_one_and_several_imputations_do_not_mix():
    sample = _imputed("mean").imputation.impute("e", method="hotdeck", n_imputations=3, rng=1)
    for call in (
        lambda: sample.glm.continuous("y", x=[svy.Cat("e")], **REP),
        lambda: sample.categorical.ranktest("y", group="e", **REP),
    ):
        with pytest.raises(DataError, match="'e' was imputed with 3 imputations") as err:
            call()
        assert err.value.code == "IMPUTATION_COUNT_MISMATCH"


def test_a_dispersion_still_has_to_be_given():
    sample = _imputed("mean")
    with pytest.raises(ModelError) as err:
        sample.glm.count("k", x=["y"], family="negative_binomial", **REP)
    assert err.value.code == "NB_REPLICATE_THETA"
    fit = sample.glm.count("k", x=["y"], family="negative_binomial", theta=3.0, **REP)
    assert fit.variance == "Bootstrap + imputation"


def test_an_imputation_out_of_date_is_refused():
    sample = _imputed("mean").wrangling.mutate({"y": svy.col("y") + 1})
    for call in (ANALYSES["GLM.binary"], ANALYSES["Sample.categorical.ttest"]):
        with pytest.raises(DataError) as err:
            call(sample, **REP)
        assert err.value.code == "IMPUTATION_OUTDATED"


def test_the_sample_is_left_alone():
    sample = _imputed("mean")
    before, records = sample.data, sample._imputation
    for analysis in ANALYSES.values():
        analysis(sample, **REP)
    assert sample.data.equals(before)
    assert sample._imputation == records
    assert sample.design.wgt == "w"
    assert not sample.warnings
