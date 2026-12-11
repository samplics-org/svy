# tests/svy/glm/test_glm_ordinal_parallel.py
"""OrdinalFit.parallel_test(): its rows, findings, errors and the ParallelTest result."""

from __future__ import annotations

import gc
import math
import pickle
import warnings
import weakref

import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal
from scipy import stats

import svy

from svy.errors import Code, ModelError, ModelWarning, UnknownNameError
from svy.serialize import from_json, to_json, to_polars


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")


def _frame(n_psu: int = 24, *, seed: int = 7, c_below_3: bool = False) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = 10 * n_psu
    x = rng.normal(size=n)
    g = rng.choice(["a", "b", "c"], n)
    latent = 0.8 * x + 0.5 * (g == "b") + rng.logistic(size=n)
    y = 1 + (latent > -1).astype(np.int64) + (latent > 0) + (latent > 1)
    if c_below_3:
        # Level c only in y = 1, 2: the splits at 2|3 and 3|4 cannot place it.
        y = np.where(g == "c", np.minimum(y, 2), y)
    return pl.DataFrame(
        {"y": y, "x": x, "g": g, "psu": np.repeat(np.arange(n_psu), 10), "w": rng.uniform(1, 3, n)}
    )


def _sample(df: pl.DataFrame | None = None) -> svy.Sample:
    return svy.Sample(_frame() if df is None else df, svy.Design(psu="psu", wgt="w"))


def _test(sample: svy.Sample, **kw) -> svy.glm.ParallelTest:
    return sample.glm.ordinal("y", x=["x", svy.Cat("g")], **kw).parallel_test()


@pytest.fixture(scope="module")
def pt() -> svy.glm.ParallelTest:
    return _test(_sample())


def _codes(result) -> list[str]:
    return [f.code for f in result.findings]


# --- The rows ---


def test_rows_are_the_overall_test_then_each_term(pt):
    # 3 slopes, 4 levels: J - 2 = 2 differences per slope; d = 24 PSUs - 1.
    df = pt.to_polars()
    assert df["term"].to_list() == ["_all_", "x", "g"]
    assert df["df_num"].to_list() == [6.0, 2.0, 4.0]
    assert df["df_den"].to_list() == [23.0] * 3
    assert df["df_den_adj"].to_list() == [18.0, 22.0, 20.0]


def test_adjusted_f_and_p_values_follow_from_f(pt):
    df = pt.to_polars()
    q, d, f = df["df_num"].to_numpy(), df["df_den"].to_numpy(), df["f"].to_numpy()
    f_adj = f * (d - q + 1) / d
    np.testing.assert_allclose(df["f_adj"].to_numpy(), f_adj, rtol=1e-14)
    np.testing.assert_allclose(df["p"].to_numpy(), stats.f.sf(f, q, d), rtol=1e-12)
    np.testing.assert_allclose(df["p_adj"].to_numpy(), stats.f.sf(f_adj, q, d - q + 1), rtol=1e-12)
    assert np.isfinite(f).all() and (f > 0).all()


def test_a_cross_term_is_one_row_over_all_its_columns():
    x = ["x", svy.Cat("g"), svy.Cross("x", svy.Cat("g"))]
    df = _sample().glm.ordinal("y", x=x).parallel_test().to_polars()
    assert df["term"].to_list() == ["_all_", "x", "g", "x:g"]
    assert df["df_num"].to_list() == [10.0, 2.0, 4.0, 4.0]


def test_the_rows_hold_the_wald_pair():
    row = _test(_sample()).tests[1]
    assert isinstance(row, svy.glm.ParallelTestRow)
    assert (row.term, row.wald.df_num, row.wald_adj.df_den) == ("x", 2.0, 22.0)


# --- Findings ---


@pytest.mark.parametrize("n_psu,flagged", [(12, True), (13, False)])
def test_more_contrasts_than_half_the_design_df_is_a_finding(n_psu, flagged):
    # Overall q = 6: d = 11 puts it above d / 2, d = 12 exactly at it.
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        pt = _test(_sample(_frame(n_psu)))
    found = [f for f in pt.findings if f.code == Code.ORDINAL_PARALLEL_UNSTABLE]
    assert bool(found) is flagged
    assert (
        any(getattr(r.message, "code", None) == Code.ORDINAL_PARALLEL_UNSTABLE for r in rec)
        is flagged
    )
    if flagged:
        (w,) = found
        assert w.got == {"_all_": 6.0}
        assert w.expected == {"q_at_most": 5.5}
        assert w.where == "OrdinalFit.parallel_test"
        assert "'_all_' (q=6)" in w.detail and "11 degrees of freedom" in w.detail


def test_a_term_separated_at_a_cut_is_nan_with_a_finding():
    sample = _sample(_frame(c_below_3=True))
    fit = sample.glm.ordinal("y", x=["x", svy.Cat("g")])
    assert Code.ORDINAL_SEPARATION not in _codes(fit)
    with pytest.warns(ModelWarning, match="ORDINAL_PARALLEL_SEPARATION"):
        pt = fit.parallel_test()
    df = pt.to_polars()
    by_term = {r["term"]: r for r in df.iter_rows(named=True)}
    for term in ("_all_", "g"):
        assert all(math.isnan(by_term[term][c]) for c in ("f", "p", "f_adj", "p_adj")), term
    assert all(np.isfinite(by_term["x"][c]) for c in ("f", "p", "f_adj", "p_adj"))
    # NaN rows keep their degrees of freedom.
    assert [by_term[t]["df_den_adj"] for t in ("_all_", "x", "g")] == [18.0, 22.0, 20.0]

    (w,) = [f for f in pt.findings if f.code == Code.ORDINAL_PARALLEL_SEPARATION]
    assert w.var == "g"
    assert w.got == {"not_identified": {"g": ["2|3", "3|4"]}}
    assert "'g' at '2|3', '3|4'" in w.detail
    assert Code.ORDINAL_NOT_CONVERGED not in _codes(pt)
    assert sample.warnings.list(code=Code.ORDINAL_PARALLEL_SEPARATION)


def test_a_cut_that_does_not_converge_is_a_finding():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ModelWarning)
        pt = _test(_sample(), max_iter=1)
    (w,) = [f for f in pt.findings if f.code == Code.ORDINAL_NOT_CONVERGED]
    assert w.where == "OrdinalFit.parallel_test"
    assert w.got == {"cuts": ["1|2", "2|3", "3|4"]}


# --- Errors ---


def test_glm_and_multinomial_fits_have_no_parallel_test():
    sample = _sample()
    fits = {
        "GLMFit": sample.glm.continuous("x", x=[svy.Cat("g")]),
        "MultinomialFit": sample.glm.multinomial("y", x=["x"]),
    }
    for owner, fit in fits.items():
        assert not hasattr(fit, "parallel_test")
        with pytest.raises(UnknownNameError) as err:
            fit.parallel_test()
        assert err.value.title == f"{owner}.parallel_test does not exist"
        assert "sample.glm.ordinal(...).parallel_test()" in err.value.detail


def test_a_fit_without_predictors_has_nothing_to_test():
    fit = _sample().glm.ordinal("y")
    with pytest.raises(ModelError) as err:
        fit.parallel_test()
    assert err.value.code == Code.METHOD_NOT_APPLICABLE
    assert "no predictors" in err.value.detail


def test_a_fit_built_by_hand_cannot_refit_its_splits():
    fit = _sample().glm.ordinal("y", x=["x"])
    bare = svy.glm.OrdinalFit(
        y=fit.y, link=fit.link, levels=fit.levels, stats=fit.stats, coefs=fit.coefs, cuts=fit.cuts
    )
    with pytest.raises(ModelError) as err:
        bare.parallel_test()
    assert err.value.code == Code.MODEL_NOT_FITTED
    assert err.value.where == "OrdinalFit.parallel_test"


# --- The result ---


def test_to_polars_columns_and_settings():
    df = _test(_sample(), link="probit", where=svy.col("g") != "c").to_polars()
    assert df.columns == [
        "term", "y_var", "df_num", "f", "df_den", "p", "f_adj", "df_den_adj", "p_adj",
        "link", "where", "variance",
    ]  # fmt: skip
    assert df.schema["term"] == pl.String and df.schema["f"] == pl.Float64
    assert df["y_var"].unique().to_list() == ["y"]
    assert df["link"].unique().to_list() == ["probit"]
    assert df["variance"].unique().to_list() == ["Taylor"]
    assert df["where"].unique().to_list() == ['g != "c"']
    # g has one dummy in the domain: q = 2 per row.
    assert df["term"].to_list() == ["_all_", "x", "g"]
    assert df["df_num"].to_list() == [4.0, 2.0, 2.0]


def test_serialization_round_trip(pt):
    data = from_json(to_json(pt))
    assert data.kind == "parallel_test"
    assert to_polars(data).equals(pt.to_polars())
    assert [t.term for t in data.tests] == ["_all_", "x", "g"]
    assert [f.code for f in data.findings] == _codes(pt) == [Code.EXPERIMENTAL]


def test_serialization_keeps_nan_and_findings():
    with pytest.warns(ModelWarning, match="ORDINAL_PARALLEL_SEPARATION"):
        pt = _test(_sample(_frame(c_below_3=True)))
    data = from_json(to_json(pt))
    assert to_polars(data).equals(pt.to_polars())
    assert [f.code for f in data.findings] == [Code.ORDINAL_PARALLEL_SEPARATION, Code.EXPERIMENTAL]


def test_printing(pt):
    plain = pt.__plain_str__()
    lines = plain.splitlines()
    assert lines[:2] == ["Parallel-lines test (logit)", "  Modeling : y"]
    header = next(line for line in lines if line.strip().startswith("Term"))
    for h in ("df", "F", "df den", "P>F", "F (adj)", "df den (adj)", "P>F (adj)"):
        assert h in header
    assert next(line for line in lines if line.strip().startswith("All")).split()[1] == "6"
    assert "note: Experimental method [EXPERIMENTAL]" in plain

    rich = str(pt)
    assert "Parallel-lines test (logit)" in rich and "Modeling: y" in rich
    assert repr(pt) == "ParallelTest(y='y', link='logit', tests=3)"


def test_printing_shows_the_domain_and_findings():
    with pytest.warns(ModelWarning, match="ORDINAL_PARALLEL_SEPARATION"):
        pt = _test(_sample(_frame(c_below_3=True)), where=svy.col("x") > -3)
    plain = pt.__plain_str__()
    assert "  where    : x > -3" in plain
    assert "[ORDINAL_PARALLEL_SEPARATION]" in plain and "nan" in plain
    assert "where: x > -3" in str(pt)


def test_method_and_result_are_experimental(pt):
    assert svy.glm.OrdinalFit.parallel_test.__svy_experimental__
    assert svy.glm.ParallelTest.__svy_experimental__
    assert "**Experimental.**" in svy.glm.OrdinalFit.parallel_test.__doc__
    assert Code.EXPERIMENTAL in _codes(pt)


# --- What the fit keeps ---


@pytest.mark.parametrize("design", ["taylor", "domain", "jackknife"])
def test_the_fit_does_not_keep_the_sample_alive(design):
    sample, kw = _sample(), {}
    if design == "domain":
        kw = {"where": svy.col("x") > -1}
    if design == "jackknife":
        sample, kw = sample.weighting.create_jk_wgts(), {"method": "replication"}
    fit = sample.glm.ordinal("y", x=["x", svy.Cat("g")], **kw)
    with_sample = fit.parallel_test().to_polars()

    alive = weakref.ref(sample)
    del sample
    gc.collect()

    assert alive() is None
    assert_frame_equal(fit.parallel_test().to_polars(), with_sample)


def test_findings_are_raised_and_kept_without_the_sample():
    sample = _sample(_frame(c_below_3=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ModelWarning)
        fit = sample.glm.ordinal("y", x=["x", svy.Cat("g")])
    del sample
    gc.collect()

    with pytest.warns(ModelWarning, match="ORDINAL_PARALLEL_SEPARATION"):
        pt = fit.parallel_test()
    assert Code.ORDINAL_PARALLEL_SEPARATION in _codes(pt)


def test_a_pickled_fit_tests_the_same_and_leaves_other_columns_behind():
    df = _frame().with_columns(pl.lit("not_in_the_model").alias("note"))
    fit = _sample(df).glm.ordinal("y", x=["x", svy.Cat("g")])
    payload = pickle.dumps(fit)

    assert b"not_in_the_model" not in payload
    assert_frame_equal(
        pickle.loads(payload).parallel_test().to_polars(), fit.parallel_test().to_polars()
    )
