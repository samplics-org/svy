# tests/svy/glm/test_glm_design_columns_as_covariates.py
"""
A covariate may be a design column: the weight, stratum, PSU, offset or a replicate weight.

Reference values from R survey 4.5, epsilon = 1e-12:

    ds <- svydesign(id = ~1, strata = ~stype, weights = ~pw, data = apistrat)
    dc <- svydesign(id = ~dnum, weights = ~pw, data = apiclus1)
    svyglm(api00 ~ ell + pw, design = ds)
    svyglm(api00 ~ ell + dnum, design = dc)
    svyglm(api.stu ~ ell + logenroll + offset(logenroll), design = ds, family = quasipoisson())
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy


DATA_DIR = Path(__file__).resolve().parents[2] / "test_data"

RTOL = 1e-6
TOL_TIGHT = 1e-12


def _coefs(fit):
    return {c.term: c for c in fit.coefs}


@pytest.fixture
def apistrat():
    return (
        pl.read_csv(DATA_DIR / "apistrat.csv")
        .rename({"api.stu": "api_stu"})
        .with_columns(pl.col("enroll").log().alias("logenroll"))
    )


@pytest.fixture
def apiclus1():
    return pl.read_csv(DATA_DIR / "apiclus1.csv")


def test_weight_as_covariate_matches_r(apistrat):
    sample = svy.Sample(apistrat, svy.Design(stratum="stype", wgt="pw"))
    coefs = _coefs(sample.glm.continuous("api00", x=["ell", "pw"], tol=TOL_TIGHT))

    terms = ["_intercept_", "ell", "pw"]
    np.testing.assert_allclose(
        [coefs[t].est for t in terms],
        [647.52469111210814, -4.01616669997293, 2.90096414599109],
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        [coefs[t].se for t in terms],
        [16.152236275124647, 0.311680392926114, 0.474224738043064],
        rtol=RTOL,
    )
    assert coefs["pw"].wald.df == 195  # 200 rows - 3 strata - 2 slopes


def test_psu_as_covariate_matches_r(apiclus1):
    sample = svy.Sample(apiclus1, svy.Design(psu="dnum", wgt="pw"))
    coefs = _coefs(sample.glm.continuous("api00", x=["ell", "dnum"], tol=TOL_TIGHT))

    terms = ["_intercept_", "ell", "dnum"]
    np.testing.assert_allclose(
        [coefs[t].est for t in terms],
        [830.801107513068700, -4.027523593229911, -0.183490547423637],
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        [coefs[t].se for t in terms],
        [20.753767317641959, 0.438939945686227, 0.044616247882114],
        rtol=RTOL,
    )
    assert coefs["dnum"].wald.df == 12  # 15 PSUs - 1 - 2 slopes


def test_offset_as_covariate_matches_r(apistrat):
    sample = svy.Sample(apistrat, svy.Design(stratum="stype", wgt="pw"))
    fit = sample.glm.count(
        "api_stu",
        x=["ell", "logenroll"],
        family="poisson",
        offset="logenroll",
        tol=TOL_TIGHT,
    )
    coefs = _coefs(fit)

    terms = ["_intercept_", "ell", "logenroll"]
    np.testing.assert_allclose(
        [coefs[t].est for t in terms],
        [-1.74393015167286e-03, -8.86204322934843e-05, -2.64127156473343e-02],
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        [coefs[t].se for t in terms],
        [0.100403606937711248, 0.000396562064005163, 0.016358856277621396],
        rtol=RTOL,
    )


def _numeric_stratum(apistrat):
    return apistrat.with_columns(
        pl.col("stype").replace_strict({"E": 1, "M": 2, "H": 3}).alias("st")
    )


def _jk_sample(apistrat):
    sample = svy.Sample(_numeric_stratum(apistrat), svy.Design(stratum="st", psu="snum", wgt="pw"))
    return sample.weighting.create_jk_wgts()


@pytest.mark.parametrize(
    ("build", "column", "method"),
    [
        (
            lambda d: svy.Sample(_numeric_stratum(d), svy.Design(stratum="st", wgt="pw")),
            "st",
            "taylor",
        ),
        (
            lambda d: svy.Sample(d, svy.Design(stratum="stype", psu="snum", wgt="pw")),
            "snum",
            "taylor",
        ),
        (_jk_sample, "pw", "replication"),
        (_jk_sample, "pw1", "replication"),
    ],
    ids=["stratum", "psu", "weight-replication", "replicate-weight"],
)
def test_design_column_as_covariate_equals_a_renamed_copy(apistrat, build, column, method):
    sample = build(apistrat)
    copy = sample.wrangling.mutate({"copy": svy.col(column)})

    on_design = _coefs(sample.glm.continuous("api00", x=["ell", column], method=method))
    on_copy = _coefs(copy.glm.continuous("api00", x=["ell", "copy"], method=method))

    for term, copy_term in [("_intercept_", "_intercept_"), ("ell", "ell"), (column, "copy")]:
        assert on_design[term].est == on_copy[copy_term].est
        assert on_design[term].se == on_copy[copy_term].se
        assert on_design[term].wald.df == on_copy[copy_term].wald.df
