# tests/svy/glm/test_glm_bootstrap_parity.py
"""
Every glm method under bootstrap replicate weights, against R.

R drew the replicate weights and exported them, so svy fits on the same columns:
scripts/gen_r_bootstrap_reference.R (survey 4.5; svyglm, svyolr with replicates refit at the
full fit's control, and Newton refits for the multinomial logit).
"""

from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy

from svy.core.repwgts import BootstrapWgts


pytestmark = pytest.mark.filterwarnings("ignore::svy.errors.ExperimentalWarning")

DATA = Path(__file__).parents[2] / "test_data" / "glm_api_bootstrap_11122026.csv"
R_REF = json.loads((Path(__file__).parent / "bootstrap_r_reference.json").read_text())
N_REPS = R_REF.pop("n_reps")

# R's replicate refits (IRLS, BFGS) sit ~1e-8 from the optimum; 1e-6 is the bar svy holds R to.
RTOL = 1e-6
# Bounds and p-values near zero are compared on the scale of the estimate.
ATOL = 1e-7

X = ["avg.ed", "mobility"]


@pytest.fixture(scope="module")
def sample() -> svy.Sample:
    meals = pl.col("meals")
    df = pl.read_csv(DATA, null_values=["NA", ""], infer_schema_length=None).with_columns(
        award=(pl.col("awards") == "Yes").cast(pl.Int64),
        mealcat=1 + (meals > 25).cast(pl.Int64) + (meals > 50) + (meals > 75),
        mealcat3=1 + (meals > 33).cast(pl.Int64) + (meals > 66),
    )
    rep_wgts = BootstrapWgts(prefix="bs", n_reps=N_REPS)
    return svy.Sample(df, svy.Design(psu="dnum", wgt="pw", rep_wgts=rep_wgts))


def _rows(sample: svy.Sample, model: str) -> list:
    kw = {"x": X, "method": "replication", "drop_nulls": True}
    if model == "continuous":
        return list(sample.glm.continuous("api00", **kw).coefs)
    if model == "binary":
        return list(sample.glm.binary("award", **kw).coefs)
    if model == "count":
        return list(sample.glm.count("enroll", **kw).coefs)
    if model == "ordinal":
        fit = sample.glm.ordinal("mealcat", **kw)
        return [*fit.coefs, *fit.cuts]
    assert model == "multinomial"
    return [c for rows in sample.glm.multinomial("mealcat3", **kw).coefs.values() for c in rows]


@pytest.mark.parametrize("model", sorted(R_REF))
def test_bootstrap_fit_matches_r(sample, model):
    ref = R_REF[model]
    rows = _rows(sample, model)
    assert len(rows) == len(ref["terms"])
    for field in ("est", "se", "lci", "uci"):
        got = [getattr(c, field) for c in rows]
        np.testing.assert_allclose(got, ref[field], rtol=RTOL, atol=ATOL, err_msg=field)
    np.testing.assert_allclose(
        [c.wald.p_value for c in rows], ref["p"], rtol=RTOL, atol=ATOL, err_msg="p"
    )
    assert {c.wald.df for c in rows} == {ref["df"]}


def test_every_glm_method_is_covered():
    assert set(R_REF) == {"continuous", "binary", "count", "ordinal", "multinomial"}
