"""Results name their domain `where` and their variance method `variance`, and save them under those names."""

import json

import numpy as np
import polars as pl
import pytest

import svy

from svy.errors import UnknownNameError
from svy.serialize import from_json, to_json


@pytest.fixture
def sample():
    rng = np.random.default_rng(7)
    df = pl.DataFrame(
        {
            "y": rng.normal(10.0, 2.0, 40),
            "x": rng.normal(0.0, 1.0, 40),
            "g": np.repeat([1, 2], 20),
            "w": rng.uniform(1.0, 2.0, 40),
            "psu": np.arange(40),
        }
    )
    return svy.Sample(df, svy.Design(wgt="w", psu="psu"))


WHERE = svy.col("g") == 2


def test_every_result_with_a_domain_names_it_where(sample):
    assert sample.estimation.mean("y", where=WHERE).where == "g == 2"
    assert sample.glm.continuous("y", x=["x"], where=WHERE).where == "g == 2"
    assert sample.categorical.ttest("y", by="g", where=svy.col("x") > -5).where == "x > -5"
    assert sample.estimation.mean("y").where is None


def test_variance_names_the_method(sample):
    assert sample.estimation.mean("y").variance == "Taylor"
    boot = sample.weighting.create_bs_wgts(n_reps=10, rng=3)
    est = boot.estimation.mean("y", by="g", method="replication")
    assert est.variance == "Bootstrap"
    assert est.contrast({"d": {1: 1, 2: -1}}).variance == "Bootstrap"


def test_a_glm_contrast_carries_the_fit_variance(sample):
    boot = sample.weighting.create_bs_wgts(n_reps=10, rng=3)
    fit = boot.glm.continuous("y", x=["x"], method="replication")
    assert fit.contrast({"slope": {"x": 1}}).variance == fit.variance == "Bootstrap"


@pytest.mark.parametrize(
    "get, new",
    [
        (lambda s: s.estimation.mean("y").method, "variance"),
        (lambda s: s.estimation.mean("y").where_clause, "where"),
        (lambda s: s.glm.continuous("y", x=["x"]).where_clause, "where"),
        (
            lambda s: s.estimation.mean("y", by="g").contrast({"d": {1: 1, 2: -1}}).method,
            "variance",
        ),
    ],
    ids=["estimate method", "estimate where_clause", "glm where_clause", "contrast method"],
)
def test_old_names_point_to_the_new(sample, get, new):
    with pytest.raises(UnknownNameError) as e:
        get(sample)
    assert e.value.detail == f"Use {new}."


def test_saved_fields_use_the_new_names(sample):
    est = sample.estimation.mean("y", where=WHERE)
    payload = json.loads(to_json(est))
    assert (payload["variance"], payload["where"]) == ("Taylor", "g == 2")
    assert "method" not in payload and "where_clause" not in payload
    back = from_json(to_json(est))
    assert (back.variance, back.where) == ("Taylor", "g == 2")
    fit = json.loads(to_json(sample.glm.continuous("y", x=["x"], where=WHERE)))
    assert fit["where"] == "g == 2"
