"""Estimate.n_psus counts PSUs as (stratum, PSU) pairs, as R's nest=TRUE does.

The toy design is 2 strata x 3 PSUs x 2 rows; PSU codes 1, 2, 3 repeat in both
strata (as in MEPS), so it has 6 PSUs, and 12 rows.
"""

import polars as pl
import pytest

from svy import Design, Sample
from svy.serialize import to_dict


@pytest.fixture(params=["int", "str"])
def toy(request) -> pl.DataFrame:
    rows = [
        {"stratum": s, "psu": k, "w": 1.0, "y": float(10 * k + r)}
        for s in (1, 2)
        for k in (1, 2, 3)
        for r in (1, 2)
    ]
    df = pl.DataFrame(rows)
    if request.param == "str":
        df = df.with_columns(pl.col("stratum", "psu").cast(pl.String))
    return df


@pytest.mark.parametrize(
    "design_kwargs, expected",
    [
        (dict(stratum="stratum", psu="psu"), 6),
        (dict(psu="psu"), 3),
        (dict(stratum="stratum"), 12),
        (dict(), 12),
    ],
    ids=["reused-codes-in-strata", "psu-only", "strata-only-rows", "no-design-rows"],
)
def test_n_psus(toy, design_kwargs, expected):
    est = Sample(toy, Design(wgt="w", **design_kwargs)).estimation.mean("y")
    assert est.n_psus == expected


def test_n_psus_with_globally_unique_codes(toy):
    unique = toy.with_columns(pl.concat_str("stratum", "psu").alias("psu"))
    est = Sample(unique, Design(wgt="w", stratum="stratum", psu="psu")).estimation.mean("y")
    assert est.n_psus == 6


def test_n_psus_agrees_with_sample_and_df(toy):
    sample = Sample(toy, Design(wgt="w", stratum="stratum", psu="psu"))
    est = sample.estimation.mean("y")
    assert est.n_psus == sample.n_psus
    assert est.n_psus - est.n_strata == est.estimates[0].df


def test_n_psus_in_serialized_payload(toy):
    est = Sample(toy, Design(wgt="w", stratum="stratum", psu="psu")).estimation.mean("y")
    assert to_dict(est)["n_psus"] == 6
