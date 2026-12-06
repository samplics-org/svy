"""Estimate.strata and n_strata list the declared strata; none without a stratum."""

import polars as pl
import pytest

from svy import Design, Sample
from svy.serialize import to_dict


@pytest.fixture(params=["int", "str"])
def toy(request) -> pl.DataFrame:
    df = pl.DataFrame(
        {
            "stratum": [1, 1, 1, 1, 2, 2, 2, 2],
            "psu": [1, 1, 2, 2, 1, 1, 2, 2],
            "w": [1.0] * 8,
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        }
    )
    if request.param == "str":
        df = df.with_columns(pl.col("stratum", "psu").cast(pl.String))
    return df


@pytest.mark.parametrize("design_kwargs", [dict(psu="psu"), dict()], ids=["psu-only", "no-design"])
def test_unstratified_has_no_strata(toy, design_kwargs):
    est = Sample(toy, Design(wgt="w", **design_kwargs)).estimation.mean("y")
    assert est.strata == []
    assert est.n_strata == 0
    assert to_dict(est)["n_strata"] == 0


def test_stratified_lists_strata(toy):
    est = Sample(toy, Design(wgt="w", stratum="stratum", psu="psu")).estimation.mean("y")
    assert est.strata == toy["stratum"].unique().sort().to_list()
    assert est.n_strata == 2
