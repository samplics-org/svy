"""Box-Cox lambda estimated by EBP, against boxcox_lambda_reference.R."""

from pathlib import Path

import polars as pl
import pytest

from svy_sae import Indicator, UnitLevel


DATA_DIR = Path(__file__).parents[1] / "data"
REF = pl.read_csv(DATA_DIR / "boxcox_lambda_reference.csv")
# The tolerance of R's optimize() at its default, which emdi uses.
EMDI_TOL = 2.220446e-16**0.25


def _sample():
    return pl.read_csv(DATA_DIR / "sae_sample_20251230.csv"), dict(
        y="income", x=["age", "education"], area="county_id"
    )


def _incomedata():
    inc = pl.read_csv(DATA_DIR / "incomedata.csv")
    x = ["age2", "age3", "age4", "age5", "nat1", "educ1", "educ3", "labor1", "labor2"]
    return inc, dict(y="income", x=x, area="prov", transform_shift=3500.0)


CASES = {"sample": _sample, "incomedata": _incomedata}


def _lambda(data, **spec):
    fit = UnitLevel(data).ebp(
        pop_data=data,
        transformation="boxcox",
        indicators=[Indicator.MEAN],
        threshold=1.0,
        n_mc=2,
        n_reps=0,
        rng=1,
        progress_bar=False,
        **spec,
    )
    return fit.diagnostics.test("boxcox_lambda").statistic


@pytest.mark.parametrize("dataset", CASES)
def test_lambda_maximizes_reml_of_scaled_transform(dataset):
    ref = REF.filter(pl.col("dataset") == dataset).row(0, named=True)
    data, spec = CASES[dataset]()
    got = _lambda(data, **spec)
    assert got == pytest.approx(ref["exact"], abs=1e-6)
    assert got == pytest.approx(ref["emdi"], abs=EMDI_TOL)


def test_lambda_does_not_depend_on_units():
    data, spec = _sample()
    rescaled = data.with_columns(pl.col("income") * 1000)
    assert _lambda(rescaled, **spec) == pytest.approx(_lambda(data, **spec), abs=1e-6)
