from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelError
from svy_sae import SAR, AreaLevel, Indicator, PairsProx, UnitLevel


DATA_DIR = Path(__file__).parent / "data"

# (covariates, the ones reported): each reported column is constant or a combination
# of the columns before it, the intercept first.
CASES = [
    (["zero"], ["zero"]),
    (["seven"], ["seven"]),
    (["x1", "zero"], ["zero"]),
    (["x1", "x2", "combo"], ["combo"]),
    (["x1", "seven", "x2", "zero"], ["seven", "zero"]),
]
IDS = ["all-zero", "constant", "zero-after-covariate", "combination", "several"]


def _with_degenerate_columns(df, x1, x2):
    return df.with_columns(
        x1=pl.col(x1).cast(pl.Float64),
        x2=pl.col(x2).cast(pl.Float64),
        zero=pl.lit(0.0),
        seven=pl.lit(7.0),
        combo=pl.col(x1) - 3 * pl.col(x2),
    )


@pytest.fixture(scope="module")
def grapes():
    return _with_degenerate_columns(pl.read_csv(DATA_DIR / "grapes.csv"), "area", "workdays")


@pytest.mark.parametrize("x, bad", CASES, ids=IDS)
@pytest.mark.parametrize("method", ["ml", "reml"])
def test_fh_names_collinear_covariates(grapes, x, bad, method):
    with pytest.raises(ModelError, match="Collinear covariates") as exc:
        AreaLevel(grapes).fh(y="grapehect", x=x, area="area_id", variance="var", method=method)
    assert f"{bad} " in str(exc.value)


def test_fh_spatial_names_collinear_covariates(grapes):
    W = pl.read_csv(DATA_DIR / "grapes_W.csv")
    sar = SAR(PairsProx(neighbors=W, area="from", neighbor="to", value="weight"))
    with pytest.raises(ModelError, match="Collinear covariates") as exc:
        AreaLevel(grapes).fh(
            y="grapehect", x=["x1", "zero"], area="area_id", variance="var", random=sar
        )
    assert "['zero'] " in str(exc.value)


def test_fh_collinear_covariates_are_judged_on_the_sample(grapes):
    # Constant over the sampled areas only; out-of-sample areas cannot identify it.
    pop = pl.DataFrame({"area_id": [9999], "x1": [1.0], "seven": [3.0]})
    with pytest.raises(ModelError, match="Collinear covariates") as exc:
        AreaLevel(grapes).fh(
            y="grapehect", x=["x1", "seven"], area="area_id", variance="var", pop_data=pop
        )
    assert "['seven'] " in str(exc.value)


def test_fh_badly_scaled_covariates_are_not_collinear(grapes):
    scaled = grapes.with_columns(big=pl.col("x1") * 1e8, small=pl.col("x2") * 1e-8)
    res = AreaLevel(scaled).fh(y="grapehect", x=["big", "small"], area="area_id", variance="var")
    ref = AreaLevel(scaled).fh(y="grapehect", x=["x1", "x2"], area="area_id", variance="var")
    beta = [f.est for f in res.fixed_effects]
    expected = [f.est for f in ref.fixed_effects]
    np.testing.assert_allclose(
        beta, [expected[0], expected[1] * 1e-8, expected[2] * 1e8], rtol=1e-6
    )


@pytest.fixture(scope="module")
def corn():
    smp = pl.read_csv(DATA_DIR / "cornsoybean.csv")
    pop = pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv")
    cols = dict(zip(["x1", "x2"], ["CornPix", "SoyBeansPix"]))
    return (
        _with_degenerate_columns(smp, *cols.values()),
        _with_degenerate_columns(pop, *cols.values()),
    )


@pytest.mark.parametrize("x, bad", CASES, ids=IDS)
def test_eblup_names_collinear_covariates(corn, x, bad):
    smp, pop = corn
    with pytest.raises(ModelError, match="Collinear covariates") as exc:
        UnitLevel(smp).eblup(
            y="CornHec", x=x, area="County", pop_data=pop, pop_size="PopnSegments"
        )
    assert f"{bad} " in str(exc.value)


@pytest.fixture(scope="module")
def income(sae_data_paths):
    smp, pop = (pl.read_csv(p) for p in sae_data_paths)
    return (
        _with_degenerate_columns(smp, "age", "education"),
        _with_degenerate_columns(pop, "age", "education"),
    )


@pytest.mark.parametrize("x, bad", CASES, ids=IDS)
@pytest.mark.parametrize("transformation", ["none", "log", "boxcox"])
def test_ebp_names_collinear_covariates(income, x, bad, transformation):
    smp, pop = income
    with pytest.raises(ModelError, match="Collinear covariates") as exc:
        UnitLevel(smp).ebp(
            y="income",
            x=x,
            area="county_id",
            pop_data=pop,
            indicators=Indicator.FGT(line=30000.0),
            transformation=transformation,
            n_mc=5,
            n_reps=0,
            rng=1,
        )
    assert f"{bad} " in str(exc.value)
