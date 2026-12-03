from pathlib import Path

import numpy as np
import polars as pl
import pytest

import svy_sae

from svy_sae import AreaLevel, UnitLevel


DATA_DIR = Path(__file__).parent / "data"


def _fh(**kw):
    smp = pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")
    return AreaLevel(smp).fh(
        y="Mean", x=["Cash"], area="Domain", variance="Var_Mean", mse="bootstrap", n_reps=5, **kw
    )


def _eblup(**kw):
    smp = pl.read_csv(DATA_DIR / "cornsoybean.csv")
    pop = pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv")
    return UnitLevel(smp).eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pop,
        pop_size="PopnSegments",
        mse="bootstrap",
        n_reps=5,
        **kw,
    )


def _ebp(**kw):
    gen = np.random.default_rng(0)
    area = np.repeat(np.arange(4), 10)
    smp = pl.DataFrame({"area": area, "x": gen.normal(3, 1, 40), "y": gen.normal(0, 1, 40)})
    pop = pl.DataFrame({"area": np.repeat(np.arange(4), 30), "x": gen.normal(3, 1, 120)})
    return UnitLevel(smp).ebp(
        y="y",
        x=["x"],
        area="area",
        pop_data=pop,
        threshold=0.0,
        indicators=["mean"],
        transformation="none",
        n_mc=5,
        n_reps=5,
        **kw,
    )


FITS = {"fh": _fh, "eblup": _eblup, "ebp": _ebp}

RNGS = {
    "int": lambda: 5,
    "SeedSequence": lambda: np.random.SeedSequence(5),
    "Generator": lambda: np.random.default_rng(5),
    "legacy RandomState": lambda: np.random.RandomState(5),
}


def _mse(fit, rng):
    return fit(rng=rng).to_polars("predictions")["mse"].to_numpy()


@pytest.mark.parametrize("fit", FITS.values(), ids=FITS.keys())
@pytest.mark.parametrize("make_rng", RNGS.values(), ids=RNGS.keys())
def test_equal_rng_reproduces_the_bootstrap(fit, make_rng):
    np.testing.assert_array_equal(_mse(fit, make_rng()), _mse(fit, make_rng()))


@pytest.mark.parametrize("fit", FITS.values(), ids=FITS.keys())
def test_rng_reaches_the_bootstrap(fit):
    assert not np.array_equal(_mse(fit, 1), _mse(fit, 2))


@pytest.mark.parametrize("call", [*FITS.values(), svy_sae.warmup], ids=[*FITS.keys(), "warmup"])
def test_rstate_is_refused(call):
    with pytest.raises(TypeError, match="rstate"):
        call(rstate=1)
