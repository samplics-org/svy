from pathlib import Path

import polars as pl
import pytest

from svy_sae import AreaLevel, Indicator, UnitLevel
from svy_sae.kernels import _progress


DATA_DIR = Path(__file__).parent / "data"
N_REPS = 7


def _fh(n_reps, progress_bar=True):
    smp = pl.read_csv(DATA_DIR / "eusilcA_smpAgg.csv")
    AreaLevel(smp).fh(
        y="Mean",
        x=["Cash"],
        area="Domain",
        variance="Var_Mean",
        mse="bootstrap",
        n_reps=n_reps,
        rng=1,
        progress_bar=progress_bar,
    )


def _bhf(n_reps, progress_bar=True):
    smp = pl.read_csv(DATA_DIR / "cornsoybean.csv")
    pop = pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv")
    UnitLevel(smp).eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pop,
        pop_size="PopnSegments",
        mse="bootstrap",
        n_reps=n_reps,
        rng=1,
        progress_bar=progress_bar,
    )


def _ebp(n_reps, progress_bar=True):
    smp = pl.read_csv(DATA_DIR / "sae_sample_20251230.csv")
    pop = pl.read_csv(DATA_DIR / "sae_census_20251230.csv")
    UnitLevel(smp).ebp(
        y="income",
        x=["age", "education"],
        area="county_id",
        pop_data=pop,
        indicators=Indicator.FGT(line=30000.0),
        transformation="none",
        n_mc=5,
        n_reps=n_reps,
        rng=1,
        progress_bar=progress_bar,
    )


FITS = {"FH": _fh, "BHF": _bhf, "EBP": _ebp}


@pytest.mark.parametrize("name", FITS)
def test_bootstrap_counts_every_replicate(name, monkeypatch, capsys):
    monkeypatch.setattr(_progress, "_DELAY", 0.0)
    FITS[name](N_REPS)
    err = capsys.readouterr().err
    assert f"{name} bootstrap" in err
    assert f"{N_REPS}/{N_REPS}" in err


@pytest.mark.parametrize("name", FITS)
def test_bootstrap_shorter_than_the_delay_prints_nothing(name, monkeypatch, capsys):
    monkeypatch.setattr(_progress, "_DELAY", 600.0)
    FITS[name](N_REPS)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("name", FITS)
def test_progress_bar_false_prints_nothing(name, monkeypatch, capsys):
    monkeypatch.setattr(_progress, "_DELAY", 0.0)
    FITS[name](N_REPS, progress_bar=False)
    assert capsys.readouterr().err == ""
