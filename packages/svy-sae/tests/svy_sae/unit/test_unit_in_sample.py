from pathlib import Path

import polars as pl

from svy_sae import Indicator, UnitLevel


DATA_DIR = Path(__file__).parents[1] / "data"


def _flags(result):
    preds = result.to_polars("predictions")
    return dict(zip(preds["area"].cast(pl.Utf8), preds["in_sample"]))


def test_eblup_flags_unsampled_areas():
    smp = pl.read_csv(DATA_DIR / "cornsoybean.csv")
    pop = pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv")

    result = UnitLevel(smp.filter(pl.col("County") != 1)).eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pop,
        pop_size="PopnSegments",
        drop_nulls=True,
    )

    flags = _flags(result)
    assert flags.pop("1") is False
    assert len(flags) == pop.height - 1 and all(flags.values())


def test_ebp_flags_unsampled_areas():
    sample = sorted(DATA_DIR.glob("sae_sample_*.csv"))[-1]
    census = pl.read_csv(sample.parent / sample.name.replace("sample", "census"))
    smp = pl.read_csv(sample)
    dropped = str(smp["county_id"].min())

    result = UnitLevel(smp.filter(pl.col("county_id").cast(pl.Utf8) != dropped)).ebp(
        y="income",
        x=["age", "education"],
        area="county_id",
        pop_data=census,
        indicators=[Indicator.MEAN],
        threshold=0.0,
        n_mc=5,
        n_reps=0,
        rstate=1,
    )

    sampled = set(smp["county_id"].cast(pl.Utf8)) - {dropped}
    assert _flags(result) == {a: a in sampled for a in census["county_id"].cast(pl.Utf8).unique()}


def test_eblup_counts_the_areas_it_fits():
    smp = pl.read_csv(DATA_DIR / "cornsoybean.csv")
    pop = pl.read_csv(DATA_DIR / "cornsoybeanmeans.csv")

    result = UnitLevel(smp.filter(pl.col("County") != 1)).eblup(
        y="CornHec",
        x=["CornPix", "SoyBeansPix"],
        area="County",
        pop_data=pop,
        pop_size="PopnSegments",
        drop_nulls=True,
    )

    assert result.stats.n_areas == smp["County"].n_unique() - 1


def test_ebp_counts_the_areas_it_fits():
    sample = sorted(DATA_DIR.glob("sae_sample_*.csv"))[-1]
    census = pl.read_csv(sample.parent / sample.name.replace("sample", "census"))
    smp = pl.read_csv(sample)
    dropped = smp["county_id"].min()

    result = UnitLevel(smp.filter(pl.col("county_id") != dropped)).ebp(
        y="income",
        x=["age", "education"],
        area="county_id",
        pop_data=census,
        indicators=[Indicator.MEAN],
        threshold=0.0,
        n_mc=5,
        n_reps=0,
        rstate=1,
    )

    assert result.stats.n_areas == smp["county_id"].n_unique() - 1
