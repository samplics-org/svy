from pathlib import Path

import numpy as np
import polars as pl
import pytest

from svy.errors import ModelError, UsageError
from svy_sae import UnitLevel


DATA_DIR = Path(__file__).parents[1] / "data"
KEY = ["county_id", "psu_id", "age", "sex", "education", "income"]
CORN = dict(y="CornHec", x=["CornPix", "SoyBeansPix"], area="County", pop_size="PopnSegments")
LINKED = dict(y="income", x=["age", "education"], area="county_id")

# R sae::eblupBHF, REML.
R_EB_CORN = [
    122.5825187788, 123.5274141400, 113.0342596427, 114.9900824850, 137.2660008992,
    108.9806963217, 116.4838862428, 122.7710745994, 111.5647537610, 124.1565177229,
    112.4625662778, 131.2515247804,
]  # fmt: skip

# (1-f)^2 (g1 + g2 + 2 g3) + (N-n) sigma_e^2 / N^2, with g2 at the out-of-sample covariate
# means, computed in R from dense V and the inverse Fisher information at the nlme REML fit.
R_EB_PRASAD_RAO_CORN = [
    85.74092620, 85.88658720, 85.32906347, 83.23074729, 71.77684590, 73.10767343,
    71.66870949, 73.34585842, 64.96881297, 57.94765768, 57.23307771, 53.31092936,
]  # fmt: skip

# R sae::eblupBHF from the census means and sizes; sampling fractions run from 18% to 62%.
R_EB_LINKED = {
    1: 47495.56272009, 2: 50291.54007405, 3: 48898.70641697, 7: 43602.45927049,
    8: 46984.41839421, 9: 42177.56718632, 10: 48801.56946783, 11: 46999.65261927,
    12: 46183.78738535, 13: 49907.69382768, 18: 53249.62837644, 19: 46145.66526323,
    20: 43454.07860004, 23: 44010.11144416, 27: 37044.46261337, 29: 43099.40843570,
    36: 52911.64219028, 37: 51949.79291268, 40: 44472.42912944,
}  # fmt: skip

# R sae::pbmseBHF, B = 2000, set.seed(2025).
R_PBMSE_LINKED = {
    1: 237467.9, 2: 71996.4, 3: 37072.9, 7: 69895.7, 8: 34819.5, 9: 83161.8, 10: 84285.2,
    11: 192614.4, 12: 33329.9, 13: 222643.1, 18: 196867.4, 19: 271139.4, 20: 258196.0,
    23: 191625.9, 27: 185175.7, 29: 226660.2, 36: 197619.4, 37: 202719.7, 40: 224312.3,
}  # fmt: skip


@pytest.fixture(scope="module")
def corn():
    return pl.read_csv(DATA_DIR / "cornsoybean.csv"), pl.read_csv(
        DATA_DIR / "cornsoybeanmeans.csv"
    )


@pytest.fixture(scope="module")
def census():
    return pl.read_csv(DATA_DIR / "sae_census_20251230.csv").with_row_index("uid")


@pytest.fixture(scope="module")
def smp(census):
    smp = pl.read_csv(DATA_DIR / "sae_sample_20251230.csv")
    return smp.join(census.select(KEY + ["uid"]), on=KEY, how="left")


@pytest.fixture(scope="module")
def populations(census, smp):
    """The same population three ways: linked census, out-of-sample units, area means."""
    rest = census.filter(~pl.col("uid").is_in(smp["uid"].implode()))
    means = census.group_by("county_id").agg(
        pl.len().alias("N"), pl.col("age", "education").mean()
    )
    return {
        "linked": dict(pop_data=census, unit_id="uid"),
        "out_of_sample": dict(pop_data=rest),
        "means": dict(pop_data=means, pop_size="N"),
    }


def _by_area(result):
    return {p.area: p for p in result.prediction}


# rel=1e-6: the fit stops at its optimizer tolerance, which moves the variance components
# around 1e-6 relative; the predictions move less.
def test_eb_matches_r_eblupbhf(corn):
    smp, pop = corn
    result = UnitLevel(smp).eblup(**CORN, pop_data=pop, predictor="eb", progress_bar=False)

    pred = [p.pred for p in sorted(result.prediction, key=lambda p: p.area)]
    assert pred == pytest.approx(R_EB_CORN, rel=1e-6)


def test_eb_analytical_mse_matches_prasad_rao_reference(corn):
    smp, pop = corn
    result = UnitLevel(smp).eblup(**CORN, pop_data=pop, predictor="eb", progress_bar=False)

    mse = [p.mse for p in sorted(result.prediction, key=lambda p: p.area)]
    assert mse == pytest.approx(R_EB_PRASAD_RAO_CORN, rel=1e-4)


@pytest.mark.parametrize("form", ["linked", "out_of_sample", "means"])
def test_eb_matches_r_at_large_sampling_fractions(smp, populations, form):
    result = UnitLevel(smp).eblup(
        **LINKED, **populations[form], predictor="eb", progress_bar=False
    )

    pred = _by_area(result)
    assert {a: pred[a].pred for a in R_EB_LINKED} == pytest.approx(R_EB_LINKED, rel=1e-6)


def test_eb_population_forms_agree(smp, populations):
    fits = [
        _by_area(UnitLevel(smp).eblup(**LINKED, **pop, predictor="eb", progress_bar=False))
        for pop in populations.values()
    ]

    for other in fits[1:]:
        assert other.keys() == fits[0].keys()
        for a, p in fits[0].items():
            assert (other[a].pred, other[a].mse) == pytest.approx((p.pred, p.mse), rel=1e-12)


def test_ceb_differs_from_r_eblupbhf_at_large_sampling_fractions(smp, populations):
    result = UnitLevel(smp).eblup(**LINKED, **populations["means"], progress_bar=False)

    pred = _by_area(result)
    gaps = [abs(pred[a].pred / r - 1) for a, r in R_EB_LINKED.items()]
    assert max(gaps) > 1e-4


# Banded: the bootstrap is Monte Carlo. Per-area relative noise is about sqrt(2 / B) on each
# side, so the 19-area mean ratio moves by a few percent; across seeds it spans [0.98, 1.01].
def test_eb_bootstrap_matches_r_pbmsebhf(smp, populations):
    result = UnitLevel(smp).eblup(
        **LINKED, **populations["means"], predictor="eb", mse="bootstrap", n_reps=1000, rng=2,
        progress_bar=False,
    )  # fmt: skip

    pred = _by_area(result)
    ratios = np.array([pred[a].mse / r for a, r in R_PBMSE_LINKED.items()])
    assert 0.93 < ratios.mean() < 1.07
    assert 0.8 < ratios.min() and ratios.max() < 1.25


def test_eb_analytical_mse_matches_r_pbmsebhf(smp, populations):
    result = UnitLevel(smp).eblup(
        **LINKED, **populations["means"], predictor="eb", progress_bar=False
    )

    pred = _by_area(result)
    ratios = np.array([pred[a].mse / r for a, r in R_PBMSE_LINKED.items()])
    assert 0.95 < ratios.mean() < 1.05


@pytest.fixture(scope="module")
def county_1_enumerated(census, smp):
    """County 1 fully sampled: its mean is known exactly."""
    columns = ["uid", *KEY]
    county_1 = census.filter(pl.col("county_id") == 1).select(columns)
    return pl.concat([smp.filter(pl.col("county_id") != 1).select(columns), county_1])


@pytest.mark.parametrize("mse", ["analytical", "bootstrap"])
def test_eb_of_a_fully_sampled_area_is_its_mean_without_error(census, county_1_enumerated, mse):
    result = UnitLevel(county_1_enumerated).eblup(
        **LINKED, pop_data=census, predictor="eb", unit_id="uid", mse=mse, n_reps=200, rng=1,
        progress_bar=False,
    )  # fmt: skip

    p = _by_area(result)[1]
    truth = census.filter(pl.col("county_id") == 1)["income"].mean()
    assert p.pred == pytest.approx(truth, rel=1e-12)
    assert p.mse == pytest.approx(0.0, abs=1e-6)
    assert p.in_sample


def test_eb_out_of_sample_areas_add_their_unit_errors(smp, populations):
    means = populations["means"]
    eb = UnitLevel(smp).eblup(**LINKED, **means, predictor="eb", progress_bar=False)
    ceb = UnitLevel(smp).eblup(**LINKED, **means, progress_bar=False)

    sigma_e2 = eb.component("residual").est
    sizes = dict(means["pop_data"].select("county_id", "N").iter_rows())
    eb_pred, ceb_pred = _by_area(eb), _by_area(ceb)
    out = [a for a, p in eb_pred.items() if not p.in_sample]
    assert len(out) == 21
    for a in out:
        assert eb_pred[a].pred == pytest.approx(ceb_pred[a].pred, rel=1e-12)
        assert eb_pred[a].mse - ceb_pred[a].mse == pytest.approx(sigma_e2 / sizes[a], rel=1e-9)


def test_unit_id_with_ceb_raises(smp, census):
    with pytest.raises(UsageError, match="unit_id needs the EB"):
        UnitLevel(smp).eblup(**LINKED, pop_data=census, unit_id="uid")


def test_unit_id_with_area_means_raises(smp, populations):
    with pytest.raises(UsageError, match="unit_id needs unit-level pop_data"):
        UnitLevel(smp).eblup(**LINKED, **populations["means"], predictor="eb", unit_id="uid")


def test_eb_without_population_sizes_raises(smp, populations):
    means = populations["means"]["pop_data"].drop("N")
    with pytest.raises(UsageError, match="EB needs population sizes"):
        UnitLevel(smp).eblup(**LINKED, pop_data=means, predictor="eb")


def test_eb_with_sample_larger_than_population_raises(smp, populations):
    means = populations["means"]["pop_data"].with_columns(N=pl.lit(5))
    with pytest.raises(ModelError, match="more sampled units than"):
        UnitLevel(smp).eblup(**LINKED, pop_data=means, pop_size="N", predictor="eb")


def test_unknown_predictor_raises(corn):
    smp, pop = corn
    with pytest.raises(ValueError, match="predictor='blup' is not recognised"):
        UnitLevel(smp).eblup(**CORN, pop_data=pop, predictor="blup")
