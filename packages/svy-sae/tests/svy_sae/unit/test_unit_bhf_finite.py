from pathlib import Path

import polars as pl
import pytest

from svy_sae import UnitLevel


DATA_DIR = Path(__file__).parents[1] / "data"
LINKED = dict(y="income", x=["age", "education"], area="county_id", progress_bar=False)

# Var(EBLUP - finite population mean) at the nlme REML variance components, from dense V,
# plus 2 g3 from the inverse Fisher information; computed in R. Sampling fractions run
# from 18% to 62%, so the finite-population terms are large here.
R_FINITE_MSE = {
    1: 237175.7523, 2: 73456.2227, 3: 38819.4612, 4: 18781660.1461, 5: 18782880.5587, 6:
    18787088.9348, 7: 73833.1419, 8: 34219.7493, 9: 84661.5359, 10: 84396.9804, 11:
    184679.2711, 12: 32943.3452, 13: 233631.0662, 14: 18779138.4256, 15: 18779322.1181,
    16: 18785076.8416, 17: 18779615.5409, 18: 200259.6656, 19: 249704.7684, 20:
    246009.7045, 21: 18781638.2575, 22: 18786245.5008, 23: 194549.1981, 24:
    18782352.8695, 25: 18781534.4286, 26: 18785522.0382, 27: 177016.1590, 28:
    18778795.8211, 29: 231161.5370, 30: 18786614.0586, 31: 18782904.8632, 32:
    18782114.7022, 33: 18782193.7445, 34: 18787354.3359, 35: 18784395.4205, 36:
    191683.4364, 37: 200675.7291, 38: 18783414.3784, 39: 18785926.7928, 40: 223325.2902
}  # fmt: skip


@pytest.fixture(scope="module")
def census():
    return pl.read_csv(DATA_DIR / "sae_census_20251230.csv")


@pytest.fixture(scope="module")
def smp():
    return pl.read_csv(DATA_DIR / "sae_sample_20251230.csv")


def _means(census):
    return census.group_by("county_id").agg(pl.len().alias("N"), pl.col("age", "education").mean())


# rel=1e-4: the fit stops at its optimizer tolerance, which moves the variance components
# around 1e-6 relative.
@pytest.mark.parametrize("form", ["census", "means"])
def test_analytical_mse_targets_the_finite_population_mean(census, smp, form):
    pop = (
        dict(pop_data=census) if form == "census" else dict(pop_data=_means(census), pop_size="N")
    )
    result = UnitLevel(smp).eblup(**LINKED, **pop)

    mse = {p.area: p.mse for p in result.prediction}
    assert mse == pytest.approx(R_FINITE_MSE, rel=1e-4)


def test_analytical_mse_without_sizes_targets_the_area_mean(census, smp):
    means = _means(census)
    finite = UnitLevel(smp).eblup(**LINKED, pop_data=means, pop_size="N")
    infinite = UnitLevel(smp).eblup(**LINKED, pop_data=means.drop("N"))

    sigma_e2 = finite.component("residual").est
    sizes = dict(means.select("county_id", "N").iter_rows())
    inf_mse = {p.area: p.mse for p in infinite.prediction}
    out = [p for p in finite.prediction if not p.in_sample]
    assert len(out) == 21
    for p in out:
        assert p.mse - inf_mse[p.area] == pytest.approx(sigma_e2 / sizes[p.area], rel=1e-9)
