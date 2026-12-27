# examples/area/fh_spatial_grapes.py
# Spatial Fay-Herriot on the grapes data from R's sae package (274 municipalities).
from pathlib import Path

import polars as pl

from svy_sae import SAR, AreaLevel, PairsProx


DATA_DIR = Path(__file__).parents[2] / "tests" / "svy_sae" / "data"

grapes = pl.read_csv(DATA_DIR / "grapes.csv")  # area_id, grapehect, var, area, workdays
pairs = pl.read_csv(DATA_DIR / "grapes_W.csv")  # one row per (area, neighbour)
model = dict(y="grapehect", x=["area", "workdays"], area="area_id", variance="var")

# Neighbour pairs are all W needs; it is row-standardised at fit time.
sar = SAR(PairsProx(neighbors=pairs, area="from", neighbor="to"))

fh = AreaLevel(grapes).fh(**model)
sfh = AreaLevel(grapes).fh(**model, random=sar)
print(sfh)

print("\n--- Independent vs spatial ---")
for name, res in (("independent", fh), ("SAR", sfh)):
    print(f"{name:<12} AIC {res.stats.aic:9.2f}   sigma_u^2 {res.component('area').est:8.3f}")
rho = sfh.component("rho_spatial")
print(f"rho = {rho.est:.3f} (SE {rho.se:.3f})")
print(sfh.to_polars("variance_components"))

# Analytical (Singh-Shukla-Kundu) against parametric bootstrap MSE.
boot = AreaLevel(grapes).fh(**model, random=sar, mse="bootstrap", n_reps=500, rng=1)
compare = (
    sfh.to_polars("predictions")
    .select("area", "pred", analytical="mse")
    .join(boot.to_polars("predictions").select("area", bootstrap="mse"), on="area")
    .with_columns(ratio=pl.col("bootstrap") / pl.col("analytical"))
)
print("\n--- MSE: analytical vs bootstrap ---")
print(compare.head())
print(f"mean ratio {compare['ratio'].mean():.3f}")
