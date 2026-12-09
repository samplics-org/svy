# examples/area/fh_milk.py
from pathlib import Path

import polars as pl

import svy

from svy_sae import AreaLevel


DATA_DIR = Path(__file__).parents[2] / "data"


agg_df = svy.io.read_csv(DATA_DIR / "R/milk.csv").with_columns(variance=pl.col("SD") ** 2)

print(f"Fitting model on {agg_df.height} areas (Unscaled)...")
model = AreaLevel(agg_df)
results = model.fh(
    y="yi", x=svy.Cat("MajorArea", ref=1), variance="variance", area="SmallArea", method="reml"
)


# 4. Inspect Results
print("\n--- Model Stats ---")
print(f"Log-Likelihood: {results.stats.log_likelihood:.4f}")
print(f"Sigma_u^2:      {results.component('area').est:.4f} (Matches R 'variance')")

print("\n--- Fixed Effects ---")
for fe in results.fixed_effects:
    print(f"{fe.term:<15} Est: {fe.est:>12.4f} (SE: {fe.se:.4f})")

print("")

print(results.stats)

print("")
print("")


print(results.prediction)
