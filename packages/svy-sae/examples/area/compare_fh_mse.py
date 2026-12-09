# examples/area/compare_fh_mse.py
from pathlib import Path

import polars as pl

import svy

from svy_sae import AreaLevel


# Load Data
DATA_DIR = Path(__file__).parents[2] / "data"
milk_df = svy.io.read_csv(DATA_DIR / "R/milk.csv").with_columns(variance=pl.col("SD") ** 2)

model = AreaLevel(milk_df)

# 1. Analytical MSE (Prasad-Rao)
res_pr = model.fh(
    y="yi",
    x=svy.Cat("MajorArea", ref=1),
    variance="variance",
    area="SmallArea",
    method="reml",
    mse="analytical",
)

# 2. Bootstrap MSE
print("Running Bootstrap (n_reps=1000)...")
res_boot = model.fh(
    y="yi",
    x=svy.Cat("MajorArea", ref=1),
    variance="variance",
    area="SmallArea",
    method="reml",
    mse="bootstrap",
    n_reps=1000,
    rng=123,
)

# 3. Compare
df_pr = res_pr.to_polars("predictions").select(["area", pl.col("mse").alias("mse_pr")])
df_boot = res_boot.to_polars("predictions").select(["area", pl.col("mse").alias("mse_boot")])

comparison = df_pr.join(df_boot, on="area").with_columns(
    diff=pl.col("mse_boot") - pl.col("mse_pr"),
    rel_diff_pct=((pl.col("mse_boot") - pl.col("mse_pr")) / pl.col("mse_pr")) * 100,
)

print(comparison.head(10))
print("\nSummary of Relative Difference (%):")
print(comparison["rel_diff_pct"].describe())
