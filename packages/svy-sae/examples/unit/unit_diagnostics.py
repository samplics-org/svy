# examples/unit/unit_diagnostics.py
# Unit-level diagnostics for a BHF EBLUP and a Box-Cox EBP on the synthetic survey.
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from svy_sae import Indicator, UnitLevel


DATA_DIR = Path(__file__).parents[2] / "tests" / "svy_sae" / "data"

sample = pl.read_csv(DATA_DIR / "sae_sample_20251230.csv")
census = pl.read_csv(DATA_DIR / "sae_census_20251230.csv")
means = census.group_by("county_id").agg(pl.col("age", "education").mean(), N=pl.len())
x = ["age", "education"]

bhf = UnitLevel(sample).eblup(y="income", x=x, area="county_id", pop_data=means, pop_size="N")
print(bhf)  # findings are listed at the bottom

print("\n--- Model checks ---")
print(bhf.to_polars("tests"))

print("\n--- Units: residuals and influence, joinable on `row` ---")
units = bhf.to_polars("units")
print(units.sort("cooks_d", descending=True).head())
print(sample.with_row_index("row").join(units.select("row", "resid_pearson"), on="row").head(3))

print("\n--- Areas: random effects and influence ---")
print(bhf.to_polars("diagnostics").sort("cooks_d", descending=True, nulls_last=True).head())

ebp = UnitLevel(sample).ebp(
    y="income",
    x=x,
    area="county_id",
    pop_data=census,
    indicators=Indicator.FGT(line=30000.0),
    n_mc=50,
    n_reps=0,
)
print("\n--- EBP (Box-Cox) ---")
print(ebp.to_polars("tests").filter(pl.col("applies_to") != "residuals"))
for f in ebp.diagnostics.findings(alpha=0.01):
    print(f"{f.code}: {f.detail}")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
bhf.plots.qq(level="residual", ax=axes[0, 0])
bhf.plots.qq(level="area", ax=axes[0, 1])
bhf.plots.residuals(ax=axes[1, 0])
bhf.plots.cooks(ax=axes[1, 1])
fig.tight_layout()
plt.show()
