# examples/unit/ebp_weighted.py
# EBP with survey weights (pseudo-EB, Guadarrama, Molina and Rao 2018) next to the unweighted EBP.
from pathlib import Path

import polars as pl

from svy_sae import Poverty, UnitLevel


DATA_DIR = Path(__file__).parents[2] / "tests" / "svy_sae" / "data"

sample = pl.read_csv(DATA_DIR / "sae_sample_20251230.csv")  # has survey_weight
census = pl.read_csv(DATA_DIR / "sae_census_20251230.csv")
model = dict(
    y="income",
    x=["age", "education"],
    area="county_id",
    pop_data=census,
    indicators=["mean", Poverty(line=30000.0, measures="headcount")],
    transformation="log",  # weights work with "none" or "log"
    n_mc=200,
    n_reps=100,
    rng=1,
)

unweighted = UnitLevel(sample).ebp(**model)
weighted = UnitLevel(sample).ebp(**model, weights="survey_weight")
print(weighted)

print("\n--- Coefficients: model fit vs pseudo-EBLUP (no SEs for the latter) ---")
print(
    unweighted.to_polars("fixed")
    .select("term", unweighted="est")
    .join(weighted.to_polars("fixed").select("term", weighted="est"), on="term")
)

print("\n--- Mean income by area ---")
both = (
    unweighted.to_polars("predictions")
    .filter(pl.col("indicator") == "Mean")
    .select("area", "in_sample", unweighted="pred", mse_unweighted="mse")
    .join(
        weighted.to_polars("predictions")
        .filter(pl.col("indicator") == "Mean")
        .select("area", weighted="pred", mse_weighted="mse"),
        on="area",
    )
    .with_columns(change=pl.col("weighted") / pl.col("unweighted") - 1)
)
print(both.sort("area").head(10))
