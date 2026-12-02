from pathlib import Path

import polars as pl

import svy

from svy_sae import Indicator, UnitLevel


DATA_DIR = Path(__file__).parents[1] / "data"


df_sample = svy.io.read_csv(DATA_DIR / "R/incomedata.csv")
df_pop = svy.io.read_csv(DATA_DIR / "R/Xoutsamp.csv")

feature_cols = ["age2", "age3", "age4", "age5", "nat1", "educ1", "educ3", "labor1", "labor2"]

poverty_line = 0.6 * df_sample["income"].median()
print(f"Poverty line: {poverty_line:,.2f}")

model = UnitLevel(df_sample)

results = model.ebp(
    y="income",
    x=feature_cols,
    area="prov",
    pop_data=df_pop,
    predictor="eb",  # Xoutsamp holds only the out-of-sample units
    transformation="log",
    transform_shift=3600.0,
    indicators=[Indicator.POVERTY_GAP],
    threshold=poverty_line,
    n_reps=500,
    n_mc=200,
    rstate=123,
)

print(
    results.to_polars(component="predictions")
    .filter(pl.col("indicator") == str(Indicator.POVERTY_GAP))
    # Areas with no out-of-sample units are fully observed: their MSE is zero.
    .filter(pl.col("area").is_in(df_pop["prov"].unique().implode()))
    .select(pl.col("area").alias("prov"), pl.col("pred").alias("poverty_gap"), "mse", "cv")
)
