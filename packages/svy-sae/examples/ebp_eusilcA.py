#
from pathlib import Path

import polars as pl

import svy

from svy_sae import Indicator, UnitLevel


DATA_DIR = Path(__file__).parents[1] / "data"


df_sample = svy.io.read_csv(DATA_DIR / "R/eusilcA_smp.csv", infer_schema_length=10000)
df_pop = svy.io.read_csv(DATA_DIR / "R/eusilcA_pop.csv", infer_schema_length=10000)

feature_cols = [
    svy.Cat("gender", ref=""),
    "eqsize",
    "cash",
    "self_empl",
    "unempl_ben",
    "age_ben",
    "surv_ben",
    "sick_ben",
    "dis_ben",
    "rent",
    "fam_allow",
    "house_allow",
    "cap_inv",
    "tax_adj",
]


income_median = df_sample["eqIncome"].median()
poverty_line = 0.6 * income_median
print(f"Poverty Line: {poverty_line}")

sample = svy.Sample(data=df_sample, design=svy.Design(wgt="weight"))
model = UnitLevel(df_sample)

results = model.ebp(
    y="eqIncome",
    x=feature_cols,
    area="district",
    pop_data=df_pop,
    transformation="boxcox",  # ebBHF usually implies Box-Cox/Log-Shift
    transform_shift=300.0,  # Matches R 'constant=3600'
    boxcox_param=None,  # Let model estimate Lambda (like ebBHF default)
    indicators=[Indicator.POVERTY_GAP],  # Matches R 'povgap'
    threshold=poverty_line,
    n_reps=50,
    n_mc=20,
    rstate=99,
)

# 4. Print Results
print("\n--- EBP Estimates (Matches result$eb) ---")

# Use msgspec's native utility to convert the list of Structs to dictionaries
# This is the fastest way to prepare data for Polars
df_results = results.to_polars(component="predictions")

# Filter and select
target_indicator = str(Indicator.POVERTY_GAP)
print(
    df_results.filter(pl.col("indicator") == target_indicator).select(
        [pl.col("area").alias("prov"), pl.col("pred").alias("Poverty Gap")]
    )
)
