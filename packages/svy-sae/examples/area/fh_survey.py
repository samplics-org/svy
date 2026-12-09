# examples/area/fh_survey.py
from pathlib import Path

import polars as pl

import svy

from svy_sae import AreaLevel, smooth_variance


DATA_DIR = Path(__file__).parents[2] / "data/WB"

survey = svy.io.read_csv(DATA_DIR / "WLD_2023_SYNTH-SVY-HLD-EN_v01_M.csv")
sample = svy.Sample(
    data=survey,
    design=svy.Design(stratum=["geo1", "urbrur"], psu="ea", wgt="hhweight", singleton="center"),
)

# Direct estimates by district.
direct = (
    sample.estimation.mean(y="pc_exp", by="geo2")
    .to_polars()
    .with_columns(log_est=pl.col("est").log(), log_n=pl.col("n").log())
)

# Smooth the variances; districts with df = 0 (not estimable) get the model's.
direct = smooth_variance(direct, x=["log_est", "log_n"], se="se", df="df")

# District covariates from the census, for all 61 districts.
census = pl.scan_csv(DATA_DIR / "WLD_2023_SYNTH-CEN-HLD-EN_v01_M.csv")
aux = (
    census.group_by("geo2")
    .agg(
        urban=(pl.col("urbrur") == "Urban").mean(),
        electricity=(pl.col("electricity") == "Yes").mean(),
        refrigerator=(pl.col("refrigerator") == "Yes").mean(),
        hhsize=pl.col("hhsize").mean(),
    )
    .collect()
)

# Unsampled districts are predicted from the census covariates.
results = AreaLevel(direct).fh(
    y="est",
    x=["urban", "electricity", "refrigerator", "hhsize"],
    area="geo2",
    variance="variance_smoothed",
    pop_data=aux,
)
print(results)
print(results.to_polars("predictions").filter(~pl.col("in_sample")))
