# examples/area/fh_eusilcA.py
from pathlib import Path

import polars as pl

import svy

from svy_sae import AreaLevel


DATA_DIR = Path(__file__).parents[2] / "data"

# Direct estimates of mean income per district, and district covariates.
smp_agg = svy.io.read_csv(DATA_DIR / "R/eusilcA_smpAgg.csv").select("Domain", "Mean", "Var_Mean")
pop_agg = svy.io.read_csv(DATA_DIR / "R/eusilcA_popAgg.csv")

# 1. Covariates are read from pop_data, so the two frames need no join.
results = AreaLevel(smp_agg).fh(
    y="Mean",
    x=["cash", "self_empl"],
    area="Domain",
    variance="Var_Mean",
    pop_data=pop_agg,
    method="reml",
)
print(results)

# 2. Districts without a direct estimate get the synthetic estimate x'beta.
unsampled = smp_agg["Domain"].sort().gather_every(9).head(10)
results_oos = AreaLevel(smp_agg.filter(~pl.col("Domain").is_in(unsampled))).fh(
    y="Mean",
    x=["cash", "self_empl"],
    area="Domain",
    variance="Var_Mean",
    pop_data=pop_agg,
    method="reml",
)
print(results_oos.area_match)
print(results_oos.to_polars("predictions").filter(~pl.col("in_sample")))
