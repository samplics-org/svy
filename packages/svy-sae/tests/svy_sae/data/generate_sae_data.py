# tests/svy_sae/data/generate_sae_data.py

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl


# 1. SETUP & CONFIGURATION
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
BASE_DIR.mkdir(parents=True, exist_ok=True)
np.random.seed(2025)  # Reproducible seed

# Hierarchy Parameters
N_REGIONS = 4
COUNTIES_PER_REGION = 10
N_COUNTIES = N_REGIONS * COUNTIES_PER_REGION
CLUSTERS_PER_COUNTY = 10  # Reduced clusters per county to make "small" areas really small
AVG_HH_SIZE = 50  # Reduced people per cluster

# Design Parameters
# We drastically reduce sampling rates to creating higher variances
# Real surveys often sample < 5% of the population
SAMPLING_PROBS = {
    "1": 0.05,  # 5% (Moderate Variance)
    "2": 0.02,  # 2% (High Variance)
    "3": 0.01,  # 1% (Very High Variance)
    "4": 0.05,
}

# 2. GENERATE CENSUS (The Population Truth)
# -----------------------------------------------------------------------------
print("Generating Complex Census Hierarchy...")

data_rows = []
cluster_counter = 1

for r in range(1, N_REGIONS + 1):
    region_id = str(r)

    # Create Counties in this Region
    start_c = (r - 1) * COUNTIES_PER_REGION + 1
    end_c = start_c + COUNTIES_PER_REGION

    for c in range(start_c, end_c):
        county_id = c

        # True Area Effect (u_i) - The signal we want to recover
        # Increased spread to make areas distinct
        true_area_effect = np.random.normal(0, 6000)

        # Create Clusters (PSUs) in this County
        for _ in range(CLUSTERS_PER_COUNTY):
            psu_id = cluster_counter
            cluster_counter += 1

            # Cluster Effect (Design Effect)
            cluster_effect = np.random.normal(0, 2000)

            # Generate People in this Cluster
            # More variability in cluster sizes
            n_people = np.random.randint(40, 150)

            for p in range(n_people):
                data_rows.append(
                    {
                        "region_id": region_id,
                        "county_id": county_id,
                        "psu_id": psu_id,
                        "area_effect": true_area_effect,
                        "cluster_effect": cluster_effect,
                    }
                )

df_census = pl.DataFrame(data_rows)
n_pop = df_census.height
print(f"  -> Generated {n_pop} individuals across {cluster_counter - 1} PSUs.")

# B. Add Demographics & Income
# -----------------------------------------------------------------------------
age = np.random.randint(18, 86, size=n_pop)
sex = np.random.binomial(1, 0.5, size=n_pop)
educ = np.random.choice([1, 2, 3], size=n_pop, p=[0.2, 0.5, 0.3])

# Increased Noise (sigma_e) substantially to drive up variance
noise = np.random.normal(0, 12000, size=n_pop)

income = (
    25000
    + (250 * age)
    + (1500 * sex)
    + (10000 * educ)
    + df_census["area_effect"].to_numpy()
    + df_census["cluster_effect"].to_numpy()
    + noise
)
income = np.maximum(income, 0)  # No negative income

df_census = df_census.with_columns(
    [
        pl.Series("age", age),
        pl.Series("sex", sex),
        pl.Series("education", educ),
        pl.Series("income", income),
    ]
)

# 3. SELECT SAMPLE (The Survey Design)
# -----------------------------------------------------------------------------
print("\nSelecting Survey Sample (Stratified Two-Stage)...")

# Define "Ghost Counties" (Areas with 0 sample)
ghost_counties = [5, 15, 25, 35]

sampled_rows = []
clusters_df = df_census.group_by(["region_id", "county_id", "psu_id"]).len()

for row in clusters_df.iter_rows(named=True):
    reg = row["region_id"]
    cty = row["county_id"]
    psu = row["psu_id"]

    if cty in ghost_counties:
        continue

    # Sampling Logic
    # We sample WHOLE CLUSTERS (PSUs)
    prob_selection = SAMPLING_PROBS[reg]

    # Random selection of PSU
    if np.random.rand() < prob_selection:
        # If selected, calculate weight
        weight = 1.0 / prob_selection

        # Add slight weight noise (non-response adjustment simulation)
        final_weight = weight * np.random.uniform(0.95, 1.05)

        # Sub-sampling within cluster:
        # Instead of taking everyone, let's take a random 20% of the cluster
        # This increases the design effect and variance
        in_cluster_subsample = True

        sampled_rows.append(
            {
                "psu_id": psu,
                "survey_weight": final_weight * 5.0,  # Adjusted for 20% subsample (1/0.2 = 5)
                "selected_psu": True,
            }
        )

df_psu_selection = pl.DataFrame(sampled_rows)

# Join back to get people, then subsample people within selected PSUs
df_sample_stage1 = df_census.join(df_psu_selection, on="psu_id", how="inner")

# Stage 2: Randomly select 20% of people in those clusters
df_sample = df_sample_stage1.filter(
    pl.int_range(0, pl.len()).shuffle().over("psu_id") < (pl.len() * 0.2)
)

# 4. SAVE DATASETS
# -----------------------------------------------------------------------------
today = date.today().strftime("%Y%m%d")
f_census = BASE_DIR / f"sae_census_{today}.csv"
f_sample = BASE_DIR / f"sae_sample_{today}.csv"

print(f"Saving Census (N={df_census.height})...")
df_census.write_csv(f_census)

print(f"Saving Sample (n={df_sample.height})...")
df_sample.write_csv(f_sample)

print("\n--- DATA GENERATION REPORT ---")
print(f"Census File: {f_census}")
print(f"Sample File: {f_sample}")
print("-" * 30)
print(f"Total Regions:   {N_REGIONS}")
print(f"Total Counties:  {N_COUNTIES}")
print(f"Sampled Count:   {df_sample['county_id'].n_unique()}")
print(f"Sample Rows:     {df_sample.height}")
print("-" * 30)
print("Sample Weights Summary:")
print(df_sample["survey_weight"].describe())
