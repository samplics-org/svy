from pathlib import Path

import svy

from svy_sae import UnitLevel


DATA_DIR = Path(__file__).parents[1] / "data"

# 1. Load Data
# Ensure you have the CSV files in data/R/
smp_df = svy.io.read_csv(DATA_DIR / "R/cornsoybean.csv")
pop_df = svy.io.read_csv(DATA_DIR / "R/cornsoybeanmeans.csv")

print(f"Fitting model on {smp_df.height} units...")

model = UnitLevel(smp_df)

# -------------------------------------------------------------------------
# R reference values: EBLUP from sae::eblupBHF, MSE from its bootstrap sae::pbmseBHF
# -------------------------------------------------------------------------
r_results = {
    # Domain: (EBLUP, MSE)
    1: (122.5825, 79.98240),
    2: (123.5274, 74.29900),
    3: (113.0343, 75.29188),
    4: (114.9901, 69.53676),
    5: (137.2660, 50.80202),
    6: (108.9807, 59.09959),
    7: (116.4839, 46.02328),
    8: (122.7711, 55.13364),
    9: (111.5648, 49.37478),
    10: (124.1565, 41.31504),
    11: (112.4626, 38.72655),
    12: (131.2515, 37.19752),
}

r_sigma_e2 = 297.7128
r_sigma_u2 = 63.3149

# -------------------------------------------------------------------------
# Run 1: Analytical MSE (Prasad-Rao)
# -------------------------------------------------------------------------
print("\n--- 1. Running Analytical MSE (Prasad-Rao) ---")
results_ana = model.eblup(
    y="CornHec",
    x=["CornPix", "SoyBeansPix"],
    area="County",
    pop_data=pop_df,
    pop_size="PopnSegments",
    method="reml",
    mse="analytical",
    intercept=True,
    max_iter=500,
    tol=1e-4,
)

# Inspect Model Stats
sigma_e2_py = results_ana.component("residual").est
sigma_u2_py = results_ana.component("area").est

print(f"{'Parameter':<15} {'Python':>10} {'R (sae)':>10} {'Diff':>10}")
print("-" * 50)
print(
    f"{'Log-Likelihood':<15} {results_ana.stats.log_likelihood:>10.4f} {'-161.0058':>10} {'-':>10}"
)
print(
    f"{'Sigma_e^2':<15} {sigma_e2_py:>10.4f} {r_sigma_e2:>10.4f} {sigma_e2_py - r_sigma_e2:>10.4f}"
)
print(
    f"{'Sigma_u^2':<15} {sigma_u2_py:>10.4f} {r_sigma_u2:>10.4f} {sigma_u2_py - r_sigma_u2:>10.4f}"
)

# Print Predictions Table
print("\n--- EBLUP Comparison ---")
print(f"{'County':<8} {'Py EBLUP':>10} {'R EBLUP':>10} {'Diff':>8}")
print("-" * 40)

for p in results_ana.prediction:
    if p.area in r_results:
        r_est = r_results[p.area][0]
        print(f"{p.area:<8} {p.pred:>10.2f} {r_est:>10.2f} {p.pred - r_est:>8.4f}")

# -------------------------------------------------------------------------
# Run 2: Parametric Bootstrap MSE
# -------------------------------------------------------------------------
print("\n\n--- 2. Running Parametric Bootstrap MSE (B=500) ---")
# With only 12 areas Prasad-Rao overstates the MSE, most where n_i >= 3.
results_boot = model.eblup(
    y="CornHec",
    x=["CornPix", "SoyBeansPix"],
    area="County",
    pop_data=pop_df,
    pop_size="PopnSegments",
    method="reml",
    mse="bootstrap",
    n_reps=500,
    rstate=12345,
    max_iter=500,
    tol=1e-4,
)

# R's MSE is a bootstrap too, so compare like with like; both carry Monte Carlo error.
print("\n--- MSE Comparison: Analytical, Bootstrap (B=500), R bootstrap ---")
print(f"{'County':<8} {'Ana MSE':>10} {'Boot MSE':>10} {'R MSE':>10}")
print("-" * 42)

boot_map = {p.area: p.mse for p in results_boot.prediction}

for p_ana in results_ana.prediction:
    if p_ana.area in boot_map and p_ana.area in r_results:
        r_mse = r_results[p_ana.area][1]
        print(f"{p_ana.area:<8} {p_ana.mse:>10.2f} {boot_map[p_ana.area]:>10.2f} {r_mse:>10.2f}")
