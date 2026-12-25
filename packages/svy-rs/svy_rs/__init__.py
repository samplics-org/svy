# svy_rs/__init__.py
"""
svy-rs: Internal Rust extension for the svy package.
WARNING: This is an internal package. Do not depend on it directly.
"""

from svy_rs._internal import (
    KernelRuntimeError,
    KernelValueError,
    adjust_nr,
    calibrate,
    calibrate_bounded,
    calibrate_bounded_by_domain,
    calibrate_by_domain,
    calibrate_parallel,
    create_bootstrap_wgts,
    create_brr_wgts,
    create_jk_wgts,
    create_sdr_wgts,
    # Regression
    fit_glm_reps_frames_rs,
    fit_glm_reps_imputed_rs,
    fit_glm_rs,
    fit_multinomial_reps_frames_rs,
    fit_ordinal_reps_frames_rs,
    # Imputation
    ImputerKernel,
    LinearizedVariance,
    impute_batch_rs,
    reimpute_estimate_rs,
    normalize,
    poststratify,
    # Weighting
    rake,
    rao_scott_rs,
    ranktest_rs,
    # Replication
    replicate_assoc,
    replicate_factor_total,
    replicate_mean,
    replicate_median,
    replicate_prop,
    replicate_quantile,
    replicate_ratio,
    replicate_total,
    select_pps_batch_rs,
    select_pps_rs,
    # Sampling
    select_srs_batch_rs,
    select_srs_rs,
    tabulate_rs,
    # Taylor linearization
    taylor_assoc,
    taylor_factor_total,
    taylor_factor_total_batch,
    taylor_mean,
    taylor_mean_batch,
    taylor_mean_multi,
    taylor_median,
    taylor_median_multi,
    taylor_prop,
    taylor_prop_batch,
    taylor_prop_multi,
    taylor_quantile,
    taylor_quantile_batch,
    taylor_quantile_multi,
    taylor_ratio,
    taylor_ratio_batch,
    taylor_ratio_multi,
    taylor_score_covariance,
    taylor_total,
    taylor_total_batch,
    taylor_total_multi,
    weighted_quantile_at,
    trim_weights,
    trim_weights_matrix,
    # Categorical
    ttest_rs,
)

__version__ = "0.23.0"
