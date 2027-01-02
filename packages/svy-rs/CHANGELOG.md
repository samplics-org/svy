# Changelog

All notable changes to **svy_rs**, the internal Rust extension powering `svy`'s estimation and replicate-weight kernels, are recorded here. It is not a supported public API — depend on [`svy`](../svy/CHANGELOG.md), not on this directly; entries are technical and describe what changed for `svy`'s use of the extension. Follows [Semantic Versioning](https://semver.org/) and [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed

- `select_pps_rs` and `select_pps_batch_rs` check the sizes before they take a whole stratum. With `n` at or above the stratum size, every method without replacement returned all the units with probability 1, including units with a zero, negative or non-finite size. They now raise the same errors as for a smaller `n`.
- `ImputerState::fit_from_seed` / `impute_batch_rs` uses discrete Approximate Bayesian Bootstrap (`Multinomial(r_c, 1/r_c)` within each cell) instead of strictly positive `Exp(1)` multipliers for `ImputerMethod::Knn` multiple imputation, so ~37% of donors drop out per draw and `k`-nearest-neighbour donor pools vary across imputations.

## [0.24.0] — 2026-12-26

### Added

- `tabulate_rs(return_cov=True)` adds `prop` and `prop_cov` (the cell proportions and the rows of their covariance) to the cells, and `n_obs` and `nu` (the design df of the test) to the statistics. `ranktest_rs(return_cov=True)` adds `beta` and `cov`, the k-sample test's group effects and their covariance, row-major; null on two-sample rows. The frames are unchanged without it.
- `rao_scott_rs`: the Rao-Scott test of a table from its proportions and any covariance of them, with the sum of its generalized design effects. svy uses the three to combine tables and rank tests over imputations.
- `create_sdr_wgts` builds more Hadamard orders, by doubling a smaller matrix and by Paley's second construction: 28, 88, 96, 112, 120, 124, 136, 144, 148, 160, 176, 184 and 196 up to 200. `create_brr_wgts` keeps the orders it had, since a smaller order would reject the `n_reps` some designs use: 32 with 26 strata, for example.
- `taylor_score_covariance`: the variances and the row-major covariance of estimates given as columns of weighted scores, with the domains, singleton rules, finite population corrections and calibration sweep of the estimation kernels. svy uses it to add the uncertainty of imputed values to the scores.
- `ImputerKernel`, `impute_batch_rs` and `LinearizedVariance`: Rust kernels for survey imputation (`mean`, `ratio`, `regression` with optional residual draw, `hotdeck`, `knn` and `pmm` using `xoshiro256**`), parallel multiple imputation and replicate reimputation, and Taylor variance addition (donor score additions, finite population correction `V_2`, and direct `TaylorDesign` covariance without score-frame round-trips).
- `taylor_{mean,total,factor_total,ratio,prop,quantile}_batch`: parallel multi-column Taylor estimators sharing one design build, calibration sweep and `by`-group index with full per-column covariance, used to evaluate multiple imputations in one pass.
- `reimpute_estimate_rs`, `fit_glm_reps_imputed_rs`, and `fit_{glm,ordinal,multinomial}_reps_frames_rs`: fused parallel Rust kernels for single-imputation replicate estimation (`mean`, `total`, `ratio`, `prop`, `factor_total`, `quantile`, `cov`, `corr`) and replicate regression refits across imputed replicates.
- `replicate_{mean,total,factor_total,ratio,prop,quantile}_batch`, `fit_glm_batch_rs`, `tabulate_batch_rs`, `ttest_batch_rs`, and `ranktest_batch_rs`: parallel multi-imputation batch kernels sharing one prepared frame, replicate specification, and calibration sweep across imputations.
- `LinearizedVariance` GLM methods (`glm_unit_scores`, `add_glm_base_scores`, `add_glm_outcome_contribution`, `add_glm_predictor_contribution`, `add_glm_where_only_block`, `add_glm_members_block`): Taylor variance addition for single-imputation GLMs across families, links, continuous/categorical predictors, offsets, domains, FPC `V_2`, and calibration sweeps.

### Fixed

- The stored Hadamard matrices of orders 36, 40, 52, 56, 76, 92 and 100 have an all-ones first row, as those of the other orders. `create_brr_wgts` and `create_sdr_wgts` leave out that row, and without it the replicates of these orders did not average to the full-sample weights. BRR uses these orders with 32 to 39, 48 to 55, 72 to 75 and 84 to 99 strata. Some of the BRR replicates of these orders are now the complementary half-samples.
- `create_sdr_wgts` closes the loop of Hadamard rows within each stratum. Every stratum started at the same row and gave its last unit a new second row, so the SDR variance of a total included half the squared sum over strata of the first units' values, and the same for the last units. The last unit now takes the stratum's first row. Row numbers continue from one stratum to the next in sorted order, and a stratum with more units than the `R - 1` usable rows of the Hadamard matrix is split into loops of near-equal size. While all units fit in those rows, the variance of a total is the sum over strata of `1/2 [(z_n - z_1)² + Σ (z_{k+1} - z_k)²]`. Weights without strata are unchanged.
- `create_sdr_wgts` rounds `n_reps` up to the smallest Hadamard order it can build, at least 4, and returns that many replicates and that df. It kept the first `n_reps` columns of the larger matrix, which are not balanced, and order 2 has a single usable row, so `n_reps=2` returned the full-sample weights in both replicates.
- `ttest_rs`, `ranktest_rs`, `tabulate_rs` and the theta of the negative binomial in `fit_glm_rs` return a NaN standard error when the variance is NaN. They returned 0, because `f64::max(NAN, 0.0)` is 0. The variance is NaN when a replicate has no weight in a group or domain, when `scale` finds only singleton strata, and when the scores of a rank test are infinite. A small negative variance from rounding still gives 0.

## [0.23.0] — 2026-12-10

### Added

- `fit_ordinal_rs` and `fit_ordinal_reps_rs`: cumulative-link (ordinal) regression, `P(Y <= j) = F(kappa_j - x'beta)`, on level codes `0..n_levels`. Links `logit`, `probit`, `cloglog`, `loglog` and `cauchit` with MASS `polr`'s meanings. Newton–Raphson on analytic derivatives from the null model's cut points, halving any step that unorders the cut points or lowers the likelihood; it has converged only on a full Newton step within tolerance that needed no ridge. The covariance is R `svyolr`'s design-based sandwich, with domains (`where_col`), the calibration sweep and the singleton rule as the GLM fit takes them; replicate refits start from the full-sample fit, as `svyolr` on a replicate design. Matches `svyolr` to 1e-6 after two corrections to it: its `"cloglog"` fits `loglog`, and it bounds the cut points at ±100 instead of ±∞, which moves cauchit fits. A response code outside the levels, a level with no weight, fewer than two levels, or a predictor collinear with the cut points raises.
- `fit_ordinal_parallel_rs` and `fit_ordinal_parallel_reps_rs`: the binary fits behind the parallel-lines (Brant) test, `Y <= j` against `Y > j` with the ordinal link at each of the J-1 cuts, and their joint design-based covariance from the stacked influence functions, with the ordinal fit's domains, calibration sweep and singleton rule. Each cut reports its own convergence, so a cut that the predictors separate does not hide the others; replicate refits start from the full-sample cut fits. Matches R's binary fits through `svyrecvar` and the stacked `svyglm(yb ~ split * x)` route's Wald F.
- The ordinal fits carry the GLM's separation record, `(boundary_rows, gram)`, per cut edge as the multinomial one is per level. An edge is at its limit when sending `F` there costs less deviance than the fit resolves, and under cauchit also when its tail mass is below `10 eps^(1/3) / pi`, where the curvature is rounding and the fit cannot push it further. A row counts in `boundary_rows` when it loses an edge (both, at probability 1), and the Gram is of the edges left, `(-x, e_j)` over beta and the cut points, whose null space holds the coefficients the data do not identify; so a dummy spread over the top levels, which separates with no row at probability 1, is recorded. The ordinal fit and each replicate refit carry one; the parallel-lines fits carry one per cut, since a dummy held in a middle level leaves the ordinal fit identified but separates every cut. A separated fit ends unconverged, at `max_iter` or where the solve takes a ridge, with the other coefficients at the fit without the separated rows.
- `fit_multinomial_rs` and `fit_multinomial_reps_rs`: baseline-category (multinomial) logit, `log P(Y = j) / P(Y = b) = x'beta_j`, on level codes `0..n_levels` with the base level `b` given as its code; parameters stacked by level in code order, the base skipped, each block the intercept (optional, as Stata's `noconstant`) then the predictors. Newton–Raphson on the analytic score and Hessian from the null model's intercepts, with the ordinal fit's convergence rule. The covariance is the design-based sandwich through the ordinal fit's machinery, with its domains, calibration sweep and singleton rule; replicate refits start from the full-sample fit. Matches Stata's `svy: mlogit` to 3e-14, coefficients and SEs, on a stratified cluster design, a domain, a poststratified design and without an intercept. A response code outside the levels, a base outside them, a level with no weight, fewer than three levels, or a predictor collinear with the others raises. The fit and each replicate refit carry the GLM's separation record: a row counts when the fit pushed one of its unobserved levels to probability 0, and the Gram is over every parameter, from the other rows' contrasts of their observed level against each level still above 0, so a covariate level absent from one outcome flags only that outcome's coefficient (or, when the absent outcome is the base, every equation's coefficient but not their differences).

## [0.22.1] — 2026-12-09

### Fixed

- A GLM or negative binomial fit with a NaN or infinite predictor on rows outside the domain or with zero weight fits as if those values were finite. It raised a false rank-deficiency error, as those rows' zero weight times NaN is NaN. svy's `glm.fit` was not affected: it zeroes non-finite predictors before the kernel.

## [0.22.0] — 2026-12-03

### Changed

- **Breaking: svy-rs needs Python 3.12 or later,** as svy does; its wheels are built for the stable ABI from 3.12 (`abi3-py312`).

### Fixed

- A rank test by domain whose domains compare different numbers of groups (two in one, three in another) returns a row per domain, each with the columns of both tests, null where one does not apply. It raised a shape error from stacking the rows.
- The calibration sweep with `pins_total=false` adds `prev_w_i · Σx / Σprev_w` over in-scope rows after the fixed-total sweep, for every `SweepKind`; `sweep_shares` is gone. `Raking` no longer ignores `pins_total`. Thanks to @soodoku.
- The joint negative binomial variance applies the calibration adjustment to each score column before aggregating by sampling unit. Thanks to @soodoku.
- The Taylor covariance and correlation kernels now apply the design’s calibration adjustment to their linearized scores. Thanks to @soodoku.

## [0.21.0] — 2026-11-09

### Added

- `taylor_quantile`, `taylor_quantile_multi`, `taylor_median` and `taylor_median_multi` take `return_cdf`: with it they return `(frame, cdfs)`, where `cdfs` lists each domain's `(label, (values_sorted, cdf))` (label `None` when ungrouped, one entry per variable for the multi forms; `None` in place of the arrays when the domain has no weight). These are the arrays the estimate came from, moved into numpy without a copy, so svy inverts them for the Woodruff limits instead of sorting the data again.
- **BREAKING: `rake` no longer takes `ll_bound`/`up_bound`**, and the `BOUNDS_EXCEEDED` error is gone; svy holds raking bounds through `calibrate_bounded(distance="raking")` instead of checking them after IPF.
- `calibrate_bounded` and `calibrate_bounded_by_domain` take `distance="raking"`: g = clamp(exp(u)), with the derivative zero exactly where g is clamped (R's `cal.raking` cuts at `lower - 1`, `upper - 1` and stalls feasible problems), a small Levenberg–Marquardt term so rows held at a bound can move back, and a backtracking search on the dual when the full Newton step does not shrink the misfit.
- `calibrate_bounded` and `calibrate_bounded_by_domain`: linear calibration with g held in `[lower, upper]`, a port of R survey's `grake` with `cal.linear` (Newton steps on `MASS::ginv`, R's stopping rule and pre-scaling). Each returns the weights and, per column (and domain), the largest `|misfit| / (1 + |t|)` and the Newton steps taken; a column that did not converge holds the last iterate.

### Changed

- The kernels move to `svy-core` (`core/`), a plain-Rust crate with no pyo3 or numpy, in one Cargo workspace with `svy_rs`, which keeps only the Python bindings: the `#[pyfunction]`s, frame and numpy conversion, and the Python exceptions. Core holds the `Coded` error contract, the RNG, SRS/PPS selection, the weighting, estimation, categorical and regression kernels, the criterion benches, and the frame-level entry points the bindings call (`estimation::taylor_frame`, `estimation::replication_frame`, `categorical::frame`). Core items are `pub` only where the bindings or benches use them. `PpsMethod` and `RankScoreMethod` parse through `FromStr`. Python-facing names, signatures and errors are unchanged; `cargo test -p svy-core` and `cargo bench -p svy-core` need no Python.
- Taylor quantiles and medians collect their (value, weight) pairs from plain slices and sort them in parallel with a stable sort, so tied values keep row order (a NaN value keeps the sequential sort): quantiles about 30% and medians about 40% faster, identical results.
- `tabulate_rs` builds the Taylor design once per table instead of once per cell, again for the totals and again for the covariance, and reads each row's cell once: about twice as fast, identical results.
- Replicate quantiles and medians sort once with a stable parallel sort, run the full-sample weights in the same parallel batch as the replicates, and read each replicate's weights sequentially, finding each probability's bracket in a streaming pass instead of storing every replicate's sorted values and CDF (an infinite weight keeps the stored path): about 40% faster, identical results.
- `taylor_prop`, `taylor_factor_total` and `taylor_prop_multi` read each row's level once and build every level's indicator from those codes, instead of hashing the strings for the levels and comparing every string again per level: about 40% faster, identical results.
- The replicate kernels index domains and levels with `FxHashMap` instead of std's SipHash, which hashed every row's string: replicate `mean(by=)` about 33% and `prop` about 15% faster, identical results (codes follow first appearance, so the hash plays no part in them).
- Grouped Taylor means and proportions expand each domain's mask once for the estimate, scores and SRS variance instead of once in each, and keep the scores as the variance's array instead of copying them out of a `Float64Chunked`: 6–14% faster in the kernel, identical results.
- Release builds use thin LTO. Without it the GLM fit ran 23% slower once its kernels sat in another crate; fat LTO with one codegen unit fixed that but cost tabulation 15%.
- The GLM fit sums its cross-products over eight lanes, and runs its per-row passes (η, μ and the deviance terms, the IRLS weights and working response, separation, the null deviance), the `X'Wz` columns and the sandwich's per-stratum and per-column sums in parallel, still adding the deviances and the meat's terms in row and stratum order: Taylor fits about 3.2× and replicate fits about 12% faster. The lanes change the summation order, so estimates and SEs move in the last digits (at most 5e-14 in the cases compared).

## [0.20.0] — 2026-10-28

### Added

- `replicate_mean`, `replicate_total`, `replicate_ratio`, `replicate_prop`, `replicate_factor_total` and `replicate_assoc` take `deff_ref` (`"wor"`/`"wr"`); when given they add a `deff` column, the replicate variance over the Taylor kernels' SRS reference, per by-domain.

### Changed

- `taylor_api`, `glm` and `categorical::api` are directory modules split along their old sections; every path stays the same and no code changed. `taylor.rs` stays one file: splitting it cost 3–7% on the Taylor kernels.
- Kernel items are `pub(crate)`, enforced by `unreachable_pub`; the benches reach their kernels through `_internal::bench`. Removed, unused: `RepMethod` and `replicate_coefficients` (the coefficients come from Python's `RepWgts`), the `matrix_*` quantile/median replicate path, and the old Taylor quantile, median and Woodruff helpers.
- **BREAKING: an unknown singleton method, quantile method or rank score raises** `INVALID_CHOICE` instead of falling back to none, `higher` or Wilcoxon; so does a singleton suffix other than `:domains`. `"none"` is accepted explicitly. svy only sends valid names.
- **Calibration solves the unit-diagonal system `D A D`** (`D = diag(A)^-1/2`) in both the Gaussian solve and its pseudo-inverse fallback, so the units of the weights and auxiliaries no longer decide whether a system counts as singular. Redundant controls with inconsistent totals gave results that changed with the units (rounding noise from 1e3 up); they now get one answer at every scale, the minimum-norm solution of the scaled system rather than R `ginv`'s on the unscaled one. Consistent controls are unchanged.
- Normalization, raking, nonresponse and the bounds check treat a sum or weight as zero only when it is zero, not at or below 1e-10, so weights in very small units are adjusted instead of left alone or refused.
- **BREAKING: estimation and categorical kernels raise coded exceptions.** Bad input raises `svy_rs.KernelValueError` (a `ValueError`) and a numerical or polars failure `svy_rs.KernelRuntimeError` (a `RuntimeError`), each with a `code` that reuses `svy.errors.Code` names (`INVALID_CHOICE`, `SHAPE_MISMATCH`, `REP_COEFS_LENGTH_MISMATCH`, `TEST_GROUP_COUNT`, ...) plus `ZERO_DENOMINATOR` and `KERNEL_INTERNAL`. Input errors that were `RuntimeError`s, such as the t-test and rank-test group counts, are now `ValueError`s; messages are unchanged, except the unknown replicate `center` now names the accepted `'rep_mean'` and `'estimate'`.
- **BREAKING: the regression kernels raise the coded exceptions too** (`fit_glm_rs`, `fit_glm_reps_rs`, `design_vcov_rs`, and `fit_wols` under the t-test and rank test). Family, link, theta, rank deficiency, too few observations, null and non-finite values are `ValueError`s (were `RuntimeError`), with the codes svy already used for them plus `NB_THETA_DIVERGED`; a failed information-matrix inversion or non-finite coefficients raise `GLM_DEGENERATE`, and a `by_col` failure carries its first level's code. Messages are unchanged.
- `taylor_assoc` and `replicate_assoc` give a NaN estimate for a domain with no weight instead of failing.
- **BREAKING: weighting and sampling kernels raise the coded exceptions, and refuse what they used to replace.** `WeightingError`, `ReplicationError` and `SamplingError` derive `thiserror` and carry codes (`SHAPE_MISMATCH`, `ZERO_WEIGHT`, `NO_RESPONDENTS`, `SELECTION_N_EXCEEDS_GROUP`, ...). A raking result outside its bounds is a `RuntimeError` with `BOUNDS_EXCEEDED` (was a `ValueError` known by its text). These now raise instead of falling back:
  - no `seed` for `select_srs_rs`, `select_pps_rs`, the bootstrap kernels and paired JK2 (was seed 0, or the clock);
  - an `n_map` that misses a stratum (was n = 0) or names one not in the frame (was ignored);
  - a calibration `scale` that is not finite and positive (was 1e-10), and a `calibrate_by_domain` domain without controls (was left uncalibrated);
  - a calibration-sweep record of an unknown kind, without `calib_prev_wgt`, cells or aux, or naming a missing column (was variance with fixed weights).

### Fixed

- Brewer PPS draws with Brewer's general draw-r rule, so inclusion probabilities equal the reported n·p for any n, not only n = 2 (the n = 2 rule was off by up to 1.3% relative at n = 3). After certainty extraction the remaining draws use n_rem·p over the remaining measure of size instead of the full-frame p.
- `ranktest_rs` takes the `calib_*` arguments and sweeps the rank-score influence values, two-sample and k-sample, as `ttest_rs` does.
- `ranktest_rs` k-sample applies `fpc_col`, `ssu_col` and `fpc_ssu_col`: `influence_covariance` takes them and builds the two-stage, FPC-aware design.
- `probit` refines Acklam's approximation with one Halley step, so van der Waerden rank scores and the probit link match R `qnorm` to rounding instead of 1e-9.
- Kernel inputs whose lengths disagree raise `SHAPE_MISMATCH` instead of panicking or zero-padding: GLM and negative binomial fits (weights, design columns, offset, domain mask, predictors) and the t-test and rank-test WOLS. svy always passes equal lengths.
- `rao_scott` returns NaN statistics instead of panicking on NaN proportions or a failed SVD, and instead of 0 and p = 1 when the test is undefined. The Taylor design df no longer underflows when strata outnumber PSUs.
- `tabulate_rs` gives a NaN SE for a NaN cell share, Taylor and replication, instead of 0.
- The `replicate_*` kernels take `degrees_of_freedom` as a float and return the `df` column as `Float64`, so a fractional replicate df is no longer truncated (was `u32`). `tabulate_rs` returns its cells' `df` as `Float64` too, Taylor and replication.
- `ttest_rs` and `ranktest_rs` with `by_col` give a NaN row for a by-group with no weight or fewer than the groups the test needs.
- `scores_corr` returns zero scores for a constant column instead of an error, and `taylor_assoc` reports a NaN SE, variance and deff for any NaN estimate.
- `adjust_nr` returns `WeightingError::NoRespondents` when the full-sample column (column 0) has a class with nonrespondent or unknown weight but no units to carry it, instead of a factor of 1. Replicate columns keep the factor of 1.
- The calibration solve falls back to an SVD pseudo-inverse with R `ginv`'s tolerance on a singular system, instead of a Tikhonov ridge.
- The GLM `df_resid` is NaN, not 1, when the domain leaves no design df, and a non-finite null deviance is NaN, not 0.

## [0.19.1] — 2026-10-15

### Fixed

- `svy_rs.__version__` reported 0.18.1 in the 0.19.0 wheel.

### Added

- Python 3.15 classifier; the abi3 wheels already install there.

## [0.19.0] — 2026-10-12

### Added

- `select_srs_batch_rs` and `select_pps_batch_rs` run `select_srs_rs` / `select_pps_rs` once per seed, in parallel, from one set of inputs. `SrsN` and `PpsN` derive `Clone`.
- `fit_glm_reps_rs` refits a GLM under each replicate weight column, in parallel, and returns each replicate's coefficients and separation record, or its error message. `fit_glm_domain` with `want_variance = false` now fills the separation record; the negative binomial's theta loop, its other caller, ignores it.

### Changed

- `select_srs_rs` and `select_pps_rs` read `frame`, `mos` and `stratum` from a numpy array of the exact dtype in place, or copy any other sequence as before.
- `into_contiguous` rechunks when any column has several chunks (it checked the first column only) and is used by the replication kernels, `tabulate_rs`, `ttest_rs`, `ranktest_rs`, `design_vcov_rs` and `fit_glm_reps_rs` as well as the Taylor ones. Chunked replicate columns had sent the replication kernels to a per-cell copy.
- `taylor_covariance_apply_in` forms cross-products only among the columns with a nonzero value in a stratum (PSU totals, element rows, or SSU totals at stage 2), falling back to every column when one is non-finite. Bit-identical; the element-design branch no longer allocates a `strata × k × k` buffer.
- Replicate quantiles: `quantile_estimates_cols` and `quantile_by_domain_cols` sort `y` once (per domain) and run the replicates in parallel on the replicate columns in place. `matrix_quantile_estimates` and `matrix_quantile_by_domain` wrap them. Bit-identical to sorting per replicate.

## [0.18.1] — 2026-10-10

### Changed

- **Requires polars 2.0 or later** (was 1.39.1), as svy does. The Rust side is unchanged (polars crate 0.55).

### Fixed

- Grouped Taylor kernels (`taylor_mean`, `taylor_total`, `taylor_ratio`, `taylor_prop`, `taylor_factor_total`, `taylor_quantile`, `taylor_median`, `taylor_assoc`), `replicate_assoc` and `fit_glm_rs` with `by_col` return by-groups in sorted order. They followed polars' hash order, which changed from process to process; `svy` re-sorts, so its results are unchanged.
- Faster Taylor kernels, same results. The design build densifies UInt32 codes and maps PSUs to strata through lookup tables instead of hash maps (a PSU code shared by two strata keeps the hash path); the df counts PSUs the same way. Grouped kernels take each group's df from the built design rather than re-indexing the columns, build each group mask once, overlap group discovery with the design build, and `taylor_prop` builds each level's indicator once rather than per group. Domain masks are read from their bits; `active_count` and the ungrouped total read contiguous weights directly. `fit_glm_rs`'s separation check skips the log for binomial rows far from the boundary.

## [0.18.0] — 2026-09-30

### Added

- `tabulate_rs`, `ttest_rs` and `ranktest_rs` take `rep_weight_cols`, `rep_coefs`, `rep_df` and `variance_center` for a replication variance (`categorical::replicate`). Cell proportions, totals and means are re-estimated with each replicate; rank tests re-total the full-sample influence values. The stratum, PSU, FPC, singleton and calibration arguments are not used on that path. `ranktest_rs` takes `scores_given` (replication only) for scores computed by the caller, and its two-sample output has `level_0` and `level_1`. `rao_scott` takes the design df `nu` instead of the strata and PSU counts.

- The Taylor kernels read a `":domains"` suffix on `singleton_method` (`"center:domains"`, `"scale:domains"`, and `"none:domains"` for estimation's Python-side `scale` factor): a stratum with several PSUs but one holding domain rows is centred at the grand mean, or left out and counted with the singletons, as R does with `survey.adjust.domain.lonely = TRUE`. `SingletonMethod::parse_rule` and `SingletonRule` parse it; `fit_glm_rs`'s `singleton_meat` applies it too. The Taylor estimators take `domain_rows_col`, the analysis's domain rows (`where=` with its variables present): the singleton rules count a domain's rows by it whatever their weight, as R's `subset()` keeps zero-weight rows, while the df and `n` still count nonzero weights. The t-test, rank-test, table and GLM kernels count their domain the same way.

- `ttest_rs` two-sample output has `n_0` and `n_1`, the records in each group.

- `fit_glm_rs` reports quasi-complete separation: the last tuple element is now `((theta, theta_se) | None, (boundary_rows, gram) | None)`. For binomial, Poisson and negative binomial fits, `boundary_rows` counts the contributing rows at the boundary of y whose deviance contribution is below `10 * tol * (deviance + 0.1)`, and `gram` is `sum w x x'` over the other contributing rows (row-major); a coefficient outside its row space is not identified. `None` when no row is at the boundary.

- `taylor_factor_total` and `replicate_factor_total`: the estimated count of each level of a categorical column, with the joint covariance across levels and by-groups. Same arguments and output as `taylor_prop` / `replicate_prop`, which share their code (the replicate `matrix_prop_*` helpers take `normalize`).

### Fixed

- polars is built with `dtype-i8`, `dtype-i16`, `dtype-u8` and `dtype-u16`. Without them pyo3-polars rejected any frame holding an Int8/Int16/UInt8/UInt16 column (`cannot create series from Int8`), even one the kernel does not read.

- `singleton_method="scale"` (or `"average"`) in the Taylor kernels: singleton strata contribute nothing and the stage-1 variance is scaled by `nstrat/nokstrat` over the strata the domain reaches. `ttest_rs`, `ranktest_rs` and `tabulate_rs` apply `"center"` and `"scale"` within their domain (`taylor_variance_in`, `singleton_domain_rows`); `influence_covariance` and `taylor_variance_matrix` delegate to `taylor_covariance_apply_in`, so they center singletons too. `fit_glm_rs` takes `singleton_method`: `singleton_meat` adds each reached singleton stratum's PSU total centred at the grand mean, or scales the meat, for every family including the negative binomial.

- Singleton centering (`singleton_method="center"`) in a domain: the grand mean averages the PSU totals of the strata holding domain rows (inside `domain_rows_col` and the `by` level, whatever their weight), and a singleton stratum without domain rows contributes nothing, as in R's `survey:::onestage` on a subsetted design. `TaylorDesign::domain_rows` gives the rows; `taylor_variance_apply_in` and `taylor_covariance_apply_in` take them. Calibrated designs and cross-domain covariances keep the whole frame.

- Taylor mean, ratio and proportion kernels (ungrouped, grouped and batched) no longer fail on a domain with a zero denominator (no weight, or a ratio's weighted x summing to zero): that row is NaN (est, se, var, deff) and its covariance row and column are NaN, as on the replicate path.

- `tabulate_rs`'s `n` counts the rows in the domain with a nonzero weight (`active_count`). It used to include zero-weight rows. The Rao–Scott statistics are unchanged.

- `ttest_rs`'s `n` counts the rows in the domain with a nonzero weight and a non-missing `y`, like the estimators' `n`. It used to be the frame length (one-sample) or the domain size including zero-weight rows.

- `ttest_rs` and `ranktest_rs` order the levels of a numeric group (and `by`) column by value rather than as text, so `level_0`/`level_1` and the difference follow R's `factor()` order.

## [0.17.1] — 2026-09-13

### Fixed

- The `n` column of every Taylor and replicate estimator (mean, total, ratio, proportion, quantile, association; ungrouped, grouped and batched) is the number of rows with a nonzero weight, within the by-group when there is one — `taylor::active_count`. It used to be the frame length or the by-group size, which under `where=` (out-of-domain rows arrive with weight 0) included every out-of-domain row. `svy` reads it as the domain sample size of its proportion CIs.

### Changed

- `degrees_of_freedom*` treat a row as active when its weight is nonzero rather than positive, matching R's `degf`.

## [0.17.0] — 2026-09-08

### Added

- **Negative binomial**, whole. `Family::NegativeBinomial(theta)` gives `Var(mu) = mu + mu^2/theta` with MASS's `initialize` (`y + (y == 0)/6`) and `dev.resids`; `regression::negbin` adds what a family arm cannot hold — `theta_ml` (Newton on the weighted profile likelihood, `MASS::theta.ml`), the `MASS::glm.nb` outer loop alternating it with IRLS, and the joint `(beta, theta)` design-based variance, which is R `survey::svymle`'s route. `fit_glm_rs` gains `theta` and returns `(theta, theta_se)`.

- `regression::special` — `lgamma`, `digamma` and `trigamma`, written out because the crate carries no math dependency, the same reason `norm_cdf` is. Each recurs to `x >= 20` and then sums the asymptotic series; all three agree with R to 1e-14 relative over `[0.1, 1000]`, and the tests also check the recurrences across the switchover and trigamma against a numeric derivative of digamma.

- `Link::mu_eta2` — the second derivative of the inverse link, which the negative binomial's joint bread needs. Arms for all nine links.

- `design_vcov_rs` — the design-based variance-covariance of the totals of several already-weighted columns, R survey's `svyrecvar`. The GLM sandwich's meat and the negative binomial's joint variance both run through it.

- `Link::Cauchit` and `Link::Sqrt`, mirroring R's `make.link`: cauchit clamps eta at `-qcauchy(.Machine$double.eps)` and computes `pcauchy` from `atan(1/x)` outside [-1, 1] (the naive `atan(x)/pi + 0.5` loses three and a half digits at x = -1000); sqrt is `eta^2` with `mu_eta = 2*eta`, and needs no `valideta` since the kernel does no step-halving.

- - `converged` on `GlmResult`, and `where_col` on `fit_glm_rs`: a Boolean column marking a subpopulation, fitted as one domain. A `where=` clause used to be routed through `fit_glm_by` on a "true"/"false" string column, which fitted the complement as well and threw it away.

- `domain_col` on `tabulate_rs`: a Boolean column marking the rows of a subpopulation. Out-of-domain rows keep their design columns and get weight 0 (R's `subset()` on a design), so the PSU structure is intact and `degrees_of_freedom` counts the units with an in-domain row; cells are formed from in-domain keys only (a null key outside the domain is not missing), and the Rao-Scott `n`, strata and PSU counts are taken over in-domain rows. `estimate_proportions`, `estimate_totals` and `count_strata_psus` gain the matching `domain` parameter.

### Changed

- **`fit_glm_domain` takes `want_variance`.** The negative binomial's theta loop refits beta several times and needs nothing but the coefficients; the sandwich is the most expensive part of a fit. `fit_one` is the new single dispatch point over families.

- **`Family::initial_mu` takes the row's prior weight** and returns R's `family$initialize` starting value: `(w y + 1/2)/(w + 1)` for binomial, `y + 0.1` for poisson, `y` elsewhere. The old binomial seed `(y + 1/2)/2` put IRLS on a different iterate path from R's, which on a flat deviance surface means stopping somewhere else — cloglog on apistrat ended 3e-5 from R's coefficients.

- **`scale` is the Pearson dispersion for every family**, divided by `n_obs - k`. It was hard-coded to 1.0 for binomial and poisson and divided by the design `df_resid` for the rest.

- **The IRLS normal equations are a blocked cross-product** (`build_irls_normal_eqs`). The row-outer Kahan loop became columns-outer over 256-row blocks of the column-major X, so the inner loop is a contiguous dot product that vectorizes, with `w * X_a` formed once per (block, column) instead of once per (block, column pair). Blocks are grouped into fixed 8192-row parallel chunks and summed in index order, so the result is independent of the core count and of how rayon schedules the work. Kahan compensation is gone — R's `crossprod` is plain summation, and blocked f64 is ~1e-14 relative at 1e6 rows.

- **The sandwich meat no longer materialises PSU totals when there is no PSU.** Every row is then its own PSU, so `sum_i (t_i - tbar)(t_i - tbar)'` telescopes to one weighted cross-product over all rows plus a k-vector per stratum — in place of a million heap `Vec<Kahan>` behind a million-entry `HashMap`, walked k² times. With real PSUs the totals are one flat `m x k` buffer addressed through a dense slot table keyed on the PSU code, rather than a per-stratum hash map of per-PSU vectors.

- **Strata and PSU codes reuse the estimation namespace's factorizers** (`design_col_codes` / `design_pair_codes`, now `pub(crate)`). The Python layer already hands the kernel dense integer code columns with the PSU code encoding the (stratum, psu) pair; the GLM kernel was casting them back to String and hashing a `(&str, &str)` per row, ~0.4 s at 1e6 rows.

- The redundant eta/mu passes are gone: the loop's own recomputation at `beta_new` already leaves them at the committed beta, so neither the top of the next iteration nor the post-loop bread rebuild needs to redo them. That recomputation is now column-outer, one contiguous pass over X per term. `cols_to_vec` replaces `cols_to_mat` and copies each chunk's value slice wholesale instead of iterating `Option<f64>` per element.

  GLM, 1e6 rows x 20 covariates, binomial logit, release build: strata+PSU 1.60 s → 0.52 s, weights-only 5.36 s → 0.43 s, `where=` domain 1.22 s → 0.45 s.

### Fixed

- **`fit_glm_rs` returned a zero fit as a success** when nothing could contribute — an empty `where` domain, or an all-zero weight column. The normal equations are then the zero matrix, whose SVD pseudoinverse is also zero, and `beta = 0` passed the finite check. The kernel now counts the contributing rows up front and errors when there are no more of them than parameters.

- **An aliased design matrix "fitted"**: `x` and `2 * x` returned SE 0 or NaN and an F statistic around 1e30, and k >= n came back through a pseudoinverse. A pivot-free Cholesky of the first information matrix, in the model's own column order, now names the collinear column and errors. Same "the columns that came first are kept" rule as R, but raising rather than reporting NA coefficients.

- **Non-finite inputs are rejected.** Nulls were, NaN/Inf were not, and Rust's `f64::max` returns the other operand for a NaN, so `.max(1e-12)` on the variance hid one all the way to a NaN beta. y, X and the offset are checked over the contributing rows, which leaves padded zero-weight rows alone.

- `invert_matrix` reached `thin_svd().unwrap()` — a panic, not an error — on a non-finite information matrix. It returns a `PolarsResult` now, like the solver beside it.

- `fit_glm_by` dropped a level that failed to fit, so a caller asking for every level got a short list with no way to tell which one was missing or why. It now names the failed levels and reports the first error.

## [0.16.0] — 2026-08-30

### Added

- `offset_name` on `fit_glm_rs`: a known term on the link scale, entered as `z <- (eta - offset) + (y - mu)/mu.eta` in the IRLS working response and added back wherever eta is rebuilt (R's `glm.fit`). Absent, it materialises as zeros, so the existing path is bit-identical. Carries a dedicated one-parameter IRLS for the null deviance, since the intercept-only MLE is no longer the weighted mean of y once mu varies by row.

- **`estimation::calib_sweep`**, the calibration-aware variance operator. A weighting method that pins a population quantity records what it pinned, and the sweep centres the linearized scores against that structure — R `survey`'s `svyrecvar` `postStrata` loop. Applied by the Taylor, replication, GLM and t-test paths alike.

- **Between-estimate covariance in `estimation::taylor`**, backing `svy`'s linear contrasts over coefficients of one estimation.

- `Link::Probit` and `Link::Cloglog` in the GLM kernel, with the clamps R's `make.link` applies (eta bounded at `+/-qnorm(eps)`, mu at `[eps, 1-eps]`). Backed by a normal CDF written as `erfc(-x/sqrt2)/2` — confluent series below 1, modified-Lentz continued fraction above — which agrees with R's `pnorm` to ~1e-14 relative and keeps full precision in the tails, where a coarser erf shows up directly in the fitted coefficients.

### Changed

- **BREAKING: the Taylor and replication entry points return `(frame, cov)`** instead of a bare frame. The second element is the between-estimate covariance, `None` where the estimator does not produce one. Every caller must unpack.

- **BREAKING: the Taylor, replication, GLM and t-test entry points take six `calib_*` keyword arguments** (`calib_kind`, `calib_cells`, `calib_aux`, `calib_prev_wgt`, `calib_pins_total`, `calib_new_wgt`), carrying the weight-adjustment record the sweep needs. All default to `None`, which is the uncalibrated path.

### Removed

- **BREAKING: `poststratify_factor`.** Poststratification is now one branch of the general calibration machinery; the standalone factor entry point has no caller.

## [0.15.0] — 2026-08-26

### Added

- **`create_poisson_bootstrap_wgts`** ([#131](https://github.com/samplics-org/svy/pull/131)). The Beaumont–Patak generalized bootstrap kernel, backing `svy`'s `create_bs_wgts(kind="poisson")`. Takes a weight vector, `n_reps` and an optional `seed`, and returns the replicate matrix together with its per-replicate coefficient. It needs no stratum or PSU: the draws are independent per unit, which is the point — it exists for public-use files where those identifiers are suppressed.

  The kernel builds one flat column-major buffer and calibrates through a `k x B` scratch table, so peak memory is the single output allocation rather than the three matrices the obvious NumPy or polars route holds. 113,603 x 1,000 runs in 0.066 s at 1.06 GiB peak, against 1.70 s and 2.88 GiB for the naive path.

  Weights below 1 raise rather than producing `NaN` from `sqrt((w-1)/w)`.

- **Unit tests for the coefficient rules** in `estimation/replication.rs`: that the variance is independent of the method label, that non-uniform coefficients are honoured, that bootstrap gives `1/B` and jackknife `(B-1)/B`, that BRR collapses to `1/B` at `fay_coef = 0`, and that the Fay coefficient affects nothing but BRR.

### Changed

- **BREAKING: the replication estimation entry points take `rep_coefs` instead of `method`, `fay_coef` and `rscales`** ([#131](https://github.com/samplics-org/svy/pull/131)). Every one of `replicate_mean`, `replicate_total`, `replicate_assoc`, `replicate_ratio`, `replicate_prop`, `replicate_quantile` and `replicate_median` changed signature:

  ```
  before  (..., rep_weight_cols, method, fay_coef=0.0, rscales=None, center="rep_mean", ...)
  after   (..., rep_weight_cols, rep_coefs, center="rep_mean", ...)
  ```

  Three parameters collapse into one required vector. The kernel no longer derives coefficients from a method label — it consumes the coefficients it is given, so a scheme whose scale differs needs no change here. Deriving them is now the caller's job, which is where the design information lives. `RepMethod` and `replicate_coefficients` remain in the crate for the weighting side.

  This is why `svy` must pin `svy-rs>=0.15.0`: a 0.14.0 extension does not have the new signatures, and the mismatch surfaces as a bare failure rather than an import error.

### Removed

- **`parse_rep_method`**, the method-label parser behind the old signatures, and the `domain` parameter on the Rust entry point together with the now-unused `_domain_codes` helper.

## [0.14.0] — 2026-08-10

### Added

- **Association kernels: design-based covariance and Pearson correlation** ([#124](https://github.com/samplics-org/svy/pull/124)). Both are smooth functions of the same six weighted totals, so they share one moment routine and differ only in the final combination and the linearization handed to the variance machinery. Exposed as `taylor_assoc` and `replicate_assoc`, which take column pairs rather than a single response.

  The linearization is the load-bearing part. For the covariance the terms from estimating the means cancel identically, leaving `a*b - m_yx` — which is why R's `svymean(a*b*n/(n-1))` shortcut is exactly the delta method rather than an approximation. For the correlation they do not cancel, because the standard deviations are themselves estimated, so the score carries `-(rho/2)(yt² + xt²)`. Feeding a covariance-style score to a correlation would silently understate its variance.

  Moments accumulate in two passes rather than from raw sums of squares: the one-pass form cancels catastrophically when the mean is large relative to the spread, and the second pass is free on the Taylor path since scores cannot be formed until rho and the means are known.

  Two optimizations, both benchmarked. Replication precomputes the weight-independent products once, turning each replicate into six dot products — 12.8x faster at n=100k with 200 replicates. An all-pairs sweep builds the whole moment matrix in one pass, cutting column traffic from O(k²) to O(k): level at k=5, ~1.5–1.8x at k=10.

- **The simple-random-sample reference for a design effect is now explicit.** `SrsRef` selects what the design variance is compared against — `WithReplacement` (`S²/n`) or `WithoutReplacement { pop_total }` (`S²/n · (1 - n/N)`) — and is threaded through every `srs_variance_*` kernel. The nine estimator entry points that report a design effect gain `deff_ref` and `deff_pop_total`; both default to the previous behaviour, so no reported number changes. `taylor_quantile`/`taylor_median` are untouched, having no design effect to report.

  The finite-population correction is the only scale-dependent term in the whole calculation — the design variance and the population variance are both invariant to the weight scale. So once weights stop being reciprocals of selection probabilities, only that factor moves: halving them shifted a design effect by 0.94%, exactly the FPC ratio. `WithReplacement` omits it and is therefore scale-free.

  A degenerate correction is reported as NaN rather than as an error. The kernels compute the reference on every call, including calls that never asked for a design effect, so failing there would break estimation for anyone whose weights merely sum to about `n` — unit weights being the obvious case. `svy` diagnoses it where the request is known.

  The guard uses a tolerance rather than a sign test: weights normalized to sum to `n` land within ~1e-12 of it on either side, and a hair above zero yields an FPC near 1e-16 and a design effect of ~1e16. A genuine near-census design bottoms out around 1e-6, well clear of the threshold.

  Validated against R survey 4.5 across five design shapes — stratified SRS, one-stage cluster, stratified plus cluster, each with and without a design fpc, plus domain variants — crossed with both references: 16 golden values, all reproduced. The design's own fpc and the reference's are independent, and a test asserts that directly rather than by coincidence of values.

## [0.13.0] — 2026-08-05

### Fixed

- **The Woodruff score is centered on its own weighted mean.** The linearization used `(w_i / sum_w) * (I(y_i > q) - (1 - p))`, centering the residual on the *nominal* target rather than on the mean it actually realizes. `u_bar` is zero only when `F(q)` lands exactly on `p`, which discreteness prevents — on a 5000-record fixture it sits near -4e-5, and omitting it moved the probability-scale SE by ~2e-4 relative. R reaches the centered form by computing the variance as `svymean(U, design)`. The `Higher`/`Lower` rules were unaffected in their output, because the CDF inversion snaps to an order statistic and absorbs the wobble, so medians and default-`q_method` quantiles do not move; `Linear`, `Middle` and `Nearest` interpolate continuously and did drift — up to 4e-4 relative on the confidence limits. All rules now agree with R to floating-point noise.

### Changed

- **polars 0.52 → 0.55.1, and the three crates version-locked to it** ([#109](https://github.com/samplics-org/svy/issues/109)). `pyo3-polars` pins polars, and `pyo3` pins `pyo3-polars`, and `numpy` pins `pyo3`, so the polars bump is really a four-crate move: `pyo3-polars` 0.25 → 0.28, `pyo3` 0.26 → 0.29.1, `numpy` 0.26 → 0.29. `criterion` 0.5 → 0.8.2 rides along as a dev-dependency.

  Three API changes carried the migration. `IntoIterator for &ChunkedArray<T>` is gone, so 50 call sites move from `.into_iter()` to `.iter()` — both yield `Option<T>`, so the iteration is unchanged. `DataFrame::as_single_chunk_par` is renamed `rechunk_mut_par` (same parallel rechunk, same doc contract). `DataFrame::with_column` takes a `Column` rather than a `Series`.

  **Results are numerically inert.** Estimates, standard errors and confidence limits are bit-for-bit identical to the polars 0.52 build, and the quantile path still agrees bit-for-bit with R's `oldsvyquantile` across p = 0.01 to 0.99. 80 Rust and 2844 Python tests pass, including the suite's R and Stata reference comparisons.

- **`ndarray` stays at 0.16 and is no longer safe to bump on its own.** `numpy` requires `>= 0.15, <=0.17`, which cargo reads as ≤ 0.17.0, so bumping to 0.17 resolves 0.17.x for this crate while numpy keeps its own 0.16 — two `ArrayBase` types in one graph, and every ndarray-typed call stops typechecking. It moves only when numpy's range moves.

### Security

- **`pyo3` 0.26 → 0.29.1** closes the bump deferred on 2026-07-22, when it was blocked on `pyo3-polars` not yet supporting a current pyo3. `svy-io` moved to 0.29 at the time ([#66](https://github.com/samplics-org/svy/pull/66)); both native crates are now on the same major.

### Added

- **`rust-version = "1.91"`.** polars calls `i64::strict_abs` (`strict_overflow_ops`, stable since 1.91) and declares no `rust-version` itself, so on an older toolchain the build failed with a raw `E0658` inside `polars-core` instead of an MSRV error. CI is unaffected — it floats on stable.

- **The Woodruff kernels take a probability instead of assuming 0.5.** `scores_median` hardcoded `let _p = 0.5` and its indicator `I(y > q) - 0.5`; the generalized `scores_quantile` uses `I(y > q) - (1 - p)`, which reduces to the old expression at `p = 0.5`. `weighted_quantile_domain`, `scores_quantile_domain` and the replication kernels (`weighted_quantiles_vec`, `matrix_quantile_estimates`, `matrix_quantile_by_domain`) are generalized the same way. The median entry points remain, delegating with `probs = [0.5]` and dropping the probability column, so their result schema is unchanged.

- **`quantiles_woodruff` evaluates many probabilities in one pass.** Quantiles are sort-bound, so the sort behind the weighted CDF and the design indexing are done once and only the score vector and its variance are per-probability. New `taylor_quantile`, `taylor_quantile_multi` and `replicate_quantile` entry points return one row per probability in a `prob` column.

- **`weighted_quantile_at`** exposes the interpolation rule to Python over a pre-sorted variable and its CDF, so `svy` can invert the CDF for confidence limits using the same rule as the point estimate rather than reimplementing it. One implementation, no drift.

## [0.12.1] — 2026-08-04

### Changed

- **A Taylor estimate indexes its design once instead of twice.** `degrees_of_freedom` re-derived the stratum codes and nested (stratum, PSU) codes that `build_taylor_design` had just built, from the same columns via the same calls — two full densification passes over the design columns per estimate. At 1M rows over 2000 PSUs that was 11.3 ms on top of the design build's 11.0 ms, i.e. **63% of a 35 ms kernel spent indexing the same two columns twice.** A new `degrees_of_freedom_from_design` takes the df off the design's own code vectors; because those codes come from identical calls on identical inputs, the df is bit-identical by construction rather than merely equivalent. Applied to the ungrouped and batched mean, total, ratio and proportion kernels. The median kernels still double-index — their design is built inside the Woodruff variance and is not available to reuse — but they are sort-bound, so the share is smaller.

- **The ungrouped kernels overlap their two independent halves.** Indexing the design reads none of the response columns, and the point estimate, scores and SRS variance read none of the design columns; likewise the variance and the df both read the finished design but neither feeds the other. Both pairs now run under `rayon::join`, and the ungrouped entry points release the GIL (`Python::detach`) so the second half can actually be picked up — previously only the by-group and batched paths did, and `taylor_mean`'s ungrouped branch held the interpreter lock through the whole call. Each half is internally unchanged and still accumulates in row order.

- **`scores_mean_arr` skips a score-vector round-trip.** `taylor_variance` immediately converted the `Float64Chunked` from `scores_mean` back into a `Vec<f64>`, so the chunked array was two 8 MB copies at 1M rows that existed only to be undone. Callers that need the array take it directly; null positions still map to `0.0` exactly as before.

**Results are numerically inert.** Estimates, standard errors, variances and degrees of freedom are bit-for-bit identical to 0.12.0 across stratified/clustered, stratified-only, PSU-only and unstratified designs, with and without `where=` zero weights, and identical at 1, 2 and 10 rayon threads — the thread-count invariance the parallelism policy in `estimation/mod.rs` requires.

## [0.12.0] — 2026-07-24

### Fixed

- **A by-group's degrees of freedom are counted on that group's own PSUs and strata.** The five grouped Taylor kernels (mean, total, ratio, prop, median) computed one frame-level df and broadcast it to every row — `vec![df_val; n_groups]` — so the per-group `domain_mask` that drives the estimate and the scores never reached the df. A `where=` domain was unaffected, because a filter arrives as zero weights and `degrees_of_freedom` already masks on those; the two paths therefore disagreed for the same subpopulation. On a 4×4×5 design (full df 12), `by="dom"` reported 12 for both groups where R's `degf(subset(...))` gives 7 and 3, and `by="stratum"` inside a domain reported 7 for all four cells against R's 1, 3, 3, 0. The error ran one way — a cell inherited the df of a larger population — so **every grouped confidence interval was too narrow**, by 22% on the smallest domain of a realistic fixture. `degrees_of_freedom` gains a `degrees_of_freedom_in_domain` variant taking an optional membership mask; the existing signature delegates to it with `None`, so there is still one implementation of the rule.
- **Zero-weight rows no longer inflate `n` in the domain SRS variance.** `srs_variance_mean_domain`, `srs_variance_total_domain` and `srs_variance_ratio_domain` counted every in-domain row when building `n`, including rows carrying zero weight. Under `drop_nulls` a missing-`y` row is kept and zero-weighted rather than dropped, so those rows understated the SRS variance and inflated `deff` by exactly the row-count ratio (293/290, 187/185, 291/286 on the synthetic education fixture) while groups with no dropped rows were exact. The ungrouped `srs_variance_mean` already excluded them and its comment asserted the `_domain` variants did the same.

## [0.11.0] — 2026-07-23

### Changed

- **Bounded RNG draws are exactly uniform.** `next_index` used `next_u64() % n`, which selects values below `2^64 mod n` slightly more often. Replaced with Lemire's nearly-divisionless rejection sampling. Affects SRS draws, Fisher–Yates shuffles, bootstrap PSU resampling, and BRR random ordering — **the sampled units for a given seed change with this release.**

### Fixed

- **GLM sandwich scores use the direct estimating function.** PSU score contributions were `w · working_resid` with an epsilon-guarded working-residual denominator that biased the score wherever `dmu/deta` was small (~1e-7 relative error in Taylor SEs). Scores are now `w · (y − mu) · (dmu/deta) / V(mu)`, so GLM SEs agree with a first-principles sandwich and R `svyglm` to ~1e-10.
- **Successive-difference replicate (SDR) weights follow the Fay–Train construction.** Factors were composed multiplicatively per adjacent pair (a spurious ±½ cross-term) with Hadamard rows assigned from the all-ones row (zero between-replicate variance). Units now receive the single additive factor `1 + 2^{−3/2}(h[row(k),r] − h[row(k+1),r])` with rows cycled over `1..R-1`; mean replicate weights preserve the full-sample weights exactly and the SDR variance of a total reproduces the successive-difference identity to 1e-10.
- **GLM design gaps.** Family-specific unit deviance (McCullagh–Nelder) replaces the weighted-SSE-for-every-family deviance; per-stratum FPC `(1 − f_h)` factors multiply the sandwich meat; the model-based `(X'WX)⁻¹` covariance is returned alongside the sandwich for Rao–Scott/dAIC design effects; degenerate fits return a typed error instead of panicking through the SVD unwrap, and `fit_glm_by` drops failed levels instead of failing the whole call; `n_obs` counts positive-weight rows.
- **True Sampford rejective PPS sampling.** `pps_rs` drew the remaining `n − 1` units without replacement (making the acceptance check vacuous) and silently fell back to equal-probability sampling after 1000 attempts, so the claimed `π_i = n·p_i` never held. It now implements Sampford's procedure — first draw with `p_i`, the rest with replacement with `λ_i ∝ p_i/(1 − n·p_i)`, rejecting the whole sample on any duplicate; `n·p < 1` violations and degenerate acceptance are errors, not silent design changes.
- **With-replacement and Murphy boundary semantics.** The take-all shortcut no longer applies to with-replacement sampling (`wr` performs exactly `n` draws, repeats allowed, instead of returning each unit once with `π = 1`); `murphy` errors for any `n ≠ 2` instead of silently answering 2. All kernel-side PPS validation errors now translate to typed svy errors.
- **Stratified jackknife variance, df, and centering.** Replicate coefficients were a global `(R − 1)/R` for every jackknife; stratified JKn now uses per-replicate `(n_h − 1)/n_h` and paired JK2 uses `1.0` (the replicate estimation API accepts optional per-replicate `rscales`, and `create_jkn`/`jk2_weights` return them). `variance_from_replicates` uses the direct `svrVar` formula, honoring `variance_center` (R's `mse=TRUE`) instead of a pseudo-value path that ignored it and degenerated for coefficients ≥ 1. `create_jkn_weights` df is `#PSUs − #strata` (was total PSUs), matching R's `degf`.
- **Balanced BRR.** Strata were assigned to Hadamard rows starting at row 0 — the all-ones row — so one PSU per stratum carried zero weight in every replicate and vanished from variance estimation. Strata now map to rows `1..order-1` of a Hadamard matrix of order `> n_strata`; requesting `n_reps` beyond the Hadamard order errors instead of duplicating replicate columns, and `brr_hadamard_size()` is exposed for pre-validation.
- **Raking bounds are enforced on both exit paths.** `max_iter` exhaustion previously returned weights that violated the documented bounds.
- **Sorted control order in `normalize_by_group`,** matching `poststratify`'s (and the documented) convention instead of first-appearance order.
- **`deff` excludes zero-weight rows from the SRS baseline.** The plain `srs_variance_mean/total/ratio` kernels counted out-of-domain zero-weight rows in `n`, inflating the baseline sample size and understating `deff` for domain estimation; they now filter `w > 0` (full-sample results are bit-identical).

### Removed

- Dead `estimation/api.rs` (never declared in `mod.rs`; a stale copy of the regression GLM wrapper) and the non-compiling `parse_benchmarks` bench.

### Build

- Bump `rand` to 0.9.5.
- Batch Rust security updates: `rustls-webpki` → 0.103.13, `quinn-proto` → 0.11.16, `bytes` → 1.12.1, `rand` (0.8.x) → 0.8.7.

## [0.10.0] — 2026-07-12

### Added

- **Batched multi-variable estimation kernels.** `mean`, `total`, `ratio`, `prop`, and `median` accept multiple variables and share a single design build, running them in parallel for ungrouped Taylor estimation. Backs `svy`'s list-input estimation API.

### Fixed

- **Deterministic Taylor variance.** Per-stratum PSU contributions were summed in the iteration order of a standard `HashSet`, making the last digits of a standard error vary run-to-run. PSUs are now summed in a canonical (sorted) order, so results are bit-reproducible.

### Performance

- **Phase C–E estimation and replicate-weight optimizations:** dtype-polymorphic design indexing with cached integer codes; the design is indexed once per by-group/level loop; replicate mean/total/ratio/proportion kernels accumulate without materializing the replicate matrix; cache-blocked parallel replicate-weight matrix build; fused mean/total/ratio domain kernels; by-group Taylor and by-domain GLM parallelized with the GIL released; Taylor kernel fast paths (~2× at 1M rows).

### Build

- Bump `ethnum` 1.5.2 → 1.5.3 for newer Rust toolchains.

## [0.9.0] — 2026-05-19

Baseline for this changelog. For earlier history, see the [Git tags](https://github.com/samplics-org/svy/tags).

[Unreleased]: https://github.com/samplics-org/svy/compare/svy-rs-v0.23.0...HEAD
[0.23.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.23.0
[0.22.1]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.22.1
[0.22.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.22.0
[0.21.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.21.0
[0.20.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.20.0
[0.19.1]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.19.1
[0.19.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.19.0
[0.18.1]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.18.1
[0.18.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.18.0
[0.17.1]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.17.1
[0.17.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.17.0
[0.16.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.16.0
[0.15.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.15.0
[0.14.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.14.0
[0.13.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.13.0
[0.12.1]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.12.1
[0.12.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.12.0
[0.11.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.11.0
[0.10.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.10.0
[0.9.0]: https://github.com/samplics-org/svy/releases/tag/svy-rs-v0.9.0
