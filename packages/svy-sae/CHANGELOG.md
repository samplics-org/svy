# Changelog

All notable changes to **svy-sae** (small area estimation) are documented in this
file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
`svy-sae` adheres to [Semantic Versioning](https://semver.org/). Entries are
written for readers — *what changed and why it matters* — not raw commit logs.
Add each change under `[Unreleased]` in the same PR that makes it; on release,
rename `[Unreleased]` to the new version + date and open a fresh `[Unreleased]`.

> **Pre-1.0:** svy-sae is under active development. Minor versions may include
> breaking changes until 1.0.0.

## [Unreleased]

## [0.10.0] — 2026-12-28

### Added

- **svy-sae ships an agent skill.** It guides coding agents, matching the installed
  version: how to choose between the area-level and unit-level models, prepare the
  direct estimates and their variances, get the estimates out and check a fit, with
  the names agents often get wrong. `svy-skills`, svy's command, installs it next to
  svy's own; run it again in projects where svy's skill is already installed.
- **`UnitLevel.stepwise()` chooses the covariates of `eblup` and `ebp`**, as
  `AreaLevel.stepwise()` does for `fh`. It compares maximum likelihood fits by AIC, BIC
  or KIC, with the number of sampled units in the BIC, and needs neither the census nor
  a simulation. Call `.eblup(...)` or `.ebp(...)` on the result to fit the selected
  model. `transformation="log"` and `"boxcox"` are for `ebp`; Box–Cox needs a fixed
  `boxcox_param`, so that the likelihoods can be compared.
- **`show_matrix()` on the proximity types of `SAR`.** It returns a slice of W, the
  matrix the fit uses, as a data frame: the first five areas, the ones given in `areas=`,
  or all of them with `n=None`. The full rows sum to one. `PairsProx` already holds its
  pairs; the other types find them in the data, as in
  `NearestProx(x="lon", y="lat", k=4).show_matrix(districts, area="district")`.
  Printing a `PairsProx` now gives the number of areas, pairs and neighbours per area
  instead of the table of pairs.
- **`method="ml"` in `ebp`, as in `eblup`.** The variance components, the Box–Cox λ and
  the bootstrap refits then all use maximum likelihood, so `compare` can give the AIC and
  BIC of models with different covariates; with Box–Cox, give them the same
  `boxcox_param`. REML remains the default. Fits match R's `nlme`.
- **`Indicator.Custom(fn, label=[...])` for `ebp`: functions that return several
  values.** A function can return a tuple of arrays, such as the 10th and 90th
  percentiles, and each one gets its own name, estimates and MSE. What the values have in
  common is computed once. It also names a function that returns one value, such as a
  lambda; functions can still be passed on their own.
- **`predictor=` and `unit_id=` on `eblup`, as on `ebp`.** `predictor="eb"` keeps
  the observed outcomes of the sampled units and predicts only the rest, as R's
  `sae::eblupBHF` does; the analytical and bootstrap MSE follow. The default
  `"ceb"` is unchanged. The two differ by the order of the sampling fraction.
- **`weights=` on `eblup`: the pseudo-EBLUP of You and Rao (2002)**, which guards
  against informative sampling, as in `ebp`. The variance components stay
  unweighted. When the weights add up to each area's size, the default estimates add
  up to a survey regression total. The analytical MSE includes two covariances the
  2002 formula leaves out, zero with equal weights, and the bias of the variance
  estimates under `method="ml"`; the bootstrap MSE works too. Estimates match the
  model fitted by R's `emdi`.
- **Analytical MSE for arcsin and logit in `fh`**, so `transformation="arcsin"` and
  `"logit"` work with the default `mse="analytical"`. It is second-order, as the
  Prasad–Rao MSE is without a transformation, for the default `"bc"`
  back-transformation: closed form for arcsin, numerical integration for logit. In
  simulation with 100 areas it averages within 0.5% of the true MSE.
- **The log's analytical MSE takes REML and areas without a direct estimate.** It
  needed `method="ml"` and sampled areas only, so `transformation="log"` raised with
  the defaults.
- **A warning names the areas where these MSEs are unreliable**: the area variance is
  within a standard error of zero, or the correction for estimating the model is over
  a quarter of the MSE. An estimate that would be zero or negative is replaced by the
  one without that correction. `mse="bootstrap"` is the alternative.
- **`eblup` and `ebp` warn when bootstrap refits do not converge**, with their count, as
  `fh` does.
- **A warning when a bootstrap MSE is likely too small** because the area variance is
  estimated at zero, in `fh`, `eblup` and `ebp`. The bootstrap then simulates areas
  without effects: in simulation with 15 to 40 areas it gave 20% to 40% of the true MSE
  of `eblup`. The hint names `mse="analytical"` where that is closer. With
  `random=SAR(...)`, a correlation estimated at its limit warns as well. The MSE itself
  is unchanged.
- **`fh` gives a bootstrap MSE for `LogTransform(backtransform="crude")`**, which had
  only the analytical one. Crude estimates can now be benchmarked too, since that
  needs the bootstrap. With `random=SAR(...)` the analytical MSE remains the only one.
- **`mse="double_bootstrap"` in `fh`, with `random=SAR(...)` too.** The bootstrap MSE
  is biased because it simulates from estimated parameters. This option bootstraps each
  replicate once more to estimate that bias, and corrects for it. In simulation with 20
  areas and an area variance half the median sampling variance, the average MSE of
  sampled areas went from 10.5% to 4.8% below the true one; with SAR effects and 25
  areas, from about 17% to 8% below. Under the log, areas without a direct estimate went
  from 11% above to 3% below, but sampled areas stayed 4% to 5% below. It refits twice as
  often, and the MSE of one data set varies a little more. When the area variance is
  estimated at zero the correction is left out, and the warning says so.
- **`mse="double_bootstrap"` in `eblup` and `ebp`**, which now takes `mse=`; its default is
  still `"bootstrap"`. In simulation with 15 areas and an intra-area correlation of 0.1,
  the average MSE went from 10% to 3% below the true one for `eblup` (2 to 6 units per
  area), and from 11% to 5% below for the headcount of `ebp` (8 units per area). With a
  correlation of 0.02 the bootstrap MSE of that `eblup` was already 22% too high, and the
  correction made it 27%. Use `n_reps` near 1000 with it: at 100, the default of `ebp`, the
  Monte Carlo error of an area's MSE is 16% to 20%. Under Box–Cox, one replicate can
  dominate either bootstrap of an unbounded indicator such as the mean. That indicator
  then keeps the MSE of `"bootstrap"`, with a warning.
- **`random=Dynamic()` in `fh`: the dynamic panel model, random walk included
  (experimental).** The area effect is multiplied by ρ each period and the time
  effect starts at zero, so ρ has no bound, while `AR1()` (Rao–Yu) needs it below 1.
  `Dynamic(rho=1)` fixes it: a constant area effect plus a random walk. On such data
  `AR1()` tends to put the area variance at zero. Panels that grow explosively, ρ well
  above 1 over many periods, are fitted too. Two periods are enough. As with
  `AR1()`, only the analytical MSE is available, without transformations or
  benchmarking. Estimates match R's `sae2::eblupDyn`; with ρ fixed the MSE is about
  1% lower, since `sae2` still counts ρ as estimated.
- **A warning when `random=Dynamic()` estimates ρ clearly above 1**, its 95% interval
  included: differences between areas then grow each period. Growth in proportion to
  the level gives this too, and fitting `log(y)` removes it. The estimates and their
  MSE are unchanged.

### Changed

- **BREAKING: the poverty line of `ebp` belongs to its indicators.** `threshold=` is
  gone: pass `indicators=Indicator.FGT(line=1500)`, which gives the headcount, the gap
  and the severity. `alpha=` selects among them (0, 1 and 2) or gives another
  Foster-Greer-Thorbecke measure, and `label=` names each one in the results, so a fit
  can use several lines. Indicators that need no line, such as the mean or the Gini, no
  longer ask for one. The line is still a number or a function of the sampled outcomes.
  Without labels the results keep the names of the indicators, and the same line and
  seed give the same numbers. Also:
  - `indicators=` is required: its default, the headcount and the gap, needs a line;
  - functions passed as indicators take `(y, mask, n)`, without the threshold;
  - two indicators with the same name raise. One used to overwrite the other;
  - `warmup` has no `threshold=` either.
- **BREAKING: `to_polars("components")` is now `to_polars("variance_components")`**, after
  the attribute of the results it exports; the old name did not say which components. A
  wrong table name raises an error that suggests the closest one.
- **BREAKING: `stepwise()` returns a `Stepwise`, which replaces `Selection` and keeps
  every model evaluated.** `.fh(...)` on it fits the selected model with the arguments
  already given to `stepwise()`, so only new ones such as `mse=` are needed.
  `.fh(model="m2")` fits another model by its id, and `.fh(top=3)` the best three, which
  `compare()` labels by id. `best()` and `top()` rank the models by any of the three
  criteria without refitting them. The covariates selected are the same, and `terms`,
  `value`, `criterion`, `start` and `n_areas` are still there. To update:
  - `to_polars()` has one row per model evaluated, not per step, with its id, terms, AIC,
    BIC, KIC and area variance; `step` is null for the models outside the search path;
  - the items of `path` have `aic`, `bic` and `kic` in place of `criterion`.
- **BREAKING: `Benchmark` has new argument names and reads its columns from the data of
  the fit.** The population sizes and the groups come from `pop_data`, or from the data
  given to `AreaLevel`, and no longer need a frame of their own. `targets` can also be a
  `{group: target}` dictionary, and `method` defaults to `"ratio"`. The benchmarked
  estimates and their MSEs are the same. To update:
  - `size` is now `pop_size`, `group` is `by`, `target` is `value` and `direct_weight` is
    `est_size`;
  - `sizes` is now `data`, needed only when the columns are in another frame. `area` goes
    with it, and only when its area column has another name than in the fit;
  - `value` can be left out when `targets` has two columns, and has no default otherwise;
  - `est_size` can be missing for areas without a direct estimate, where it had to be 0;
  - `method="raking"` is now `"difference"`: it adds to the estimates, while raking in
    `svy` multiplies the weights;
  - `diagnostics.calibration()` takes the same names, with `data` and `area` required.
- **svy-sae needs svy 2026.2 or later.**

### Fixed

- **`PairsProx` names its two key columns and their types when they cannot match**, such
  as numbers in one and text in the other. It raised a Polars error, "cannot compare
  string with numeric type", that named neither column.
- **`ebp` warns when an indicator produces `NaN` or infinite estimates or bootstrap
  MSEs**, naming the indicator and the affected areas. One simulated draw at or below
  zero (such as a Box–Cox draw past the pole) or an unmasked padded entry could turn an
  area's estimate or MSE into `NaN` silently.
- **Custom indicators in `ebp` fail early with a clear `UsageError` when they cannot be
  compiled with JAX**, or have the wrong signature or return shape. NumPy calls such as
  `np.nanquantile()`, boolean indexing such as `y[mask > 0]`, Python branches on traced
  values, wrong argument counts, and non-`(n_areas,)` outputs now name the indicator and
  point to `jax.numpy` and `jnp.where` before the model is fitted.
- **`ebp` raises when `pop_data` has one row for every area**, the area means `eblup`
  takes with `pop_size=`. Each area was simulated as a population of one unit, so its
  Gini was 0 and its other indicators wrong. A census where only some areas have one
  unit still runs. `predictor="eb"` without `unit_id` warns instead, as one unit per
  area may be all that is out of the sample.
- **An unknown name in `indicators` raises, listing the valid ones.** `ebp` left it out
  of the results with only a log message.
- **`eblup` takes a category with unit-level `pop_data`.** `x=[svy.Cat("region")]` raised
  "unable to find column", or used any column of `pop_data` named like an indicator, such
  as `region_north`, whatever it held. The category is now expanded in the population as in
  the sample. Area means still give it as the shares of its levels, in columns so named.
- **`eblup` and `ebp` raise when `pop_data` has a category that no sampled unit has.** `ebp`
  silently predicted it as the reference category; `fh` already raised.
- **A reference level that is not in the data raises.** `svy.Cat("region", ref="nroth")`
  silently used the first level instead, so every coefficient of `region` was relative to
  another category than the one asked for. `fh`, `stepwise`, `influence`, `eblup` and `ebp`
  now raise as `svy`'s regressions do, naming the levels observed. Predictions were not
  affected.
- **`svy.Ord` covariates are categories, as in `svy`'s regressions.** A numeric `Ord`
  was fitted as a single slope, without a warning, and a text or Enum one raised an
  unrelated error. It now gives the indicators of `Cat`, with the lowest level as the
  reference, in `fh`, `stepwise`, `influence`, `eblup` and `ebp`. Estimates from a model
  with a numeric `Ord` of three or more levels change.
- **`svy.Cat` on an Enum column without `ref` uses the first declared level as the
  reference**, as in `svy`'s regressions, not the first in alphabetical order. The
  coefficients change; the predictions do not.
- **`ebp(n_reps=0)` reports its MSE, CV and interval as missing.** With the bootstrap
  skipped, every area and indicator had an MSE and CV of 0 and an interval equal to the
  estimate, as if it had no error. `mse`, `cv`, `lci` and `uci` are now `None` in
  `prediction` and null in `to_polars("predictions")` and `compare(by="area")`;
  `compare()` gives null for `mean_cv`, `max_cv` and `n_cv_above`. Code that does
  arithmetic on these fields after `n_reps=0` needs to handle `None`. Estimates are
  unchanged.
- **CVs of negative and zero estimates are right.** `eblup` and `ebp` gave a CV of 0,
  as if the estimate had no error, to every estimate at or below zero, and `compare()`
  averaged those zeros into `mean_cv`. A negative estimate now has a negative CV, as in
  `fh`. An estimate of exactly 0, such as a poverty headcount, has no CV: `cv` is `None`
  in `prediction` and null in `to_polars("predictions")`, in `fh` too, and `compare()`
  leaves it out of `mean_cv`, `max_cv` and `n_cv_above`.
- **The CV findings and plots of `fh` handle negative and zero estimates.**
  `SAE_HIGH_CV` and `SAE_NO_CV_GAIN` never named an area with a negative estimate, and
  `findings()` and `compare()` raised a `TypeError` when a sampled area was estimated at
  exactly 0. `plots.cv` and `plots.compare` now draw absolute CVs, as the direct CVs are.
- **Results decoded from JSON give their tables again.** For every fit,
  `to_polars("predictions")`, `"diagnostics"`, `"units"` and `"neighbors"`, and
  `compare(by="area")`, raised after decoding, because the type of the area ids came back
  as text. Files written by earlier releases work too.
- **A weighted `ebp` fit can be decoded from JSON.** Its coefficients have no standard
  errors, and the NaN that stood for them could not be read back. `se`, `t_score`,
  `p_value`, `lci` and `uci` are now `None` in `fixed_effects` and null in
  `to_polars("fixed")`, so `np.isnan(f.se)` becomes `f.se is None`. Estimates are
  unchanged.
- **The MSE of `ebp` under `transformation="boxcox"` includes the uncertainty in lambda**:
  each bootstrap replicate re-estimates it, where it was taken as known. The MSE of bounded
  indicators usually rises by up to 4%, more with few small areas (15% for a poverty gap
  with 15 areas of 5 units). For the mean, which is unstable under Box-Cox, it can now be
  many times too big when lambda is near 0 or below: prefer `transformation="log"`. A new
  warning says so when a single replicate makes up more than a quarter of the MSE. With
  `boxcox_param` given, lambda is known and nothing changes.
- **The bootstrap MSE of `eblup` and `ebp` was far too big when nearly all the variation
  is between small areas**: the refits stopped far from the maximum of the likelihood. With
  100 areas of 2 units and an intra-area correlation of 0.95, it was about 50 times the
  analytical MSE; the two now agree. Covariates that explain 99% of the variance or more
  could also put it off by up to 14% when the area effects are weak. Elsewhere it moves by
  a fraction of a percent, less than its Monte Carlo error.
- **`eblup`'s analytical MSE targets the finite population mean when area sizes
  are known**, as its bootstrap and R's `pbmseBHF` do. It ignored the units' own
  errors and the share of them in the sample, an error of the order of the
  sampling fraction: under 0.5% on cornsoybean, but 54% too high on average at
  sampling fractions of 18% to 62%. Without sizes it still targets the area mean.
- **The bootstrap MSE of `eblup` with `method="ml"` refits by ML.** It refitted each
  replicate by REML, which made the MSE slightly too low: it rises by 2% on average for
  corn and for soybeans over the 12 counties of cornsoybean. REML fits, the default, and
  all estimates are unchanged.
- **`eblup`'s analytical MSE with `method="ml"` corrects for the bias of the ML
  variance estimates**, as `fh` does. It was too low: it rises by 10% on average for
  corn and 7% for soybeans over the 12 counties of cornsoybean. REML fits, the
  default, and all estimates are unchanged.
- **`fh` with `random=SAR(...)` no longer fails at random when ρ is estimated at its limit
  of 1.** Rounding errors in the REML likelihood grew without bound there, so the same data
  could fit on one computer and raise "Optimization failed" on another: with 20 areas on a
  ring, changing `y` in its last digits made 73 of 400 fits fail, and put σ²ᵤ off by up to
  1% in the others. They now all converge to the same estimates. Some bootstrap refits
  failed for the same reason and now converge too. The standard error of ρ is now always
  `None` at the limit, where it has no meaning; so is that of σ²ᵤ when the fit stops at
  its lower bound, a variance of practically zero. Estimates away from the limits do not
  change beyond the optimizer's tolerance.
- **`fh`'s analytical MSE with `random=SAR(...)` no longer diverges when σ²ᵤ or ρ is
  estimated near its limit.** That MSE is the default, and there it came out in the
  thousands or negative, without a warning. A simpler one (Kackar–Harville) now takes
  over, with a warning: in simulation with 16 to 49 areas it averaged 0.3 to 1.6 times
  the true MSE, and was never negative. It applies when σ²ᵤ is below 0.1% of the median
  sampling variance, the standard error of ρ is above 1, |ρ| is above 0.99 (0.95 with
  `method="ml"`), or the usual MSE is not positive. Estimates from
  `LogTransform(backtransform="crude")`, which use the MSE, are fixed with it. Other
  fits are unchanged.
- **`fh`'s bootstrap MSE is right for out-of-sample areas.** Their simulated true
  values reused the random numbers of the sampled areas' sampling errors, so the
  MSE came out too low or too high depending on the covariates: from 9% too low to
  15% too high over ten districts left out of emdi's eusilcA example, and further
  off with fewer sampled areas. MSEs of sampled areas do not change for a given
  seed, nor do any estimates.
- **`fh`'s MSE with `random=AR1()` or `Dynamic()` and `method="ml"` corrects for the
  bias of the ML variance estimates**, as it already did without time effects. It
  rises by about 1% with 40 to 60 areas, and by 4% on average on the 11 areas and 3
  periods of R's `spacetime` data. R's `sae2` leaves the term out. REML fits and
  all estimates are unchanged.
- **The bootstrap MSE of `ebp` no longer needs more memory for more replicates.**
  Replicates ran together, and the memory that each needs for its `n_mc` draws was
  undercounted. With 50 areas of 400 units, `n_mc=200` and 100 replicates, the peak falls
  from 13.6 GB to about 1.1 GB, and on a ten-core laptop the bootstrap takes less than
  half the time. Estimates are unchanged; MSEs for a given seed change by rounding, at
  most 0.03% in the cases compared.
- **`ebp` estimates the Box–Cox λ by REML of the transform scaled by the geometric
  mean**, the criterion of the data-driven transformations literature and of R's
  `emdi::ebp`, and to a tolerance of 1e-7 instead of 1e-3. Its own criterion
  mixed an ML rescaling with REML and gave a slightly different λ: 0.6033 instead
  of 0.6047 on emdi's eusilcA example. Estimates with `boxcox_param=` given are
  unchanged.
- **`ebp`'s quintile share ratio divides the mean income of the top quintile by
  that of the bottom one.** It divided totals over groups that often differ by a
  unit, which raised the ratio by the size difference: 2.6% on average over emdi's
  eusilcA districts, and more in small areas.
- **The analytical MSE of `fh` under the log (`"bc"`, ML) no longer doubles the
  correction for the ML bias of σ²ᵤ.** It followed the final formula of Slud and
  Maiti (2006), as R's `emdi::fh` does, which drops a factor 2 that the paper's own
  derivation has. In simulation it was 10% too high with 50 areas and 3% with 200;
  it is now within 1%. On emdi's eusilcA it falls by 2% on average.

## [0.9.0] — 2026-12-11

### Added

- **`progress_bar=` on `fh`, `eblup` and `ebp`.** `progress_bar=False` turns off
  the bootstrap progress bar for one call; `TQDM_DISABLE=1` still turns it off
  everywhere.

### Changed

- **The SAR bootstrap runs its replicates on every core.** A spatial `fh` fit with
  `mse="bootstrap"` refits each replicate from five starts, one replicate at a
  time. Batches of replicates now run side by side on threads: about 3x to 6x
  faster on eight cores, with the same MSE to the last bit.
- **svy-sae needs svy 2026.1 or later,** for the GLM method `smooth_variance` now
  calls.

### Fixed

- **Unit-level diagnostics scale with the sample.** Area Cook's distances built a
  matrix of each area's sample size squared, so an `eblup` or `ebp` fit with
  thousands of sampled units in one area spent seconds and gigabytes on them. They
  now take time and memory linear in the sample; the values are unchanged.
- **`smooth_variance` no longer raises svy's `DeprecationWarning`.** It fitted its
  models through `sample.glm.fit()`, deprecated in svy 2026.1; it now calls
  `sample.glm.continuous()`. The smoothed variances are unchanged.

## [0.8.0] — 2026-12-05

### Added

- **`predictor="eb"` on `ebp`.** The EB of R's `sae::ebBHF`: sampled units keep
  their observed outcome and only the others are simulated, bootstrap MSE included.
  `pop_data` holds only out-of-sample units, or `unit_id` links the survey to the
  census so the sampled rows are dropped first. The default, `"ceb"` (census EB, as
  in emdi), is unchanged: it needs no link and suits a census from another year.
- **Bootstrap progress.** `fh`, `eblup` and `ebp` show replicates done on stderr
  once a bootstrap runs past 2 s. `TQDM_DISABLE=1` silences it.
- **Python 3.15.** Supported alongside 3.12–3.14; jax and jaxlib 0.11.1 or later,
  the first with 3.15 wheels.
- **Older scipy.** 1.15 or later is enough, down from 1.18, following SPEC 0; CI now
  tests every direct dependency at its oldest allowed version.
- **A warning when bootstrap refits do not converge.** `fh` with `mse="bootstrap"`
  names how many replicates failed; they are still averaged into the MSE.

### Changed

- Requires svy 2026 (`svy[report]>=2026.0,<2027`).
- The source is public and MIT licensed, in the svy repository under
  `packages/svy-sae`.
- **`rng=` replaces `rstate=`** on `fh`, `eblup`, `ebp` and `warmup`, per
  Scientific Python SPEC 7, as in svy. Seeded results are unchanged; `rstate=` is
  now a `TypeError`.
- EBP groups census areas into size buckets with the fewest padded cells, not
  equal counts. A census with a few large areas among many small ones simulated
  3x its units and now about 1.1x, making the point estimate and each bootstrap
  replicate up to 3x faster; estimates change only at float32 rounding.
- EBP splits its Monte Carlo draws into even batches. Filling each batch to the
  memory budget left the last one padded with draws that were simulated and
  discarded: n_mc=50 at 41 per batch ran 82 draws.
- svy-sae ships as a pure-Python wheel and sdist built with uv_build, in place of
  compiled per-platform wheels. It runs wherever JAX does.
- A spatial (SAR) bootstrap no longer pays for a full batch of 50 replicates when
  `n_reps` is smaller: `n_reps=5` on 274 areas went from 10 s to 1 s.
- The `svy-sae` command prints its version.
- `warmup` raises `UsageError` for incomplete arguments, as the estimators do, in place
  of `ValueError`.

### Fixed

- The `ebp` bootstrap refits on the whole sample. Sampled areas missing from
  `pop_data` were left out of every refit, inflating the census EB MSE: 1.5–2x when
  `pop_data` held only the five out-of-sample provinces of R's `incomedata`.
- The `eblup` bootstrap MSE refits on the whole sample. Sampled areas missing from
  `pop_data` were left out of every refit, inflating the MSE: about 8x for two
  census areas out of 40 sampled.
- **SAR fits reach the global REML maximum.** A single optimizer start stopped short in
  about 1 in 5 simulated designs, on the sigma_u -> 0 plateau or at a worse local
  maximum in rho, moving EBLUPs by up to half a sampling standard error. Fits now run
  from five starts and keep the best, so some spatial estimates change; a fit takes
  about 5x longer.
- Area-level bootstrap refits start where the point fit starts. Started from a small
  sigma_u hat, they stalled while counting as converged; on a near-boundary design the
  MSE was off by up to 37%.
- Area-level bootstrap refits use the fit's `tol` and `max_iter`, not the defaults.
- A non-converged EBP names the EBP and its remedies, not the EBLUP; area-level
  non-convergence says to raise `max_iter`, rescale the outcome or drop collinear
  covariates.

## [0.7.2] — 2026-11-10

### Changed

- Requires svy 0.37 (`svy[report]>=0.37.0,<0.38.0`); svy-sae 0.7.1 could not be
  installed alongside it.

### Fixed

- PyPI and README links no longer point to the private repository; issues go to
  [samplics-org/svy](https://github.com/samplics-org/svy/issues).

## [0.7.1] — 2026-11-07

### Added

- **`n_predicted` in `compare()`.** The number of areas each fit predicts, which
  `mean_cv`, `max_cv` and `n_cv_above` are taken over.

### Changed

- **No unit-level `resid_vs_<covariate>` tests.** The GLS estimating equations make
  the conditional residuals orthogonal to every covariate, so each correlation was 0
  with p = 1 by construction. `resid_vs_fitted` stays, and
  `plots.residuals(against=<covariate>)` still draws, without an r in its title.

### Fixed

- **Areas counted by `compare()`.** `n_areas` is now `stats.n_areas`, the number of
  areas in the fit, as "No. Areas" in the summary. It counted the predicted areas,
  so a Fay–Herriot fit on 59 areas predicting 61 showed 61.
- **R² of a fit without covariates.** `adj_r2` and `fh_r2` are exactly 0 when the
  model has only an intercept; rounding left values such as -2.2204e-16.

## [0.7.0] — 2026-11-07

### Added

- **Influence refits.** `AreaLevel(data).influence(y, x=..., area=..., variance=...)`
  refits the Fay–Herriot model without each area in turn, re-estimating σ²ᵤ, which
  Cook's distance holds fixed. One row per area: Cook's distance, its refitted
  counterpart, the change in σ²ᵤ and in each coefficient in standard errors, and the
  largest change in another area's estimate on the original scale. By default it
  refits the areas that `findings()` flags as influential; `areas=` names others.
  Point estimates only, so a transformation costs no bootstrap. Matches refits by
  sae::eblupFH (REML, ML, log, arcsine).
- **Comparing fits.** `sae.compare(*fits, labels=...)` returns one row per fit (per
  indicator for EBP): log-likelihood, AIC, BIC and KIC, variance components, R², mean
  and largest CV, areas with CV above `cv_max`, and the number of findings. Works
  across `fh`, `eblup` and `ebp`. The criteria are given only when they are
  comparable: same data, same scale, same method, and under REML the same fixed
  effects. Otherwise they are null and a warning says why. `by="area"` puts each
  fit's estimates, MSEs and CVs side by side for every area any fit predicts.
- **`SAEStats.data_key`** hashes the data each likelihood was evaluated on, on the
  model scale and independent of row order, which is how `compare()` tells fits of
  the same data apart from fits of different data.
- **`results.refit(**changes)`** reruns `fh`, `eblup` or `ebp` with some arguments
  changed, e.g. `refit(mse="bootstrap")` or `refit(x=selection.terms)`, without
  repeating the rest of the call. Decoded results do not keep the call.
- **`results.findings(**thresholds)`** returns the findings as a table at your own
  thresholds; `to_polars("findings")` is the same at the defaults.

### Changed

- **BREAKING: matplotlib is a required dependency.** Checking a fit means drawing
  its residual and Q–Q plots, so `pip install svy-sae` now installs it and the `plot`
  extra is gone; `pip install "svy-sae[plot]"` warns that the extra does not exist.
  It is still imported on the first plot, so `import svy_sae` stays as cheap.
- **EBP summary title names λ and the MSE.** It reads, for example,
  `EBP (boxcox, lambda=0.2301) - MSE: Bootstrap`, or `MSE: None` when `n_reps=0`,
  as the BHF title does.
- **Unit-level residual checks use conditional residuals.** The normality tests,
  the `resid_vs_*` correlations, and the residual Q–Q and scatter plots now use
  (y − x'β̂ − ûᵢ)/σ̂ₑ, the new `resid_std` column of `to_polars("units")`, plotted
  against the conditional fitted values. These are the residuals sae returns, and
  they check the unit errors without the area effects mixed in. emdi's summary uses
  marginal residuals, so its residual statistics no longer match; on its test data
  the Shapiro–Wilk p-value goes from 0.0015 to 0.88. `resid_pearson` (marginal) is
  unchanged.

### Fixed

- **Areas counted by BHF and EBP.** `stats.n_areas`, "No. Areas" in the summary, is
  now the number of areas in the fit, as for Fay–Herriot. It was the number in
  `pop_data`, so an EBP fitted on 52 areas and predicting 5 reported 5.
- **Missing values in the coefficient table.** The weighted EBP, which gives no
  standard errors, printed `nan` in the summary; it now prints `—`.
- **Residual plot labels.** At unit level, `plots.residuals()` and
  `plots.qq("residual")` gave the same residuals different axis labels; both now use
  the same one.

- **Cook's distance at leverage 1.** An area that alone fixes a coefficient (the only
  one in a category) got an arbitrary Cook's distance, 0/0 in rounding error, and was
  flagged as influential. Its `cooks_d` is now null, as deletion leaves that
  coefficient without data.

## [0.6.0] — 2026-11-02

### Added

- **Spatial Fay–Herriot.** `fh(..., random=SAR(proximity))` fits simultaneous
  autoregressive area effects, u = ρWu + v, by REML or ML, with the proximity matrix
  W row-standardised. Analytical MSE is Singh–Shukla–Kundu (with the ML bias
  term); `mse="bootstrap"` is the parametric bootstrap. ρ is reported as the
  `rho_spatial` correlation component with its SE. Matches
  sae::eblupSFH / mseSFH on `grapes` to 1e-9 and pbmseSFH within Monte Carlo
  error. Not yet with out-of-sample areas, and no diagnostics.
  `random=Independent()` is the default model.

- **Transformed and benchmarked spatial Fay–Herriot.** `fh(..., random=SAR(...))`
  takes `transformation=` and `benchmark=` as the independent model does. The
  bias-corrected back-transform uses each area's variance given the data under SAR
  effects; the bootstrap draws SAR effects, back-transforms and benchmarks each
  replicate, re-estimating direct targets. The log's analytical (Slud–Maiti) MSE is
  for independent effects, so it needs `mse="bootstrap"` here. Matches sae::eblupSFH
  fits back-transformed in R, and an R bootstrap within Monte Carlo error.

- **Proximity (W) for spatial models.** One type per way of building it, as svy's
  replicate weights: `ContiguityProx(geometry=..., rule="queen"|"rook")` for polygons
  that touch or share a border, `NearestProx(x=..., y=..., k=5)` and
  `DistanceProx(x=..., y=..., distance=120)` for one point per area, and
  `PairsProx(neighbors=..., area=..., neighbor=...)` for your own W. `by=` sets how
  much a neighbour counts (`"border_length"`, `"inverse_distance"` with `power=`);
  `lonlat=True` gives great-circle km; `islands="nearest"` links areas without a
  neighbour to the closest polygon. The geometry or coordinates are columns of the
  data you fit, so `fh(..., random=SAR(ContiguityProx(geometry="geom")))` needs no
  separate frame; `.pairs(frame, area=...)` previews W, `to_polars("neighbors")`
  returns the W of a fit, and `Proximity("contiguity", ...)` builds a type from a
  method name. Contiguity needs `pip install "svy-sae[spatial]"` (polars-st; no pandas
  or geopandas) and matches spdep's `poly2nb`.

- **Rao–Yu Fay–Herriot.** `fh(..., time="year", random=AR1())` fits a panel (one row
  per area and period) with a time-invariant area effect and an AR(1) area-by-time
  effect, by REML or ML. Predictions are keyed by `area` and `time`; components are
  `area` (σ²ᵥ), `area_time` (the AR innovation variance σ²ᵤ) and `rho_time`, with
  SEs from the expected information. MSE is Prasad–Rao (g1 + g2 + 2g3). Matches
  sae2::eblupRY to 1e-6. Needs a balanced panel of at least 3 periods (fewer cannot
  identify the three parameters) with independent sampling errors across periods;
  not yet with transformations, benchmarking, bootstrap MSE or out-of-sample areas.

- **Unit-level diagnostics.** `eblup` and `ebp` fits carry `results.diagnostics`:
  - `to_polars("units")`: one row per sampled unit with `row` (its position in the
    data passed in), fitted values and residuals (marginal, conditional, Pearson)
    on the model scale, Cook's distance, and the covariates;
  - `to_polars("diagnostics")`: one row per area with its sample size, predicted
    area effect and Cook's distance for deleting the whole area;
  - `to_polars("tests")`: Shapiro–Wilk, skewness and kurtosis of the Pearson
    residuals and area effects, marginal and conditional R², the ICC, residual
    correlations, and for Box–Cox EBP the λ and shift used;
  - findings and the `qq` / `residuals` / `cooks` plots work as at area level.
  Matches emdi's `summary()` of `ebp` (with and without Box–Cox) to optimizer
  precision; Cook's distances equal explicit deletion refits.

- **Weighted EBP.** `ebp(..., weights="w")` gives the pseudo-EB of Guadarrama,
  Molina and Rao (2018) for informative sampling: variance components from the
  unweighted REML fit, then the You–Rao weighted coefficients, area effects and
  shrinkage drive the Monte Carlo predictions and each bootstrap replicate. With
  `transformation="none"` or `"log"`, as in emdi. Fixed effects are the weighted
  coefficients, reported without standard errors; diagnostics describe the
  unweighted mixed model. Coefficients match emdi to 1e-6; constant weights
  reproduce the unweighted EBP.

- **Type hints for the compiled wheels.** Each wheel now carries `svy_sae-stubs/`
  (PEP 561), so type checkers (checked with mypy and ty) see the public API's
  signatures and docstrings — `fh(...)`, the proximity types, results — instead of
  `Any`. Internals are not included.

- **Stepwise covariate selection.** `AreaLevel(data).stepwise(y, x=candidates,
  area=..., variance=..., criterion="aic" | "bic" | "kic", direction="both" |
  "forward" | "backward", start=...)` chooses Fay–Herriot covariates as emdi's
  `step()` does: each step drops or adds the one term that lowers the criterion
  most. It fits by ML on the model scale with no MSE, so transformations cost no
  bootstrap, and returns a `Selection` (`terms` for `fh(x=...)`, `value`, and the
  path in `to_polars()`). `vif_max=` bars additions that would put any variance
  inflation factor above it. Matches an exact-ML search in R on emdi's `eusilcA`
  data; emdi's own `step()` agrees except where its fits stop short of the maximum.
  `random=SAR(...)` selects under spatial area effects, where a covariate that only
  carries the geography can drop out; it matches a search refitting sae::eblupSFH.

- **Variance smoothing diagnostics.** `smooth_variance(..., diagnostics=True)` adds
  each domain's hat value (`<name>_leverage`) and its smoothed variance refitted
  without it (`<name>_loo`), to compare variance models out of sample and find the
  domains that drive one. Matches R's `hatvalues()` and leave-one-out refits.

- **Intercept-only models.** `x=[]` fits a model with no covariates in `fh` (all
  area-effect structures), `eblup` and `ebp`, a baseline for choosing covariates by
  AIC/BIC. It used to crash with a numpy shape error. The `fh` fit matches
  sae::mseFH (`y ~ 1`) to 1e-6, and `eblup`/`ebp` variance components match nlme.
  `eblup(x=[], intercept=False)` raises `UsageError`, as that model has no fixed part.

- **Benchmarking to direct estimates.** `Benchmark(..., direct_weight="w")` says the
  targets are direct estimates from the same survey, each the `w`-weighted mean of its
  group's area direct estimates (e.g. `w` the sum of survey weights per area). The
  bootstrap then re-estimates the targets in every replicate instead of holding them
  fixed, which counted the targets' own sampling error as estimation error: with one
  area per group the bootstrap MSE was ~3 times the sampling variance it should equal.
  Without `direct_weight` the targets are known totals, as before.

- **Collinearity check.** Area- and unit-level diagnostics report each covariate's
  variance inflation factor, 1 / (1 − R²) on the other covariates, as `vif_<name>`
  in `to_polars("tests")`; `findings(vif_max=10)` flags `SAE_COLLINEARITY` above it.
  A dummy's VIF depends on its reference level.

### Fixed

- **Area-level residual check.** The test correlating standardized residuals with the
  fit used the EBLUP, which contains the residual, so it flagged "Residuals correlate
  with the fit" on most fits with real shrinkage. It now uses the synthetic part x'β̂,
  as the unit-level check does, and is named `resid_vs_synthetic` (was
  `resid_vs_fitted`, matching the table's `fitted` column, which is the EBLUP).

- **Collinear covariates name the column.** A covariate that is zero, constant, or a
  linear combination of earlier ones now raises `ModelError("Collinear covariates")`
  naming it, before fitting. In `fh` this used to be a raw `LinAlgError` from the
  diagnostics after an unidentified fit; in `ebp` it was a misleading "Optimization
  failed"; `eblup` already raised the error but listed every column.

## [0.5.0] — 2026-10-30

Breaking reorganisation ahead of temporal, spatial and multivariate models: one
import surface (`from svy_sae import ...`), results that hold a list of variance
components, and a pure numerical kernels layer. Fay–Herriot gains out-of-sample
areas, transformations, benchmarking, variance smoothing, diagnostics, plots and
a calibration check; fits stop recompiling for every new dataset.

### Changed
- **BREAKING: variance parameters are a list of components.**
  `results.random_effects` (one struct holding σᵤ) is replaced by
  `results.variance_components`, a list of `VarianceComponent` (name, kind,
  estimate, SE, indicator, time) that also fits spatial, temporal and
  multivariate models. Look one up with `results.component("area")`; Fay–Herriot
  has `area`, the unit-level models `area` and `residual`. Estimates are
  **variances** (σ², not σ). `to_polars("random")` is now
  `to_polars("components")`. Unit-level SEs, previously reported as 0, are
  `None` (not estimated). Fay–Herriot now reports the SE of σ²ᵤ from the REML/ML
  information.
- **BREAKING: `stats` holds model-level values only.** `stats.sigma_u`,
  `stats.sigma_e` and `stats.icc` are removed: use `results.component(...)`; the
  Fay–Herriot "ICC" was the mean shrinkage factor, now the mean of `gamma` in
  `to_polars("diagnostics")`.
- Predictions, fixed effects, tests and findings carry `indicator` and `time`
  keys for the coming multivariate and temporal models; exports leave out keys
  a fit does not use, so current outputs keep their columns.
- **BREAKING: package reorganised by model level.** Import estimators from the
  top level (`from svy_sae import AreaLevel, UnitLevel, Indicator, ...`) or from
  `svy_sae.area` / `svy_sae.unit`; **`svy_sae.models` and `svy_sae.core` are
  gone.** Result types live in `svy_sae.results`, the public specs (transforms,
  `Benchmark`, `Indicator`) in `svy_sae.specs`. `kernels/` is grouped by level
  (`kernels/area`, `kernels/unit`) and holds only array-in, array-out numerics
  (JAX, numpy, scipy), enforced by a test, so it can be reused elsewhere.
  `OptimizationResult` is no longer public; the unused `ImputationType` enum and
  `kernels/prediction.py` are removed. Results and behaviour are unchanged.
- **Unit-level fits compile once.** The mixed-model fit behind `eblup` and `ebp`
  (and each step of the Box–Cox search) ran operation by operation, compiling
  ~400 small programs per call. It is now one program over sufficient statistics
  padded to power-of-two area and covariate counts, so its shape no longer depends
  on the sample size: a first `eblup` drops from 7.3 s to 2.0 s, a refit after
  dropping an area from 3.0 s to 0.2 s. The EBP bootstrap pads the sample and
  the covariates the same way, so refitting after changing either reuses the
  compiled bootstrap (3.3 s to 0.1 s). Results are unchanged, up to float32
  rounding in the simulation when covariates are padded.
- **Fay–Herriot no longer recompiles for every dataset.** Fits pad the areas and
  covariates to power-of-two sizes and mask the padding, so data of a similar size
  reuse one compiled kernel, also across sessions through the disk cache: a fit at
  a new area count drops from about 2.5 s to 0.02 s within a size bucket. The
  bootstrap runs fixed batches of 100, so `n_reps` no longer triggers a compile.
  Results are unchanged.

### Added

- **Calibration check.** `results.diagnostics.calibration(targets=..., sizes=...,
  area=..., size=..., group=...)` compares each group's size-weighted mean of the
  estimates with a reliable higher-level estimate and returns the gap, adjusting
  nothing (Brown et al. 2001). Arguments as for `Benchmark`; a fit benchmarked to
  the same targets reports zero.

- **Fay–Herriot diagnostics.** Every `fh` fit carries `results.diagnostics`,
  computed at fit time so it never needs the input data again:
  - a per-area table (`to_polars("diagnostics")`): direct estimate and variance
    on both scales, synthetic estimate, shrinkage γ, area effect, standardized
    residual, Cook's distance, the covariates, and the estimate before
    benchmarking;
  - model-level checks (`to_polars("tests")`): Shapiro–Wilk, skewness and
    kurtosis of residuals and area effects, adjusted and FH R², the Brown et al.
    goodness-of-fit test, synthetic–direct correlation, the σ²ᵤ boundary ratio,
    and residual correlations with the fit and each covariate;
  - findings (`to_polars("findings")`, printed with the results): rules on those
    statistics with svy-style codes; `results.diagnostics.findings(alpha=...,
    cv_max=..., ...)` re-applies them with other thresholds.
  `to_polars("benchmark")` exports the per-group benchmarking report. Values
  match emdi's `summary` and `compare`; Cook's distance matches deletion refits.
- **Diagnostic plots.** `results.plots.qq()`, `.residuals()`, `.shrinkage()`,
  `.model_vs_direct()`, `.cv()`, `.cooks()`, `.benchmark()` and `.compare(...)`
  draw from the stored diagnostics only, take `ax=` and return the Axes.
  matplotlib is optional (`svy-sae[plot]`) and imported on the first plot.

- **Benchmarking.** `fh(..., benchmark=Benchmark(method=..., targets=..., sizes=...,
  area=..., size=..., group=...), mse="bootstrap")` adjusts the estimates so each
  group's size-weighted mean equals its target (a number for one total, or a
  frame of group targets). `"ratio"` scales a group's estimates, `"raking"`
  shifts them. Returned predictions are the
  benchmarked ones, and the bootstrap benchmarks every replicate, so the MSE is
  for the estimates returned; `mse="analytical"` raises. Sizes are normalised
  within each group, out-of-sample areas count toward their group, and a group
  must be predicted in full. Results carry a per-group report; leaving [0, 1]
  warns. Matches emdi's `benchmark()` (4e-6); the bootstrap MSE is within 1% of
  an independent Monte Carlo.

- **Variance smoothing.** `smooth_variance(direct, x=..., se=... | variance=..., df=...)`
  fits a generalized variance function across domains and adds a smoothed
  variance for a Fay–Herriot fit. It takes any frame of direct estimates (svy's
  estimation output passes straight in). `method="gamma"` (default) is a Gamma
  GLM with log link weighted by df, which models E[v̂] directly. `"loglinear"`
  is least squares on log v̂ back-transformed as exp(z'α), the conditional
  median, as in Franco and Bell's GVF; `"loglinear_ratio"` scales that by
  Σv̂/Σexp(z'α) so the smoothed variances sum to the direct ones. Domains with a zero or missing variance, or df = 0, are left
  out of the fit and predicted. Matches R's `glm` and `lm` (1e-6 and 1e-10).
- **Out-of-sample areas for Fay–Herriot.** `fh(..., pop_data=aux)` predicts every
  area in `data` or `aux`; areas only in `aux` get the synthetic estimate x'β̂,
  with MSE σ̂²ᵤ + x'Qx (and the ML bias correction) or from the bootstrap.
  Covariates are read from `data` when it has the column, otherwise from
  `pop_data`, so the direct estimates no longer need joining to the auxiliary
  frame by hand. Key types must agree (integer widths are reconciled); duplicate
  or null keys, and a category present only out of sample, raise. Results carry
  `area_match`, a report of how the keys matched and where each covariate came
  from. Without `pop_data`, results are unchanged.
- **`SAEPred.in_sample`** flags synthetic estimates, for `fh`, `eblup` and `ebp`.

  Under ML the out-of-sample MSE subtracts the bias b (< 0) of σ̂²ᵤ, the limit of
  the in-sample −b·B²; adding it instead, as one R implementation does,
  understates the MSE (by about 13% on the eusilcA example).
- **Transformed Fay–Herriot.** `fh(..., transformation=...)` takes `"log"`,
  `"arcsin"` or `"logit"`, or a `LogTransform`, `ArcsinTransform` or
  `LogitTransform` carrying its own options, so a back-transform or an effective
  sample size cannot be paired with a transformation it does not belong to.
  Predictions and MSEs come back on the original scale.
  - Back-transform `"bc"` (default) is E[g⁻¹(T)] under the model, out of sample
    too: exp(θ̂ + s²/2) (Slud–Maiti) for log, closed form for arcsin, quadrature
    for logit. `"naive"` is g⁻¹(θ̂); `"crude"` (log only) is exp(θ̂ + MSE/2).
  - Sampling variance on the new scale by the delta method, or 1/(4ñ) from
    `ArcsinTransform(eff_size=...)`, which takes proportions of 0 and 1.
    Estimates outside a transformation's domain raise, naming the areas.
  - MSE: analytical for log (`"crude"`; `"bc"` with ML, Slud–Maiti), otherwise
    a parametric bootstrap on the original scale, which raises clearly when
    asked for an analytical one that does not exist.

  Validated against emdi at the exact σ̂²ᵤ (within 1e-5). Kept different on
  purpose: emdi's arcsin `"bc"` integrates over [0, π/2] without renormalising
  (0.05 instead of 0.95 for one eusilcA district), and its logit `"bc"`
  overflows on that data. On eusilcA the Slud–Maiti MSE is about 5% above a
  brute-force Monte Carlo of the true MSE; the bootstrap is within 0.3%.

### Fixed

- **`tol` now controls convergence.** `fh`, `eblup` and `ebp` passed `tol` where
  the optimizer ignores it, so every fit stopped at the built-in gradient
  tolerance of 1e-5 whatever was set. `tol` is now that gradient tolerance, and
  its default is 1e-5 (was a nominal 1e-4), so results at the defaults are
  unchanged; an explicit `tol=1e-4` now loosens the fit.


## [0.4.2] — 2026-10-28

Compatibility release for svy 0.36, with two fixes to the unit-level EBLUP that
change reported numbers.

### Changed

- **Requires svy 0.36.** `svy` is now pinned to `>=0.36.0,<0.37.0`. svy 0.36
  moved `Feature` and `RandomState` to `svy.typing` and dropped them from the
  top level, so no release of svy-sae can import cleanly on both sides of it.
  Stay on 0.4.1 for svy 0.31–0.32.

- **Collinear covariates are an error.** `UnitLevel.eblup` raises `ModelError`
  ("Collinear covariates") when the sample design matrix is rank-deficient, for
  example a constant covariate next to the intercept. Such designs used to fit
  silently, with fixed effects set by the numerical ridge removed below.

### Fixed

- **Unit-level fixed effects no longer shrink with the outcome's scale.** A
  `1e-6` ridge on X'V⁻¹X pulled β toward zero once the outcome's variance was
  large: multiplying `CornHec` by 1,000 moved the intercept from 17.96 to 0.02.
  β and its standard errors are now scale-equivariant and match R's
  `nlme::lme` (REML) to six digits. The bootstrap refits had the same ridge.

- **Analytical BHF MSE is no longer too low.** The g3 term used `2σ⁴/m`-style
  variances for the variance components and assumed them uncorrelated, which
  understated the MSE most in areas with few sampled units. It now uses the
  inverse Fisher information, the textbook Prasad–Rao term. On the corn and
  soybean data county 1 goes from 65.91 to 85.50, matching an independent
  computation of the textbook formulas (R's sae has no analytical BHF MSE).

## [0.4.1] — 2026-10-08

Compatibility release for current svy.

### Changed

- **Supports svy 0.31 and 0.32.** `svy` is now pinned to `>=0.31.0,<0.33.0`, up from
  `>=0.26.0,<0.27.0`. Installing 0.4.0 next to current svy downgraded svy to
  0.26. The bound spans two minors because the suite passes on both 0.31.0 and
  0.32.0.

- **Area ids keep the type you passed.** Predictions used to return every area
  as a string. They now return the area in its original dtype: an integer id
  comes back as an integer, a string one as a string, and `to_polars("predictions")`
  restores the exact polars dtype. Results join back onto your own frames without
  a cast. svy 0.31 keeps `by=` keys in their original dtype, so the old strings
  no longer matched direct estimates. Code that looked up areas by string, such
  as `pred.area == "1"`, needs `pred.area == 1` when the input column is integer.
  Zero-padded string codes also come back as given (`"01"` rather than `"1"`);
  matching between the sample and the population still treats them as equal.

### Fixed

- **Errors raised inside the compiled kernels keep their type.** In the
  published wheels, an error raised while JAX traced svy-sae code surfaced as
  `SystemError: bad argument to internal function` instead of the real
  exception, because JAX's traceback filtering cannot rebuild compiled frames.
  svy-sae now defaults `JAX_TRACEBACK_FILTERING` to `tracebackhide`; a value you
  set yourself still wins.

## [0.4.0] — 2026-08-29

An API-cleanup and performance release. The breaking changes are deliberate
housekeeping before the API settles: models take DataFrames rather than
`svy.Sample`, string options are lower-case and case-insensitive, defaults
mean the same thing across all three methods, and parameters that never earned
their place are gone. Read **Changed** before upgrading a running analysis —
in particular, EBP results for a given `rstate` differ from 0.3.0 (within
Monte Carlo noise) because the simulation now runs in float32.

On performance: the EBP simulation was the one workload whose cost is real
arithmetic, and it got two multiplies — size-bucketed padding and
single-precision draws. A full production-scale bootstrap (10M-person census,
`n_mc=200`, 2,000 replicates) now projects to ~5.3 hours on a laptop, halved
from ~10.7 measured before the float32 change alone.

### Added

- **`svy_sae.warmup()` pre-compiles the estimator kernels.** The persistent
  compilation cache is written only by fits that actually run, and its entries
  are keyed by input shapes — so the first fit on a fresh machine, or on data
  shaped unlike anything fitted before, pays several seconds of XLA compilation
  at the worst moment. `warmup()` makes that a deliberate step instead of a
  surprise: with no arguments it fits a tiny synthetic dataset through every
  estimator path (initialising JAX and smoke-testing the paths); with a dataset
  (`warmup(smp, y=..., x=..., area=..., pop_data=...)`) it warms the exact
  shapes later fits of that data will use — run once after install, or before a
  class. Bootstrap replicates run in batches of at most 100 and the batch is
  the unit of compilation, so 100 warmup replicates compile the same executable
  that 2,000 later reuse. Measured against a cold cache, warmup relocates ~7 s
  of compilation out of the first fit; on classroom-sized data that compile is
  most of the wait. `import svy_sae` still does not import JAX.

- **Unbounded indicators warn when an estimate explodes.** The EBP mean under
  `transformation="boxcox"` is fragile: the inverse transform raises
  `(lambda*y + 1)` to `1/lambda`, so a single few-sigma simulated draw can
  back-transform to an astronomical value that dominates an area's mean — on
  the synthetic census fixtures, area means of 6e7 against a typical 3.5e3, with
  bootstrap MSEs swinging between 1e27 and 1e30 across seeds. Neither reference
  implementation guards this (emdi zeroes only non-finite draws, which svy-sae
  already matches; `sae::bxcx` reflects past the pole via `abs()`), so
  estimates are left untouched for comparability and the failure is surfaced
  instead: any indicator whose area estimate exceeds 10x the largest observed
  outcome logs a warning naming the remedies — a bounded indicator,
  `transformation="log"` or `"none"`, or a larger `n_mc`. Bounded indicators
  (headcount, gap, severity, gini) sit in [0, 1] and can never trip it.

### Changed

- **The EBP Monte Carlo simulation runs in float32; the fit stays float64.**
  The `n_mc` draws over the padded population are almost the whole cost of an
  EBP fit, and in double precision they paid twice the memory bandwidth and
  half the SIMD width for precision the estimator cannot use: Monte Carlo error
  at `n_mc=200` is on the order of a percent, seven decades above float32
  rounding. The REML fit, the bootstrap refits and the truth population stay in
  float64, and the cross-draw accumulation is float64 as well.

  Gated before landing: at two seeds (boxcox, 250k census, `n_mc=200`), the
  float32-vs-float64 difference in point estimates and bounded-indicator MSEs
  sits *below* the seed-to-seed Monte Carlo noise floor — switching precision
  perturbs the results less than changing the random seed does.

  Measured at `n_mc=200`: a bootstrap replicate drops from 2.44 s to 1.04 s on
  a 1M-household census and from 19.2 s to 9.6 s on a 10M-person census, taking
  the projected `n_reps=2000` production run from ~10.7 to ~5.3 hours; the
  point-estimate path drops from 6.1 s to 3.5 s warm, and peak memory falls
  ~20%. A float32 normal consumes different random bits than a float64 one, so
  **EBP results for a given `rstate` differ from 0.3.0** — within Monte Carlo
  noise, per the gate above.

- **`ebp` simulates the population in size buckets.** Areas were padded up to the
  single largest one, so a census whose areas vary in size simulated far more
  cells than it had records — on a 10M-record census, 2.75x at `geo2` and 4.24x
  at `ea`. The population is now split into four size buckets, cutting those to
  1.38x and 1.76x. Point estimates are bit-identical; the padded cells never
  contributed to an indicator, they were only paid for. A 10M-record fit without
  bootstrap MSE drops from 15.9s to 10.8s cold and 13.8s to 7.3s warm, and peak
  memory falls from 6.7 GB to 5.3 GB along with the cell count.

  The bootstrap MSE path is bucketed the same way, for the same reason: its wall
  time is linear in `n_mc` with a small intercept, so the `n_mc` draws per
  replicate are nearly all of it. A 1M-record fit at `n_reps=50, n_mc=50` drops
  from 62.5s to 38.3s, with the MSE bit-identical. The bootstrap's *truth*
  population is still generated as one tensor -- its noise is a single 2-D draw
  whose values reshaping would change, and it is drawn once per replicate rather
  than `n_mc` times.

- **`ebp` skips the bootstrap entirely when `n_reps=0`.** It previously built the
  padded sample and population tensors and ran the bootstrap machinery even when
  no MSE had been asked for.

- **BREAKING: defaults harmonised across `fh`, `eblup` and `ebp`.** The same
  parameter meant different things depending on which method you called:
  `max_iter` was 100 on one and 500 on the others, `drop_nulls` `True` on one and
  `False` on the others, `n_reps` 100 on two and 50 on the third.

  `max_iter` is 100 everywhere — fits are identical at 50, 100 and 500 to eight
  decimals now that a stalled optimizer restarts rather than exhausting its
  budget. `drop_nulls` is `False` everywhere: a null raises rather than rows
  quietly leaving the model, and dropping is a decision worth making explicitly.

  `n_reps` is **1000** on `fh` and `eblup`, where the replicate count is free:
  their replicates are vmapped and compilation dominates, so 100 and 5000 both
  cost about 2.5 s, while 100 leaves visible Monte Carlo error in the MSE —
  agreement with R's `pbmseBHF` moves from 0.986 at 500 replicates to 0.997 at
  4000.

  `ebp` keeps **100**, and the difference is measured rather than an oversight.
  An EBP replicate reruns the entire Monte Carlo simulation, so replicates are
  not free there: on a 100,000-household census at `n_mc=50` each costs about
  0.12 s, taking a 2.7 s fit to 14 s at 100 replicates and past two minutes at
  1000 — and that scales with the census.

- **BREAKING: `ebp`'s `threshold` has no default.** It was 0.6, passed straight
  through as an absolute poverty line — meaningful for no real outcome, and
  overridden by every example in the repository.

- **BREAKING: `AreaLevel` and `UnitLevel` take a DataFrame, not a `svy.Sample`.**
  svy-sae depends on svy; it does not wrap it. Producing direct estimates from a
  survey design is survey estimation, and belongs on the svy side of the
  boundary:

  ```python
  direct = (sample.estimation.mean(y="income", by="county").to_polars()
            .with_columns(var=pl.col("se") ** 2)
            .join(auxiliary, on="county"))

  AreaLevel(direct).fh(y="est", x=[...], area="county", variance="var")
  ```

  Three lines rather than one, and the intermediate frame is in your hands —
  which is where a Fay–Herriot practitioner smooths the sampling variances,
  since the model treats them as known.

  `UnitLevel` loses nothing at all: it stored the design and never read it. The
  nested-error model is unweighted.

  What `AreaLevel` loses is a defect. The mode was inferred from whether
  `variance=` was passed, so a Sample supplied with `variance=` bypassed the
  aggregation entirely and fitted one "area" per microdata row — 2,933 rows
  became 2,933 areas, with a full result object and no warning. There is now one
  path, and that state cannot be described.

- **BREAKING: `pop_data`, `statistic` and `ratio_denom` are gone from `fh`.**
  They only ever applied while aggregating a Sample. On the pre-aggregated path
  they were accepted and ignored — all four `statistic` values returned identical
  numbers. `statistic` was svy's vocabulary on loan; use
  `sample.estimation.total(...)` or `.prop(...)` to choose the estimator.

- **BREAKING: `variance` is now required on `fh`.** Fay–Herriot needs the
  sampling variance; there is no longer a mode that computes one.

- **BREAKING: `progress_bar` is removed from all three methods.** It was added
  when fits took minutes. A Fay–Herriot bootstrap at 2,000 replicates now takes
  0.47 s, and the compilation cache absorbs the rest.

### Fixed

- **The EBP bootstrap sized its batches as though it were the BHF bootstrap.**
  Both derive how many replicates to hold at once from the padded design, but an
  EBP replicate additionally simulates `n_mc` populations before computing its
  indicators, so its working set is `batch x n_mc x padded population` rather
  than `batch x padded sample`. The derivation now accounts for that: at 59
  areas, 112,568 households and `n_mc=200` it yields a batch of 1 where it
  previously allowed 100.

- **`progress_bar=False` printed more than `progress_bar=True`.** Three loops
  guarded a "manual heartbeat for logs" with `if not progress_bar:`, so asking
  for silence produced `Batch N/M completed` on stdout. Removed along with the
  parameter.

- **BREAKING: string options are lower case, and case-insensitive.** `method`,
  `mse`, `statistic`, `transformation` and `indicators` now take plain lower-case
  strings, matching svy, where `Literal[...]` is the convention and enums stay
  internal. They accept any case and surrounding whitespace, so `"reml"`,
  `"REML"` and `" Reml "` are the same thing.

  The two models had drifted apart: `fh` took `mse="prasad_rao"` while `eblup`
  took `mse="Analytical"` — the same concept, spelled two ways, in two cases.
  Both now take `"analytical"` or `"bootstrap"`. Aliases cover the names people
  actually use, so `"prasad_rao"`, `"prop"`, `"box-cox"` and `"fgt0"` all
  resolve. An unrecognised value raises and lists what is accepted, rather than
  being ignored.

  Fay–Herriot results still report `MSE: Prasad-Rao`, because the parameter
  vocabulary is shared but the estimator that ran should be named.

- **BREAKING: `AreaMethod`, `UnitMethod`, `SaeLevel`, `MseMethod` and
  `Transformation` are removed.** All five were exported publicly and used in
  zero signatures; `MseMethod` and `SaeLevel` had no members at all. `Indicator`
  stays, since it names things a string cannot as clearly, but strings now work
  for indicators too.

- **Predictions come back sorted by area.** They previously arrived in whatever
  order `pop_data` did — and `polars.group_by` does not preserve order unless
  asked, so the obvious way to build an auxiliary frame gave a different row
  order on every run. The fit was identical each time; only the rows moved,
  which is worse than an obvious failure. Numeric area labels sort numerically,
  so `2` precedes `10`.

- **BREAKING: `batch_size` is no longer a parameter of `eblup`, `ebp` or `fh`.**
  It controlled how many bootstrap replicates were vmapped at once — an
  implementation detail with no good answer a caller could reason about, since
  the right value depends on the padded sample design rather than on anything
  about the analysis. It is now derived internally, and passing it raises a
  `TypeError` rather than being silently ignored.

  It also defaulted to 1, so every replicate was a separate dispatch — and on the
  area-level path the model's 1 was overriding the kernel's own default of 100.
  The derived value is `min(n_reps, 100, 64 MB ÷ per-replicate bytes)`. On every
  real dataset the cap of 100 binds, which is where wall time was best; the
  budget only takes over for samples around 500,000 households, where 100
  replicates of the padded design would not fit.

  Worth 4% on the small R fixtures and 12% on an 8,000-household survey — real
  but modest. The reason to change it is less the speed than that 1 was a value
  nobody would choose deliberately.

  Bootstrap MSE values shift very slightly, because vmapped and sequential
  arithmetic round differently. The effect is 0.005% against a Monte Carlo
  standard error of 1.36% on the same estimate — some 800x smaller than the
  estimator's own noise, and far below anything reportable.


## [0.3.0] — 2026-08-28

A correctness release. Several of these change numbers that earlier versions
reported, so read **Fixed** before upgrading a running analysis — in particular,
bootstrap MSE values differ from 0.2.0.

A theme worth stating once: every defect below was invisible on the small R
fixtures the test suite used (cornsoybean is 37 rows across 12 areas) and
surfaced only against a realistic workload — an 8,000-household survey matched
to a 2.5M-household census. Fixture size, not model complexity, was what kept
them hidden.

### Added

- **Timing benchmarks** under `benchmarks/`, covering cold start (`import
  svy_sae` versus the first estimator access), and fit time cold against warm
  for Fay–Herriot, EBLUP, bootstrap MSE and EBP. `make bench-check` compares a
  run against a committed baseline; `make bench-record` re-records it.
  Deliberately not wired into CI — the baseline holds absolute milliseconds,
  which mean something only on the machine that recorded them.

- **EBP transformation tests** covering all three options end to end, and the
  inverse transform in isolation. There were previously no EBP tests at all,
  which is why the transformation defect below went unnoticed.

### Changed

- **`UnitLevel.ebp()` now raises when the optimizer fails to converge**, as
  `AreaLevel.fh()` already did. Previously it reported a failed fit as a
  successful one. This is a behavioural change: code that silently received a
  degenerate fit will now get a `ModelError`. That is the intent — a
  non-converged fit drives `sigma_u` to zero, which reduces an EBLUP to a
  synthetic regression with no borrowing of strength while still returning
  plausible-looking numbers.

- **`n_mc` now defaults to 200, up from 50.** At 50 there was roughly a
  percentage point of Monte Carlo error left on skewed data — a ratio of 1.026
  against the observed mean, against 1.017 at 200. The old default existed
  because memory scaled with `n_mc`; now that the simulation is batched, 200
  over a full 2.5M-household census costs about 16 seconds.

- **`import svy_sae` dropped from ~1.19 s to ~0.02 s.** Public names resolve
  lazily, and the JAX settings moved from `jax.config` to environment variables
  so that configuring JAX no longer requires importing it. The cost moves to the
  first estimator use, so anything that never fits a model — `--help`,
  `--version`, test collection, doc builds — stops paying it.

- **`svy` is now pinned to `>=0.26.0,<0.27.0`**, up from `>=0.24.0,<0.25.0`. 0.26.0
  carries a breaking change of its own — `Sample.weighting` returns a new `Sample`
  rather than mutating in place — which svy-sae is unaffected by: it uses `Sample`
  only for `isinstance` checks in the model constructors and never calls the
  weighting API.

- **First estimator access dropped from ~0.98 s to ~0.43 s.** Two halves were
  needed and neither worked alone. svy 0.26.0 took `scipy.stats` off its own
  import path, but svy-sae imported scipy at module scope in four places of its
  own — `models/unit.py`, `models/area.py`, `models/base.py` and
  `kernels/transformations/estimation.py` — so scipy loaded anyway and the
  upstream fix bought nothing here. Those imports now sit in the three functions
  that use them, all for a single normal CDF and one scalar minimiser. `import
  svy_sae` is unchanged at ~0.005 s; what shrank is the one-time cost of touching
  an estimator, and `scipy.stats` is no longer imported at all unless a fit
  actually needs a p-value.

- **Repeat fits dropped from ~8.2 s to ~1.9 s.** The persistent compilation
  cache was configured but had never written a single entry: JAX only caches a
  computation whose own compile time exceeds one second, and a unit-level fit
  compiles roughly 386 kernels each well under 50 ms. Compilation was about 95%
  of a fit's wall time, repeated on every run.

- **EBP memory no longer scales with `n_mc`.** The simulation materialised every
  Monte Carlo draw at once, so memory grew with census size times `n_mc` — a 1M
  census at `n_mc=200` reached ~10 GB and began swapping, taking 25 s for about
  6 s of arithmetic. Draws are now batched, holding peak memory near 2.5 GB
  whatever `n_mc` is; the same fit takes 8.5 s, and a full 2.5M census at
  `n_mc=200` runs in about 16 s. Results are unchanged to the bit.

### Fixed

- **Nothing prevented publishing the source.** svy-sae ships Nuitka-compiled
  wheels and no source distribution — `pack-compiled` strips the `.py` files
  before the wheel is built, and PyPI has carried wheels only since 0.1.0. That
  was convention, not enforcement. `make wheel` runs a plain `uv build`, which
  produces an sdist *and* a pure-Python wheel from uncompiled source, and
  `twine check` passes both without complaint; one `twine upload dist/*` after
  the wrong target would have published the code, and PyPI uploads cannot be
  withdrawn. `make check` and the publish workflow now both refuse any artifact
  that is a source distribution, is a `py3-none-any` wheel, or contains a `.py`
  file.

- **Bootstrap MSE was not measuring what it claimed to.** The batched REML
  criterion omitted its residual quadratic form, leaving an objective that
  depended only on the variance parameters and the design — never on `y`. Two
  bootstrap samples ten times apart in scale returned bit-identical variance
  components. Every replicate was therefore refitting to the same answer, and
  the bootstrap captured none of the variance-component uncertainty it exists to
  measure. Against the R benchmarks in `examples/eblup_cornsoybean.py`, mean
  agreement moves from 1.0705 to 0.9966 where 1.000 is exact.

  **Bootstrap MSE values will differ from those produced by 0.2.0.** Point
  estimates, analytical MSE and the area-level Fay–Herriot path are unaffected.

- **Variance components collapsed to zero on realistic data.** Both fits
  minimise a log-likelihood summed over observations, and BFGS starts from an
  identity Hessian — so its first step is the raw gradient, which grows with the
  sample. At 8,000 households that reached -41,122 in the `log sigma_e`
  direction, a step no line search can retract, and the optimizer stopped far
  from the optimum. Three of four configurations on the synthetic census data returned
  `sigma_u = 0`; on one, a grid search put the true optimum 679 log-likelihood
  units below where the optimizer had stopped. Small fixtures hid it — at 37
  rows the gradient is some 200× smaller.

  Fay–Herriot was affected differently and more visibly: `AreaLevel` raises on
  optimizer failure, so it simply refused to fit beyond about 200 areas.

  The objective is now scaled by sample size, convergence is judged by the
  gradient at the solution rather than BFGS's own flag, and a stalled search is
  restarted. R benchmark agreement is unchanged: cornsoybean `sigma_e²` 297.7133
  against R's 297.7128.

- **Results could be written but never read back.** `Number` was used in 20
  field annotations across the result structs but never imported, so
  `msgspec.json.decode` raised `NameError`. Separately, 24 field assignments
  across the result constructors left `numpy.float64` in those structs, which
  msgspec cannot encode at all — so real estimator output failed on the way out
  as well as on the way in.

- **`ebp(transformation=...)` only worked for `"boxcox"`.** `"log"` and
  `"none"` raised a `TypeError` on first call: the forward transform branched on
  the option, but the inverse inside the simulator always applied Box–Cox, to a
  lambda left at `None`. The quieter half of the same defect: supplying
  `boxcox_param` alongside `transformation="log"` did not raise — it applied a
  log forward and a Box–Cox inverse, returning confident, wrong numbers.

- **The Box–Cox inverse invented values past its pole.** Box–Cox has a bounded
  range, so its inverse is undefined beyond `y = -1/lambda`. The guard clipped
  the inner term to `1e-9`, which for a negative lambda raises a tiny number to
  a large negative power — at the lambda fitted to the synthetic census data it
  returned about 1e53, or infinity, and one such unit was enough to make an
  entire area's indicator non-finite. It now yields a non-finite value that the
  simulator maps to zero, matching `emdi`'s `ebp`. No effect on data where the
  pole is not approached.

- **`reml_loss_with_grad` and `ml_loss_with_grad` called functions that did not
  exist**, having been left behind by a rename. Being `@jax.jit`, they would
  have raised only at first call.

- **`examples/fh_eusilcA.py` runs again.** It imported a module path refactored
  away early in the project's history and passed `area_id=` to a method whose
  parameter is `area=`, so it had been failing at import.

### Removed

- `models/base.py`. `BaseSAEModel` was an abstract class nothing inherited from,
  whose one method nothing called, and it imported `scipy.optimize` at module
  scope for the privilege. Neither `AreaLevel` nor `UnitLevel` derives from it.

- Dead internal optimizer and simulator variants: `fit_fay_herriot_*_gradient`
  (which advertised "20-30% faster convergence" but ran the identical code path,
  its analytical gradient never passed to anything), `fit_fay_herriot_*_compat`
  (a shim for a migration long since completed), and
  `simulate_ebp_padded_scan` / `_precompute_fixed` / `warmup_ebp_simulation`.
  All were uncalled. None were public API.

## [0.2.0] — 2026-08-11

Dependency refresh, bringing svy-sae up to the current `svy` release.

### Removed

- **Python 3.11 is no longer supported.** The supported range is now
  `>=3.12,<3.15`. Both JAX 0.11 and SciPy 1.18 dropped 3.11, and staying on 3.11
  would have pinned svy-sae to their previous major lines.

### Changed

- Upgraded `svy[report]` from 0.0.10 to 0.24.0, `jax`/`jaxlib` to 0.11.0, `scipy`
  to 1.18.0, and `tqdm` to 4.70.0.
- `svy` is now constrained to `>=0.24.0,<0.25.0`. It is pre-1.0 and does break
  across minor versions — the fixes in this release are the evidence — so an open
  lower bound would let a future `svy` silently break svy-sae at runtime. This
  matches how `svy` itself constrains `svy-io` and `svy-rs`. Patch releases
  within 0.24.x are still picked up without needing a new svy-sae release.
- Upgraded the build backend to Nuitka 4.1.3 and setuptools 80, and the dev
  toolchain to ruff 0.16.2, ty 0.0.70, pytest 9.1, and mypy 2.3.0.
- Wheels are now built for CPython 3.12, 3.13, and 3.14.
- `AreaLevel.fh()` with `statistic=PopParam.PROP` now requires a binary `y` and
  estimates the proportion of its "success" level. A non-binary `y` raises a
  `ModelError` rather than silently producing one row per category.

### Fixed

- Direct estimation from a `svy.Sample` works again with current `svy`, which
  returns the `by` column named after the area variable instead of the former
  `by_level` list column. The area column is cast back to its source dtype so the
  join against `pop_data` still matches.
- `statistic=PopParam.PROP` no longer fails outright — it called
  `estimation.proportion`, which `svy` exposes as `estimation.prop`.
- Replaced the deprecated top-level `polars.ColumnNotFoundError` accesses with
  imports from `polars.exceptions`.

## [0.1.0] — 2026-01-05

Initial development release of svy-sae.

<!-- Summarize the initial feature set here when 0.1.0 is tagged. -->
