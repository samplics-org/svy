---
name: svy-sae
description: Read before writing, running, reviewing or debugging any Python code that uses svy-sae (svy_sae), and before producing small area estimates in Python, i.e. survey estimates for districts, municipalities or other domains with too few sampled units, or poverty maps that combine a survey with a census. Covers choosing between area-level models (Fay-Herriot, also spatial and panel) and unit-level models (EBLUP, Molina-Rao EBP for poverty and inequality), preparing direct estimates and their variances, MSE, benchmarking, model checks and getting full-precision results out.
---

# svy-sae

Small area estimation predicts a survey variable for areas whose own sample is
too small, with a model that links the survey to census or administrative
covariates. svy-sae fits the model; svy, its companion package, handles the
survey: design, weights, direct estimates. For those, read the `svy` skill.

## Files: open the one for each method you call

Before calling a method below, read its file from this skill's folder; this page
alone is not enough to use svy-sae correctly.

| Call | What it does | File |
| ---- | ------------ | ---- |
| `AreaLevel(direct).fh()` | Fay-Herriot: direct estimates per area plus area covariates | [area.md](area.md) |
| `AreaLevel(direct).stepwise()`, `.influence()`, `smooth_variance()` | Choose covariates, refit without an area, smooth the sampling variances | [area.md](area.md) |
| `fh(random=SAR(...))`, `fh(random=AR1())`, `fh(random=Dynamic())` | Fay-Herriot with spatial or panel area effects | [spatial-panel.md](spatial-panel.md) |
| `UnitLevel(survey).eblup()` | Area means from unit records (Battese-Harter-Fuller) | [unit.md](unit.md) |
| `UnitLevel(survey).ebp()`, `.stepwise()` | Poverty, inequality and other indicators (Molina-Rao), and unit-level covariate selection | [unit.md](unit.md) |
| `to_polars()`, `findings()`, `refit()`, `plots`, `compare()` | Read, check and compare fits | [results.md](results.md) |

## Which model

| The user has | The user wants | Use |
| ------------ | -------------- | --- |
| Survey records, covariates per area | means or proportions | `AreaLevel.fh` on svy's direct estimates |
| Direct estimates already published, with SEs | the same statistic | `AreaLevel.fh` |
| Survey records, census means and sizes per area for the same covariates | means of a continuous variable | `UnitLevel.eblup` |
| Survey records and census records with the same covariates | poverty, inequality, medians | `UnitLevel.ebp` |

- The unit-level models are for a continuous outcome. There is none for a 0/1
  outcome: estimate the proportions with svy and use `fh` with an arcsin or
  logit transformation. A poverty headcount can come from `ebp` on income.
- Unit-level covariates must be measured the same way in the survey and the
  census: compare their distributions first. If they differ, use `fh`.
- `fh` uses the survey design through the direct estimates and their variances.
  `eblup` and `ebp` ignore the weights unless `weights=` is given, and do not
  model clustering inside areas.

## A complete analysis

```python
import polars as pl
import svy

from svy_sae import AreaLevel

design = svy.Design(stratum="stratum", psu="cluster", wgt="weight")
sample = svy.io.read_csv("survey.csv", design=design)
districts = pl.read_csv("districts.csv")  # one row per district, sampled or not

direct = (
    sample.estimation.mean("income", by="district")
    .to_polars()
    .with_columns(var_direct=pl.col("se") ** 2)  # fh() takes the variance, not the SE
)

result = AreaLevel(direct).fh(
    y="est",
    x=["urban", "hhsize", "educ"],
    area="district",
    variance="var_direct",
    pop_data=districts,  # its unsampled districts are predicted too
)
print(result)  # a rounded summary: coefficients, variance components, findings

estimates = result.to_polars("predictions")  # area, pred, mse, cv, lci, uci, in_sample
checks = result.to_polars("findings")  # model checks that failed, with a hint each
```

## Getting numbers out

`result.to_polars()` without an argument returns the model coefficients. The
small area estimates are `result.to_polars("predictions")`:

| Column | Meaning |
| ------ | ------- |
| `area` | the area id, in the type of the user's column |
| `pred` | the estimate |
| `mse` | its mean squared error; the standard error to report is `sqrt(mse)` |
| `cv` | `sqrt(mse) / pred`, a fraction: 0.12 is 12% |
| `lci`, `uci` | 95% interval, `pred ± 1.96 sqrt(mse)` |
| `indicator` | the indicator, for `ebp` |
| `in_sample` | `False` when the area has no sample: a prediction from the covariates only |

Never copy numbers from the printed summary. All frames are polars.

## Rules

1. Start from design-based direct estimates made with svy, not from raw means.
   Estimate them with `by=<area>` on the full sample.
2. Covariates come from a census or administrative source that covers every
   area, not from the survey itself: the models take them as known without
   error.
3. Give every area to predict in `pop_data`. An area in neither frame is
   missing from the results without a message.
4. Report each estimate with its CV or `sqrt(mse)`, and say which areas have
   `in_sample = False`.
5. Compare the estimates with the direct ones before reporting them (see
   [results.md](results.md)).
6. Report warnings and findings to the user. Do not silence them, or drop areas
   and covariates to make them go away.
7. Pass `rng=` whenever something is simulated (`ebp`, any bootstrap MSE), so
   the numbers can be reproduced.
8. The models predict means, not totals. For a total, multiply the mean by the
   area's known population size, and its MSE by the square of that size.

## Common wrong names

| Not this | This |
| -------- | ---- |
| `svy.sae`, `sample.sae` | `from svy_sae import AreaLevel, UnitLevel` |
| `FayHerriot(...)`, `EblupAreaModel(...)` | `AreaLevel(direct).fh(...)` |
| `EblupUnitModel(...)`, `EbpUnitModel(...)` | `UnitLevel(survey).eblup(...)`, `.ebp(...)` |
| `AreaLevel(sample)`, `UnitLevel(sample)` | `AreaLevel(<polars frame of direct estimates>)`, `UnitLevel(sample.data)` |
| `vardir=`, `se=`, `domain=`, `formula=` | `variance=`, `area=`, `y=` with `x=[...]` |
| `variance="se"` | a column with the squared SE; no error tells them apart |
| `B=`, `L=`, `seed=` | `n_reps=`, `n_mc=`, `rng=` |
| `threshold=` in `ebp` | `indicators=Indicator.FGT(line=...)` |
| `result.predictions`, `result.to_polars()` for the estimates | `result.to_polars("predictions")` |

These files match the installed svy-sae. Where memory disagrees, trust them,
then the docstrings: `help(AreaLevel.fh)`, `help(UnitLevel.ebp)`.
