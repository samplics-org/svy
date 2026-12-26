# Results: tables, checks, comparisons

If you have not read [SKILL.md](SKILL.md), read it first. `fh`, `eblup` and `ebp`
return the same type of object, `SAEResults`.

The examples assume the polars DataFrames `direct`, `districts` and `survey` of
[area.md](area.md) and [unit.md](unit.md).

```python
import polars as pl

from svy_sae import AreaLevel, UnitLevel, compare

result = AreaLevel(direct).fh(
    y="est",
    x=["urban", "hhsize", "educ"],
    area="district",
    variance="var_direct",
    pop_data=districts,
)
```

## Tables

`result.to_polars(component)`:

| `component` | Rows |
| ----------- | ---- |
| `"predictions"` | the estimates: one row per area, indicator and period |
| `"fixed"` (default) | coefficients |
| `"variance_components"` | variance components and correlations |
| `"diagnostics"` | one row per area; with `fh`, `direct`, `synthetic`, `gamma`, `resid_std`, `cooks_d` |
| `"units"` | one row per sampled unit, with residuals; `eblup` and `ebp` only |
| `"tests"` | normality, R², correlations of the residuals, variance inflation factors |
| `"findings"` | checks that failed at the default thresholds |
| `"benchmark"` | targets and changes, after benchmarking |
| `"neighbors"` | pairs behind the proximity, for `SAR` |

Spatial and panel fits have no `"diagnostics"`, `"tests"`, `"findings"` or plots:
asking for them raises.

`result.component("area").est` is the area variance, and
`result.component("residual").est` the unit-level one.

## Checks before reporting

```python
checks = result.findings(cv_max=0.2, alpha=0.05)  # code, level, title, detail, hint
for row in checks.iter_rows(named=True):
    print(row["code"], row["title"], row["detail"])

table = result.to_polars("diagnostics").filter("in_sample")
table.select("area", "direct", "pred", "direct_cv", "cv", "gamma")
```

| Finding | Meaning |
| ------- | ------- |
| `SAE_SIGMA_U_BOUNDARY` | the area variance is close to zero: the estimates are almost the regression predictions |
| `SAE_BIAS_VS_DIRECT` | the estimates differ from the direct ones by more than their errors explain |
| `SAE_NO_CV_GAIN` | areas where the model is no more precise than the direct estimate |
| `SAE_HIGH_CV` | areas with a CV above `cv_max` |
| `SAE_NONNORMAL_RESIDUALS`, `SAE_NONNORMAL_AREA_EFFECTS` | the normality test fails; a transformation may help |
| `SAE_RESIDUAL_PATTERN` | the residuals are correlated with the fit or a covariate |
| `SAE_INFLUENTIAL_AREAS` | areas that change the fit; with `fh`, see `AreaLevel.influence` |
| `SAE_COLLINEARITY` | covariates that explain each other |
| `SAE_BENCHMARK_LARGE` | groups changed by more than 10% by benchmarking |

- `gamma` is the weight of the direct estimate: near 1 the area keeps it, near 0
  it takes the regression prediction.
- `cv_max` has no official value: ask the user for the publication rule.
- With thousands of units, the normality test of unit residuals rejects small
  departures: look at `plots.qq("residual")` before changing the model.
- No finding does not prove that the model is right. Also compare the estimates,
  aggregated with the population sizes, with the direct estimates of larger
  regions (`result.diagnostics.calibration`).

## Comparing fits

```python
ml = result.refit(method="ml")
smaller = ml.refit(x=["educ"])
compare(ml, smaller, labels=["three", "one"])  # aic, bic, kic, mean_cv, n_findings, ...
compare(ml, smaller, labels=["three", "one"], by="area")  # estimates side by side
```

- `refit(**changes)` repeats the call with some arguments changed.
- `compare` leaves the criteria null, with a warning, when the likelihoods are not
  comparable: other data or scale, REML and ML mixed, or REML with different
  covariates. Use `method="ml"` to compare covariates.
- A smaller mean CV alone does not make a model better.

## Plots

```python
ax = result.plots.model_vs_direct()
ax.figure.savefig("model_vs_direct.png")
result.plots.cv()  # direct and model CVs
result.plots.qq("area")

unit = UnitLevel(survey).eblup(
    y="income", x=["urban", "educ"], area="district", pop_data=districts, pop_size="n_hh"
)
unit.plots.residuals()
```

Each returns the matplotlib `Axes`. For all fits: `qq`, `residuals`, `cooks`,
`compare(other)`. For `fh` only: `model_vs_direct`, `cv`, `shrinkage` and
`benchmark`.

## Saving

Write the tables: `result.to_polars("predictions").write_csv(...)`.
`result.to_dict()` gives the whole result as plain Python values.
