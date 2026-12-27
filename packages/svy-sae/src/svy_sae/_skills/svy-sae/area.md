# `AreaLevel`: Fay-Herriot models

If you have not read [SKILL.md](SKILL.md), read it first: it helps choose the
model, shows how to get the estimates out and states the rules.

The examples assume two polars DataFrames: `survey`, with columns `stratum`,
`cluster`, `weight`, `district`, `region`, `income` and `poor` (0/1), and
`districts`, one row per district of the country with `district`, `region`,
`n_hh` (its number of households), `urban`, `hhsize` and `educ`. Replace them
with the user's own names.

```python
import polars as pl
import svy

from svy_sae import AreaLevel, ArcsinTransform, Benchmark, LogitTransform, LogTransform
from svy_sae import smooth_variance

sample = svy.Sample(survey, svy.Design(stratum="stratum", psu="cluster", wgt="weight"))
```

## Direct estimates

`AreaLevel` takes one row per area: the direct estimate, its sampling variance
and, if they are not in `pop_data`, the covariates.

```python
direct = (
    sample.estimation.mean("income", by="district")
    .to_polars()
    .with_columns(var_direct=pl.col("se") ** 2)
)
```

- `variance=` is the squared SE on the original scale, also with a
  transformation. Passing the SE raises nothing and gives wrong estimates.
- svy's table already has a column `variance`, which holds the name of the
  variance method (`"Taylor"`). Give the squared SE another name.
- For a proportion, use `estimation.mean` on the 0/1 column: one row per area.
  `estimation.prop` returns a row per level.
- With few PSUs per area these variances are unstable, and a variance of zero
  makes `fh` keep the direct estimate unchanged with an MSE of zero. Smooth them
  first (below).

## Fitting

```python
model = AreaLevel(direct)
result = model.fh(
    y="est",
    x=["urban", "hhsize", svy.Cat("region", ref="North")],
    area="district",
    variance="var_direct",
    pop_data=districts,
)
result.to_polars("predictions")
```

- `x` takes numeric columns and `svy.Cat(column, ref=level)`; `x=[]` fits an
  intercept only. An intercept is always included.
- `pop_data` has one row per area to predict. Covariates missing from the data
  are read from it, and its areas without a direct estimate get the regression
  prediction (`in_sample = False`). Without it, the covariates must be in the
  data and only those areas are predicted. `result.area_match` shows how the
  area ids of the two frames matched: check it.
- Nulls raise. `drop_nulls=True` leaves those areas out: name them to the user.
- `method="reml"` is the default; use `"ml"` to compare models with different
  covariates.
- `tol=` and `max_iter=` control the optimizer; `progress_bar=False` turns off
  the bootstrap's progress bar.

## MSE

| `mse=` | Use it |
| ------ | ------ |
| `"analytical"` (default) | almost always: Prasad-Rao, or its second-order counterpart under a transformation |
| `"bootstrap"` | when benchmarking, with a `"naive"` back-transformation, or when a warning about the analytical MSE suggests it |
| `"double_bootstrap"` | few areas (about 20): corrects part of the bootstrap's bias, takes about twice as long |

```python
boot = result.refit(mse="bootstrap", n_reps=1000, rng=1)
```

When the area variance is estimated at zero, a bootstrap MSE is likely too small
and svy-sae warns; without a transformation or a benchmark, use the analytical
one there.

## Smoothing the sampling variances

`smooth_variance` fits a model of the direct variances on area characteristics
and adds the predicted ones as `variance_smoothed`.

```python
poverty = sample.estimation.mean("poor", by="district").to_polars()
poverty = poverty.join(districts, on="district").with_columns(
    log_n=pl.col("n").log(),
    # Rounding leaves about 1e-18 where the variance is zero.
    se=pl.when(pl.col("se") > 1e-10).then("se"),
)
smoothed = smooth_variance(poverty, x=["log_n", "educ"], se="se", df="df")
smoothed.select("district", "se", "variance_smoothed")
```

- Give `variance=` or `se=`, not both. Areas with a zero or null variance are
  predicted from the model.
- `method="gamma"` is the default; `"loglinear"` and `"loglinear_ratio"` fit
  the log variance.
- Use the smoothed column for every area, and say so in the report.

## Transformations

| `transformation=` | For | Notes |
| ----------------- | --- | ----- |
| `"log"`, `LogTransform()` | positive, skewed estimates such as mean income | |
| `"arcsin"`, `ArcsinTransform(eff_size=)` | proportions, 0 and 1 included if `eff_size=` names a column of effective sample sizes | with `eff_size`, `variance=` is still required but not used in the fit |
| `"logit"`, `LogitTransform()` | proportions strictly between 0 and 1 | |

Estimates and MSEs come back on the original scale. The default
back-transformation, `"bc"`, corrects its bias; keep it unless the user asks for
another.

```python
model.fh(
    y="est",
    x=["urban", "hhsize", "educ"],
    area="district",
    variance="var_direct",
    pop_data=districts,
    transformation=LogTransform(),
)

overall = sample.estimation.mean("poor", deff="wr").to_polars()
rates = smoothed.with_columns(n_eff=pl.col("n") / overall["deff"].item())
AreaLevel(rates).fh(
    y="est",
    x=["urban", "educ"],
    area="district",
    variance="variance_smoothed",
    pop_data=districts,
    transformation=ArcsinTransform(eff_size="n_eff"),
)
```

## Benchmarking

`Benchmark` makes the estimates of each group add up to a published figure: the
size-weighted mean of its areas equals the target. It needs a bootstrap MSE.

```python
regions = sample.estimation.mean("income", by="region").to_polars()
shares = survey.group_by("district").agg(w=pl.col("weight").sum())

benchmarked = AreaLevel(direct.join(shares, on="district", how="left")).fh(
    y="est",
    x=["urban", "hhsize", "educ"],
    area="district",
    variance="var_direct",
    pop_data=districts,
    benchmark=Benchmark(
        targets=regions,  # a number, a {group: target} dict, or a frame
        by="region",
        value="est",  # inferred when `targets` has two columns
        pop_size="n_hh",
        est_size="w",  # the targets are estimates from this survey
        method="ratio",  # or "difference", which adds instead of multiplying
    ),
    mse="bootstrap",
    rng=1,
)
benchmarked.to_polars("benchmark")  # group, target, before, change
```

- Every area of a group must be predicted, so pass `pop_data` with all of them.
- `pop_size`, `by` and `est_size` are read from `pop_data` and `data` by
  default; pass `data=` (and optionally `area=`) to read them from a separate
  frame.
- Leave out `est_size` when the targets are known totals.
- A number as `targets`, without `by`, benchmarks all areas to one figure.
- `result.diagnostics.calibration(...)` takes `targets`, `data`, `area`,
  `pop_size`, and optionally `by` and `value`, and only reports the gap between
  the estimates and the targets.

## Choosing covariates and checking areas

```python
sw = model.stepwise(
    y="est",
    x=["urban", "hhsize", "educ", svy.Cat("region")],
    area="district",
    variance="var_direct",
    pop_data=districts,
    criterion="bic",  # or "aic", "kic"
)
print(sw)
sw.to_polars()  # every distinct model evaluated, with its id, criteria and sigma_u2
final = sw.fh()  # fits the winning model with REML; pass mse=, model=, top=, etc.

model.influence(
    y="est", x=sw.terms, area="district", variance="var_direct", pop_data=districts
)  # one row per influential area: how much the fit changes without it
```

`stepwise` fits by ML and keeps every evaluated model (`sw["m0"]`, `sw.best()`,
`sw.top(3)`). Call `sw.fh()` to fit the winner, `sw.fh(model="m2")` for a
specific ID, or `sw.fh(top=3)` for a list of fits to pass to `compare(*fits)`.
Start from covariates with a reason to be related to the outcome, and check the
final fit as in [results.md](results.md).
