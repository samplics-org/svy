# `UnitLevel`: EBLUP and EBP

If you have not read [SKILL.md](SKILL.md), read it first: it helps choose the
model, shows how to get the estimates out and states the rules.

The examples assume three polars DataFrames: `survey`, one row per sampled
household with `hh_id`, `district`, `region`, `weight`, `income`, `urban`,
`hhsize` and `educ`; `census`, one row per household of the country with the
same columns except `weight` and `income`; and `districts`, one row per district
with the census means of the covariates and `n_hh`, its number of households.
Replace them with the user's own names.

Both methods fit a linear model with one random effect per area. The covariates
must have the same name, definition and coding in the survey and the census.

```python
import numpy as np
import polars as pl
import svy

from svy_sae import Indicator, UnitLevel

model = UnitLevel(survey)  # for a svy Sample, its .data
```

## `eblup`: area means

```python
means = model.eblup(
    y="income",
    x=["urban", "hhsize", "educ"],
    area="district",
    pop_data=districts,
    pop_size="n_hh",
)
means.to_polars("predictions")

from_census = model.eblup(
    y="income", x=["urban", svy.Cat("region")], area="district", pop_data=census
)
```

- `pop_data` is one row per area with the population means of the covariates and
  `pop_size=` naming its size, or one row per population unit without
  `pop_size`. The two give the same estimates.
- With area means, a category enters as the share of each level, in columns named
  like `region_South`.
- `mse=` is `"analytical"` (default), `"bootstrap"` or `"double_bootstrap"`; the
  last corrects part of the bootstrap's bias when there are few areas.
- The outcome is not transformed. For a skewed one such as income, check the
  findings; `ebp` with the mean as the indicator is the alternative.

## `ebp`: poverty, inequality and other indicators

`ebp` fits the model on a transformed scale, simulates the outcome of every
census unit `n_mc` times and averages each indicator over the simulations.

```python
poverty = model.ebp(
    y="income",
    x=["urban", "hhsize", "educ"],
    area="district",
    pop_data=census,
    transformation="log",
    # line is the poverty line, in the units of y.
    indicators=[Indicator.FGT(line=400), Indicator.MEAN],
    n_reps=100,
    rng=1,
    progress_bar=False,
)
headcount = poverty.to_polars("predictions").filter(
    pl.col("indicator") == str(Indicator.POVERTY_HEADCOUNT)
)
```

- `pop_data` must have one row per census unit, because the indicators describe
  the distribution within each area. One row for every area raises an error, or a
  warning with `predictor="eb"`. With area means only, use `eblup` with `pop_size=`.
- `Indicator.FGT` gives the Foster-Greer-Thorbecke measures at one line: the headcount
  (`alpha=0`), the gap (1) and the severity (2), all three by default. Any other
  `alpha` from 0 up works too.
- For several lines pass one `Indicator.FGT` per line. Names must be unique, so give
  the others a `label=`, one per `alpha`:
  `Indicator.FGT(line=200, alpha=0, label="Extreme poverty")`.
- `line` can be a function of the sampled outcomes, for a relative line:
  `lambda y: 0.6 * np.median(y)`. It is unweighted; compute a weighted line with
  svy and pass the number. The MSE takes the line as known either way.
- The other indicators are `Indicator.MEAN`, `MEDIAN`, `GINI` and `QSR`. The
  `Indicator.POVERTY_*` members only name rows of the results.
- `transformation` is `"boxcox"` (default, lambda estimated from the data),
  `"log"` or `"none"`. For the mean and other unbounded indicators prefer
  `"log"`: under Box-Cox their MSE can be unstable. Zero or negative outcomes
  raise; `transform_shift=` adds a constant first.
- The MSE is a bootstrap, and takes most of the time. Use `n_reps=0` while
  developing (the MSE is then null) and 100 or more for results. With
  `mse="double_bootstrap"` use about 1000.
- Averages of indicators across areas need the areas' population sizes as
  weights, and their MSE is not the average of the MSEs.

A custom indicator is a function written with `jax.numpy` that returns one value
per area; its name labels the rows:

```python
def share_above_1000(y, mask, n):
    # y: one row per area, padded to the largest; mask is 1 for real units.
    return ((y > 1000) * mask).sum(axis=1) / n


model.ebp(
    y="income",
    x=["urban", "hhsize", "educ"],
    area="district",
    pop_data=census,
    transformation="log",
    indicators=[share_above_1000],
    n_reps=0,
    rng=1,
)
```

A function that returns several values gives them as a tuple of arrays, and
`Indicator.Custom` names them, one label per array:

```python
import jax.numpy as jnp


def tails(y, mask, n):
    p = jnp.nanquantile(jnp.where(mask > 0, y, jnp.nan), jnp.array([0.1, 0.9]), axis=1)
    return p[0], p[1]


model.ebp(
    y="income",
    x=["urban", "hhsize", "educ"],
    area="district",
    pop_data=census,
    transformation="log",
    indicators=["gini", Indicator.Custom(tails, label=["p10", "p90"])],
    n_reps=0,
    rng=1,
)
```

## Arguments of both

```python
weighted = model.eblup(
    y="income",
    x=["urban", "hhsize", "educ"],
    area="district",
    pop_data=census,
    weights="weight",
)
kept = model.eblup(
    y="income",
    x=["urban", "hhsize", "educ"],
    area="district",
    pop_data=census,
    predictor="eb",
    unit_id="hh_id",
)
```

- `weights=` protects against a sample whose selection depends on the outcome
  beyond the covariates. With `ebp` it needs `transformation="log"` or `"none"`.
  Compare with the unweighted fit and report large differences.
- `predictor="ceb"` (default) predicts every census unit, so the sampled units
  need not be identified in the census. `"eb"` keeps the observed outcomes of
  the sampled units: pass `unit_id=`, a column that identifies units in both
  frames. Without it, unit-level `pop_data` must hold only units outside the
  sample.
- `method="reml"` is the default; use `"ml"` to compare models with different
  covariates. In `ebp` with `"boxcox"`, also give the fits the same `boxcox_param=`.
- `drop_nulls=True` drops rows with nulls; otherwise they raise.
- Areas of `pop_data` without sampled units are predicted from the covariates
  (`in_sample = False`). A sampled area missing from `pop_data` is not predicted
  under `"ceb"`.
- The first call compiles the model and takes a few seconds more. To compile
  ahead of time, call `svy_sae.warmup()`.

## Choosing covariates

```python
sw = model.stepwise(
    y="income",
    x=["urban", "hhsize", "educ", svy.Cat("region")],
    area="district",
    transformation="log",
    criterion="bic",
)
print(sw)
sw.to_polars()  # every distinct model evaluated, with its id, criteria, sigma_u2 and sigma_e2
selected_ebp = sw.ebp(pop_data=census, indicators=[Indicator.MEAN], n_reps=0, rng=1)
```

`stepwise` fits nested-error LMMs by ML (no simulation or bootstrap) and keeps
every evaluated model (`sw["m0"]`, `sw.best()`, `sw.top(3)`). Call `sw.eblup(...)`
(when `transformation="none"`) or `sw.ebp(...)` to fit the winner, a specific
`model="m2"`, or `top=3` candidates to pass to `compare(*fits)`. Under
`transformation="boxcox"`, pass a fixed `boxcox_param=` so ML likelihoods
compare on the same scale.
