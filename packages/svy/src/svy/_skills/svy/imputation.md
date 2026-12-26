# `sample.imputation`: item nonresponse and plausible values

If you have not read [SKILL.md](SKILL.md), read it first: it maps the namespaces
to files, shows how to get numbers out of results and states the rules.

The examples assume a polars DataFrame `data` with columns `region`,
`stratum`, `cluster`, `weight`, `sex`, `age`, `income`, `educ` and `employed`.
Replace them with the survey's own names.

```python
import svy

sample = svy.Sample(data, svy.Design(stratum="stratum", psu="cluster", wgt="weight"))
```

## Methods

| Method | Purpose |
| ------ | ------- |
| `declare(y, *, y_imputed=, method=, y_flag=)` | register columns that arrive already imputed (e.g. plausible values, external MI) |
| `impute(y, *, method=, x=, cells=, ...)` | impute missing values of `y`; adds `<y>_imp*`, `<y>_flag` and a record |
| `detach(y=None)` | remove imputation record(s) without deleting data columns |
| `records` | tuple of `Imputed` records tracked on the sample |

All methods are experimental and return a new `Sample` unless `inplace=True`.
Impute once the final weights are in place: every imputer is design-weighted.

## Declaring pre-imputed columns (plausible values / external MI)

When the data arrive with several completed versions of a variable (PIAAC/PISA
plausible values, or public-use MI columns), declare them once and use the
declared name in `estimation`, `categorical` and `glm`. Do not average the
columns or analyze only one: both understate the standard error.

```python
declared = sample.wrangling.mutate(
    {
        "income_1": svy.col("income"),
        "income_2": svy.col("income") * 1.02,
        "income_3": svy.col("income") * 0.99,
    }
).imputation.declare("income_mi", y_imputed="income_{}", method="plausible_values")

mi_mean = declared.estimation.mean("income_mi", by="sex")
mi_mean.to_polars()  # est, se, lci, uci, cv, df, fmi, n
declared.categorical.ttest("income_mi", group="sex")
declared.glm.continuous("income_mi", x=["age", svy.Cat("sex")])
declared.imputation.records
```

- `y_imputed` accepts a pattern with `{}` wherever the 1-based imputation number
  sits (e.g. `"PV{}MATH"`, `"PVLIT{}"`, `"income_{}"`) or an explicit list of at
  least two column names. Pattern numbers must run from 1 without gaps.
- `method` is optional metadata (`"plausible_values"`, `"regression"`,
  `"hotdeck"`, `"knn"`, `"pmm"`, `"chained_equations"`, `"other"`); case- and
  separator-insensitive aliases (`"pv"`, `"pvs"`, `"mice"`, `"fcs"`, `"hot_deck"`,
  `"k_nn"`, `"k_nearest_neighbor"`, `"predictive_mean_matching"`) are accepted.
- svy runs each analysis once per imputation (Taylor or `method="replication"`)
  and combines them with Rubin's rules and Barnard–Rubin degrees of freedom
  (`to_polars()` adds `fmi`). Variables used together must have the same number
  of imputations and are matched by position.

## Imputing missing values

`impute()` leaves `y` untouched and writes `<y>_imp` (or `<y>_imp1..m` when
`n_imputations > 1`) plus a boolean `<y>_flag` column. Pass `y_imputed=` /
`y_flag=` to override the default names (with `{}` for the 1-based number when
`n_imputations > 1`, e.g. `y_imputed="PV{}INC"` or `"inc_{}_imp"`).

| `method` | What it does | Types | `n_imputations > 1` |
| -------- | ------------ | ----- | ------------------- |
| `"mean"` | weighted cell mean | numeric | no |
| `"ratio"` | weighted cell ratio on one non-negative `x` | numeric | no |
| `"regression"` | weighted linear fit on `x` per cell (`add_residual=True` draws a weighted residual) | numeric | yes (adds residual) |
| `"hotdeck"` | weighted random donor from the cell | any | yes |
| `"knn"` | weighted draw among `n_donors` (default `5`; pass `1` for 1-NN) closest respondents on standardized `x` | any | yes (MI SEs can slightly understate) |
| `"pmm"` | predictive mean matching: weighted draw among `n_donors` (default `5`) closest regression predictions | numeric | required (`>= 2`) |

Common aliases (`"hot_deck"`, `"k_nn"`, `"k_nearest_neighbor"`,
`"predictive_mean_matching"`) are normalized automatically; `"nn"` is not
aliased. Use `where=` to restrict imputation to eligible rows (structural nulls
outside `where=` stay null).

```python
with_missing = sample.wrangling.mutate(
    {"pay": svy.when(svy.col("age") < 30).then(None).otherwise(svy.col("income"))}
)

mi = with_missing.imputation.impute(
    "pay", method="pmm", x=["age", svy.Cat("sex")], n_imputations=5, rng=1
)  # adds pay_imp1..pay_imp5 and pay_flag
mi.estimation.mean("pay", by="sex")
mi.glm.continuous("pay", x=["age", svy.Cat("region")])
```

## Single imputation: Taylor vs replication, re-imputing and detaching

- **Taylor variance (`n_imputations=1`):** works for `estimation`, `categorical`
  (`tabulate`, `ttest`, `ranktest`) and `glm` (`continuous`, `binary`, `count`)
  after `"mean"`, `"ratio"`, `"regression"` or `"hotdeck"` (Fay 1991; Shao &
  Steel 1999). Shares, quantiles and domains of model-imputed values, chained
  imputations, `"knn"`, `ordinal` and `multinomial` raise
  `IMPUTATION_NEEDS_REPLICATION` and need `method="replication"` (bootstrap, BRR
  or SDR; jackknife is invalid for `"knn"` and restricted for random imputers).
- **Re-imputing `y`:** `on_existing` (`"warn"` default, `"error"`, `"ignore"`)
  controls replacing an existing imputation record of `y` (`IMPUTATION_REPLACED`).
  Unrelated existing columns always raise `OUTPUT_COLUMN_EXISTS`.
- **Comparing strategies:** fork the sample (`s_hd = sample.imputation.impute(...)`,
  `s_reg = sample.imputation.impute(...)`) so each strategy keeps automatic
  imputation variance on `"pay"`.
- **Naive vs complete-case:** naming the completed column directly (`"pay_imp"`,
  `"PVLIT1"`) runs a naive analysis without imputation variance; `detach("pay")`
  drops the record so `"pay"` is analyzed as its raw incomplete column.
- **Weighting guards:** `poststratify()`, `rake()` and `calibrate()` refuse
  recorded imputed variable names (`IMPUTATION_NOT_COMBINED`); passing a
  completed column (`"pay_imp"`) runs and warns `IMPUTED_AUXILIARY`.

```python
single = with_missing.imputation.impute("pay", method="hotdeck", cells="sex", rng=1)
single.estimation.mean("pay", by="sex")
single.categorical.ttest("pay", group="sex")
single.glm.continuous("pay", x=["age", svy.Cat("sex")])

boot = with_missing.weighting.create_bs_wgts(n_reps=20, rng=1)
knn_imp = boot.imputation.impute("pay", method="knn", x=["age", svy.Cat("sex")], rng=1)
knn_imp.estimation.mean("pay", method="replication")

replaced = single.imputation.impute(
    "pay", method="regression", x=["age", svy.Cat("sex")], on_existing="ignore"
)

detached = single.imputation.detach("pay")
detached.estimation.mean("pay", drop_nulls=True)  # complete-case on raw pay
```
