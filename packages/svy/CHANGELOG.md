# Changelog

All notable changes to **svy**, the Python package for design-based analysis of complex survey data — means, totals, ratios, proportions, regression, weighting, and sample selection — are recorded here. 0.x releases follow [Semantic Versioning](https://semver.org/); from 2026.0, releases use calendar versions, `YYYY.MINOR`, where the year names the API generation, not the release date: only a new year (`2027.0`) may break code, and a rename or removal is announced by a `DeprecationWarning` during the year before it. The layout follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Companion packages track their own changes: [`svy-io`](../svy-io/CHANGELOG.md) (SAS/SPSS/Stata I/O) and [`svy-rs`](../svy-rs/CHANGELOG.md) (internal Rust extension).

## [Unreleased]

### Added

- **`sample.meta.write()` and `sample.meta.read()` keep the labels in a CSV file.** The file has three columns, `variable`, `code` and `label`; a row with an empty `code` holds the variable label, and the others hold the value labels. It opens in Excel with its accents, and a codebook typed there can be read back, with `,` or `;` between the columns. Codes take the type of their column in the data, so `1.0` is read as `1` and `TRUE` as `True`, while `01` stays `01` in a text column. Labels the file lacks are kept. Variables the data lacks are skipped, and one warning lists them, so a misspelled name is noticed. Value labels in the file replace all those of the variable, and the scheme it used. An empty label, or the same code twice for a variable, raises an error that names both, and no label is changed. `write_parquet()` still keeps data, labels and design in one file.
- **`svy.io.read_stata(user_missing=True)` keeps the reasons for missing answers.** Stata's missing values `.a` to `.z` are read as the codes its value labels use for them, 2147483622 to 2147483647, so `prop()` shows "don't know" or "refused" beside the answers. A missing value the file gives no label is labeled `.a`, `.b` and so on. The plain `.` is still a null, and so is every kind of missing value by default. The codes are ordinary numbers, so set them to null before a mean or a model: `svy.when(svy.col("age") >= 2147483622).then(None).otherwise(svy.col("age"))`. Dates cannot hold a code: their missing values are read as nulls, with the warning `IO_MISSING_CODES_NOT_KEPT`. `write_stata()` writes the labeled codes back as `.a` to `.z`, without their labels.
- **`sample.meta.user_missing` lists the codes a file declares as missing.** `read_spss()` and `sample.meta.import_labels()` fill it from the SPSS file, for example `{"q5": {"na_values": [9.0], "na_range": None}}`, and `read_stata(user_missing=True)` gives the range of the codes it keeps. It is read-only and stays with the variable when it is renamed or saved with `write_parquet()`. In an analysis variable, a 9 still in the data counts as the number 9; in a design column, it raises an error. It is only as complete as the file, and many files label a code "Refused" without declaring it as missing.
- **`create_sdr_wgts()` warns when a PSU holds more than one row.** SDR compares neighboring rows and does not use the PSUs, so on a clustered sample its standard errors are usually too small. The warning is `PSU_IGNORED_IN_REPLICATES`; the weights are unchanged.

### Changed

- **`print()` and notebook cells show labels in a readable form.** `sample.meta.value_labels["happy"]` shows one label per line, with the codes aligned and in numeric order, even when the file stores them as text. `sample.meta.value_labels` shows the number of variables with value labels and the first five names. `sample.meta.var_labels` shows the first ten variables with their labels. Before, each was shown as one long dictionary. `repr()` still returns the dictionary, and the mappings are unchanged.
- **The agent skill points to `svy-sae` for small area estimation.** `svy-skills` installs the skill of `svy-sae` too, from the release that ships one.

### Fixed

- **PPS selection raises an error when it would take a unit whose size is zero or negative.** When `n` was at least the number of units in a stratum, `pps_sys()`, `pps_brewer()` and `pps_rs()` with `certainty_threshold=` took every unit with probability 1, including units with a zero or negative size. The warning `SELECTION_MOS_NONPOSITIVE` said that those units would never be drawn. `pps_murphy()` did the same in a stratum of two units. They now raise `METHOD_NOT_APPLICABLE`, as they already did for a smaller `n`. A stratum where every size is positive is still taken whole. Needs the next `svy-rs` release.
- **Codes for missing values are no longer used as weights, strata or PSUs.** With `read_spss(user_missing=True)` or `read_stata(user_missing=True)`, a code that the file declares as missing stays in the data as a number. When it was in a design column, estimates used it, with no error or warning: a weight of 99 that means "not available" counted as 99. Estimates, tables, models, weighting, `describe(weighted=True)`, `combine_samples()`, `impute()` and sample selection now raise `MISSING_VALUES`, as they already did for most nulls, and the message lists the columns, the codes and the number of rows. Remove these rows, or write a corrected column under a new name and use it in the design. If the code is a real value, such as a stratum for "region unknown", use a copy of the column. Samples with no declared codes in their design columns give the same results as before.
- **Weighting methods raise an error when a weight is missing or infinite.** One null weight made `standardize()`, and `normalize()` and `poststratify()` with `shares=`, return NaN for other rows too, with no error or warning, and some rows kept their old weight. `adjust()` returned NaN for all the respondents of a cell when the missing weight was that of a nonrespondent. With an infinite weight, `normalize()` set the finite weights to 0. Other calls returned NaN for that row only, or stopped with a message such as "current sum is 0". Every method now raises `MISSING_VALUES` and names the column, even when `where=` leaves the row out. Replicate weights are checked too, unless `ignore_reps=True`. `create_brr_wgts()`, `create_jk_wgts()`, `create_bs_wgts()` and `create_sdr_wgts()` raise the same error unless `drop_nulls=True`; they returned missing replicate weights for these rows. Fill the missing weights or remove the rows first.
- **`write_spss()` declares missing codes again.** After `read_spss(user_missing=True)`, the file written back did not say that 9 meant missing, so SPSS read it as a valid answer. A declaration that no longer fits its column, such as a number on a column now holding text, is left out with the warning `IO_MISSING_CODES_NOT_KEPT`.
- **`read_spss()` reads date columns that declare missing codes.** A single code stopped the read with `IO_READ_FAILED`. A range kept the declared dates as valid values and could turn valid dates into nulls, with no warning. With the range 1582-10-14 to 1900-01-01, 2020-01-01 became null and 1900-01-01 stayed. Only the declared dates are now null; with `user_missing=True` they stay as dates. `sample.meta.user_missing` lists their codes in seconds from 1582-10-14, as SPSS stores them, and `write_spss()` declares them again. Needs the next `svy-io` release.
- **`sample.meta.import_labels()` takes value labels for a variable that uses a catalog scheme.** It raised `LABEL_SOURCE_CONFLICT`, after the variables before it had already changed. The imported value labels now replace the scheme, as with `set_value_labels()`; a variable with no value labels in the import keeps its scheme.
- **`tabulate()` shows text codes as the column holds them.** In a text, Categorical or Enum column, a code such as `"01"` was shown as `1`, its label was not found, and `crosstab()` could leave its estimate empty. In a column with both `"01"` and `"1"`, two rows were named `1`. If that column was an imputed variable, the numbers were wrong too. With several imputations, the two codes were combined as one, which changed the estimates and the Rao-Scott test. With a single imputation by `impute()`, one code was given the standard error of the other. A text column that holds `"1.0"` now shows `1.0`; numeric columns still show `1`.
- **`crosstab()` gives each level its own estimates and label.** When two codes had the same label, such as `"01"` and `"1"` both labelled `One`, a one-way table showed the same estimate for both, and a two-way table raised a polars `ComputeError`. The code is now added to a shared label: `One (01)` and `One (1)`. Estimates were empty for some numeric levels, such as `0.1` in a Float32 column, `0.00001`, or `1.00` in a Decimal column; `to_polars()` raised a `TypeError` on these tables, and `print()` listed these levels out of order. After `style(use_labels=False)`, `crosstab(use_labels=True)` showed codes instead of labels.
- **`contrast()` raises an error when several levels share the label it is given.** When two codes had the same label, such as `1` and `2` both labelled `Yes`, a contrast written with `Yes` used only the last of them, with no warning, so the estimate could be wrong. It now raises `CONTRAST_KEY_AMBIGUOUS`, and the message lists the levels. Use their codes, or the names `Yes (1)` and `Yes (2)`, which `keys(labels=True)` now returns and `contrast()` accepts. A label that only one level of the result has is still accepted. Any other key that matches several estimates raises the same error, in place of `CONTRAST_UNKNOWN_KEY`.
- **`contrast()` adds the coefficients when a dict names the same estimate twice.** With code `2` labelled `Two`, `{2: 1, "Two": 1}` counted the estimate once: the second coefficient replaced the first, with no warning, so the estimate and its standard error were wrong. The dict now gives the same result as `estd(2) + estd("Two")`. Correlation and covariance pairs written in both orders, and the coefficients of `multinomial()` models, had the same problem.
- **`contrast()` raises an error when two contrasts have names that are the same as text.** In `{1: {2: 1}, "1": {3: 1}}`, the names `1` and `"1"` are both shown as `1`, and only the last contrast was returned, with no warning. It now raises `CONTRAST_INVALID_SPEC`, and the message lists the names. Contrasts of model coefficients, from `sample.glm`, had the same problem.
- **The label of `"1"` is no longer shown for `"01"` when a result lists both.** In a text column with labels `{"1": "One"}`, both codes were shown as `One`, in estimates, tables, tests and models. A contrast written with the label could use the row of the other code. Only `"1"` is now shown as `One`. In a result that lists `"01"` but not `"1"`, `"01"` still takes the label of `1`. Estimates also printed a text code without a label, such as `"02"`, as `2` when the variable had other labels; they now print `02`.
- **`print()` shows value labels that include one for `None`.** `print(sample.meta.value_labels["v"])` raised a `TypeError` after `set_value_labels({"v": {True: "Yes", None: "Missing"}})`. The label for `None` is now listed after the numeric codes.
- **`str()` of a result returns its text in Jupyter notebooks.** It returned an empty string and displayed the result instead, so `print(result)` left a blank line under the table and `text = str(result)` kept nothing. The results of `svy-sae` had the same problem.
- **`create_sdr_wgts()` raises when `psu=` names a column that is not in the data.** It recorded the name on the replicate weights instead. The error is `MISSING_COLUMNS`, as for the other replicate methods.
- **`impute()` takes a variable named with `declare()` in `x=` and `cells=` when no column has that name.** It raised `MISSING_COLUMNS`, so plausible values could not be used to impute another variable.
- **`impute(method="knn", n_imputations=)` uses Approximate Bayesian Bootstrap within cells.** Previously, strictly positive `Exp(1)` weights kept the same `n_donors` nearest neighbours in every imputation, leaving multiple-imputation variances around 0.85 of the true variance in SRS simulations. Resampling each cell's respondents with replacement lets the neighbour pool vary across imputations (raising SRS variance ratios from ~0.86 to ~0.99 and 95% interval coverage from ~92% to ~95%). Needs the next `svy-rs` release.
- **`read_spss(user_missing=True)` reads files that declare an open range of missing values,** such as `LO THRU 0` or `900 THRU HI`. It raised `IO_READ_FAILED`. Needs the next `svy-io` release.
- **`read_stata(skip_rows=)` keeps valid answers in columns with the missing values `.a` to `.z`.** The nulls for `.a` to `.z` were placed `skip_rows` rows too low, so a valid answer could be read as null.
- **`read_spss(user_missing=True)` reads files with no rows, and labeled columns that start with a null.** It raised `IO_READ_FAILED` when a numeric column with value labels and declared missing codes had a null as its first value or had no rows, as with `n_rows=0`. A text column with declared missing codes failed when it had no rows. The values, labels and codes are now read as for any other column. Needs the next `svy-io` release.
- **`read_stata()` reads date columns with the missing values `.a` to `.z` as dates.** A `%td` or `%tc` column with one of them was read as Python objects, and `write_stata()` and `write_parquet()` failed on it. It is now a Date or Datetime column with nulls, even when every value is one of `.a` to `.z`.
- **`read_stata()` reads integer variables with the missing values `.a` to `.z` as Int64.** They were read as Float64, so the code `1` was shown as `1.0`, while `user_missing=True` read them as Int64. The type now follows the storage type in the file: `byte`, `int` and `long` are read as Int64, `float` and `double` as Float64. Values and estimates do not change. `write_stata()` writes these variables as integers, and those that are not categorical are now discrete instead of continuous. Code written for the Float64 columns may need a change: the GLM term `happy_2.0` is now `happy_2`, and polars joins and `is_in()` on these columns need integers, as in `is_in([1, 2])`.
- **Decimal columns work in estimates, tables and tests.** When a column was a polars Decimal, `prop()`, `by=`, `group=`, `where=`, paired t-tests and the row or column shares of `tabulate()` stopped with the error `activate 'dtype-decimal' feature`. So did nearly every call when the stratum or PSU was a Decimal. The results are now those of the same column cast to Float64, and levels keep the values of the column, such as `Decimal("1.00")`. As for Float64, `prop()` takes whole numbers only. Weights, replicate weights and population sizes must still be integers or floats.

## [2026.3] — 2026-12-26

Item nonresponse imputation and plausible values across `estimation`, `categorical` and `glm` (experimental), backed by Rust kernels and parallel batching, plus `svy.viz.set_options()` and BRR/SDR replicate-weight fixes. Requires [`svy-rs`](../svy-rs/CHANGELOG.md) 0.24.0; `svy-io` is unchanged (`0.10.0`).

### Added

- **`sample.imputation.declare()`: estimates from imputed data (experimental).** For data that arrive with several imputations, such as plausible values, `sample.imputation.declare("math", y_imputed="PV{}MATH")` names the columns once: `{}` stands for the 1-based imputation number wherever it appears, and a list of names works too. Every `sample.estimation` method then takes `"math"` as any variable, in `y`, `by=` or `where=`: it runs once per imputation, with Taylor or replicate weights, and combines the results with Rubin's rules and the degrees of freedom of Barnard and Rubin (1999). `variance` reads `Taylor + MI`, and `to_polars()` adds `fmi`, the fraction of missing information. `contrast()` on such a result gives each contrast its own degrees of freedom. `method=` records how the values were imputed (`"plausible_values"`, `"regression"`, `"hotdeck"`, `"knn"`, `"pmm"`, `"chained_equations"` or `"other"`; case- and separator-insensitive aliases such as `"pv"`, `"mice"`, `"fcs"`, `"hot_deck"` and `"k_nn"` are accepted) and `y_flag=` names the column that marks the imputed rows; `sample.imputation.records` shows it all, and `to_code()`, Parquet files, `compare()` and `combine_samples()` keep it. Design effects are refused for an imputed variable. A domain nobody is in for one of the imputations raises.
- **`sample.glm`: models with imputed variables (experimental).** A variable named with `declare()` can be the outcome, a predictor, the offset or part of `where=` in `continuous()`, `binary()`, `count()`, `ordinal()` and `multinomial()`. The model is fitted once per imputation and the coefficients are combined with Rubin's rules, each with its own degrees of freedom and `fmi`. `contrast()`, `predict()`, `margins()` and `parallel_test()` combine the imputations the same way. The model F, `term_test()` and `parallel_test()` use the joint test of Li, Raghunathan and Rubin (1991) with the denominator degrees of freedom of Reiter (2007). The deviance, AIC, BIC, R², scale and iterations describe a single fit, so they are `None`. A categorical variable whose levels differ between imputations raises `IMPUTATION_LEVELS_DIFFER`.
- **`sample.categorical`: tables and tests of imputed variables (experimental).** `tabulate()`, `ttest()` and `ranktest()` take a variable named with `declare()` in any role: row, column, outcome, `group=`, `by=`, `y_pair=` or `where=`. Cells, group means and differences between two groups are combined with Rubin's rules, each with its own degrees of freedom and `fmi`. A rank test of more groups uses the joint test the models use. The Rao-Scott test of a table is computed from the averaged proportions and their covariance under Rubin's rules, with the denominator degrees of freedom reduced for the missing information; we know of no published rule for it. In simulated clustered surveys without association it rejected 3.1% of the time at the 5% level, and the test of a single imputation 33%. A cell that is empty in one imputation counts as zero there; a domain or a group that is empty in one raises `IMPUTATION_DOMAIN_ABSENT`.
- **`sample.imputation.impute()`: missing values imputed by svy (experimental).** `method=` is `"mean"`, `"ratio"`, `"regression"` (its predictors written as in `sample.glm`; `add_residual=True` adds the residual of a random respondent), `"hotdeck"` (a random respondent of the cell, for any type of variable), `"knn"` (k-nearest-neighbour donor matching on standardized `x`) or `"pmm"` (predictive mean matching), within `cells=` and weighted by the design; common case- and separator-insensitive aliases (`"hot_deck"`, `"k_nn"`, `"k_nearest_neighbor"`, `"predictive_mean_matching"`) are accepted. The variable stays incomplete: the sample gains `income_imp`, `income_flag` and a record of the imputation. Re-imputing an already-imputed variable is controlled by `on_existing=` (`"warn"` by default with `IMPUTATION_REPLACED`, `"error"`, or `"ignore"`); unrelated existing columns always raise `OUTPUT_COLUMN_EXISTS`. Every `sample.estimation` method then takes `"income"` with `method="replication"`: it uses the completed values and imputes again under each replicate weight, so the standard errors include the uncertainty of the imputation. In simulated clustered surveys with 30% missing, variances that took the imputed values as observed were about half of the true ones; these were within 12% of them. A variable can be imputed from one imputed before it. Bootstrap, BRR and SDR weights serve every estimate; with jackknife weights, a random imputation is accounted for in means, totals and ratios only, and other estimates raise. An analysis after the rows or the weights changed raises `IMPUTATION_OUTDATED`.
- **`sample.imputation.detach()`: remove imputation records without deleting columns (experimental).** `sample.imputation.detach("income")` (or a list of names, or `detach()` for all) removes the imputation record and any internal draw column while keeping all user and completed columns in `sample.data`, so `"income"` can be analyzed as its raw incomplete column again. Dependent `by_svy` records are forgotten with `IMPUTATION_FORGOTTEN`.
- **Taylor standard errors for a variable imputed once by svy (experimental).** After `impute()`, `sample.estimation`, `sample.categorical` (`tabulate()`, `ttest()`, `ranktest()`) and `sample.glm` (`continuous()`, `binary()`, `count()`) need no replicate weights: their standard errors add to the linearization what each respondent changes in the values imputed from it (Fay, 1991; Shao and Steel, 1999). After a hot deck this works for every estimate, table, test and GLM, also with the variable in `by=` or `where=`. After a mean, a ratio or a regression it works for means, totals, ratios, covariances, correlations, t-tests and continuous, binary and count GLMs. With `pop_size=`, it also adds the variance due to nonresponse and to the random draws, which the finite population correction leaves out. `IMPUTATION_NEEDS_REPLICATION` is raised for the rest, which needs `method="replication"`: shares, quantiles and domains of values that come from a model, `"knn"`, a variable imputed from another imputed one, a `where=` that compares the variable with other rows, and `ordinal()` / `multinomial()` models. In simulated surveys with a third missing, 95% intervals for means, totals, ratios, shares and medians covered the true value 94% to 96% of the time; intervals that took the imputed values as observed, 77% to 92%.
- **`sample.glm` and `sample.categorical`: a variable imputed once by svy (experimental).** The models of `sample.glm`, `tabulate()`, `ttest()` and `ranktest()` take `"income"` with `method="replication"` too, in any role. They impute it again under each replicate weight and refit the model or recompute the table or test, so the standard errors, p-values and Rao-Scott statistics include the uncertainty of the imputation. `contrast()`, `predict()`, `margins()` and `parallel_test()` use the same covariance. With jackknife weights, a variable imputed at random can only be the outcome of a Gaussian model or the variable a t test compares. In simulated clustered surveys with a third of a predictor missing, 95% intervals for its slope covered the true value 94% of the time in a linear model and 95% in a logistic one; intervals that took the imputed values as observed, 86% and 87%.
- **`impute(n_imputations=)`: several imputations by svy (experimental).** `sample.imputation.impute("income", method="hotdeck", cells=["region", "sex"], n_imputations=5, rng=1)` writes `income_imp1` to `income_imp5`; `y_imputed="inc_{}"` gives them other names. `sample.estimation`, `sample.glm` and `sample.categorical` then take `"income"` as they do a variable named with `declare()`, with Taylor or replicate weights, and combine the imputations with Rubin's rules. It works for every method that draws at random; a regression then always adds a residual. In each imputation the respondents get other random weights (the Bayesian bootstrap of Rubin, 1981), so the imputations also differ by the uncertainty of the model. A variable can be imputed from another with as many imputations, declared ones included. In simulated surveys with 35% missing, 95% intervals for a mean covered the true value 96% of the time; intervals that took one imputation as observed, 89%. When values were alike within PSUs (intraclass correlation 0.15), these were 93% and 86%, and 97% with the PSU among the predictors.
- **`impute(method="knn")`: k-nearest-neighbour donor imputation (experimental).** `sample.imputation.impute("income", method="knn", x=["age", svy.Cat("region")], rng=1)` matches each missing row to the `n_donors` (default 5; pass `n_donors=1` for 1-NN) respondents of the cell closest on standardized `x` (Euclidean distance) and draws one proportional to weight. Works for numeric, string, categorical and boolean variables alike. With one imputation, variance estimation requires bootstrap, BRR or SDR replicate weights (Taylor and jackknife are refused); in simulated SRS surveys, `n_donors=5` reached a variance ratio of 0.96 (93%–95% coverage). With several imputations, Rubin's rules can slightly understate standard errors (variance ratio 0.85–0.86 in SRS).
- **`impute(method="pmm")`: predictive mean matching (experimental).** `sample.imputation.impute("income", method="pmm", x=["age", svy.Cat("region")], n_imputations=5, rng=1)` predicts `income` for every row with a regression on `x`, and gives each missing row the value of one of the respondents with the closest predictions (Little, 1988), drawn with probability proportional to weight. Imputed values are therefore values somebody reported: zeros stay zeros and rounded amounts stay round. `n_donors=` sets how many respondents to draw from, 5 by default; those tied with the last one count too. The model and the draw both use the weights redrawn for each imputation. The variable must be numeric, and one imputation raises, because matching again under each replicate weight gives no valid standard error. In simulated surveys with 35% missing, 95% intervals for a mean covered the true value 96% of the time when incomes were normal, and 91% when they were very skewed, where a regression reached 82%.
- **Weighting guards for imputed auxiliaries.** `poststratify()`, `rake()`, `calibrate()` (and their template/matrix helpers) refuse recorded imputed variable names with `IMPUTATION_NOT_COMBINED`; passing a completed column (`<y>_imp`) runs and emits a `WeightingWarning` (`IMPUTED_AUXILIARY`) noting that calibration treats imputed values as observed.
- **Rust imputation kernels and parallel multiple-imputation batching.** The imputation engine, single-imputation replicate refits, Taylor variance additions and multiple-imputation batch passes across `estimation`, `categorical` and `glm` now run in Rust (`svy-rs 0.24.0`).
- **`svy.viz.set_options(width=, colors=)`: the look of every chart (experimental).** `width=` is the width of new figures in inches; panels, tick marks and titles rearrange to fit it, and svy still sets the height. `colors=` takes hex codes or color names, used first; svy's own follow when a chart has more groups. Colors also apply on your own axes (`ax=`). Only the options passed change, and `None` restores one. Without it charts are drawn as before; fonts and resolution follow matplotlib's settings.

### Fixed

- **BRR standard errors are no longer too small with 32 to 39, 48 to 55, 72 to 75 or 84 to 99 strata.** The Hadamard matrices svy stores for 36, 40, 52, 56, 76, 92 and 100 replicates gave replicate weights that did not average to the full-sample weights. Variances around the average of the replicates, the default, were 1% to 3% too small on average, and up to 16% for an estimate from a single stratum. `create_sdr_wgts()` with these numbers of replicates had the same error. The replicate weights for these counts change; their number, the estimates and all other counts do not. Weights already created keep the old values, so create the weights of these designs again.
- **`create_sdr_wgts()` no longer overstates variances on stratified designs.** The values of the first and last rows of each stratum added up across strata. In simulations with 24 strata and 48 replicates, the estimated variance of a total averaged 2.6 times the true variance with equal strata, and 19 times with strata of different sizes and means, where the variance of a mean averaged 1.3 times the true one. The differences now stay within each stratum, with its last row compared to its first, and these ratios are 1.0. Standard errors from SDR weights change on stratified designs; estimates, and designs without strata, do not. Weights already created keep the old values until `create_sdr_wgts()` is run again.
- **`create_sdr_wgts()` rounds `n_reps` up to the next Hadamard order svy can build, as `create_brr_wgts()` does.** With `n_reps=2` every standard error was 0. Other counts between two orders used part of the matrix, and variances of totals averaged 11% too small with 3 replicates, 6% too small with 13 and 0.3% too large with 50. These calls now create 4, 4, 16 and 52 replicates. Counts that are an available order, such as 4, 8, 48 or 80, are not rounded. SDR can also use more orders than BRR, among them 28, 88, 96, 112, 120 and 160: up to 200, only 116, 156, 172 and 188 are missing and give 4 more replicates.
- **Tests and tables no longer report a standard error of 0 when it cannot be estimated.** With `method="replication"`, `categorical.ttest()` gave a group or domain with no weight in one of the replicates a standard error of 0 and confidence limits equal to the estimate. The difference between the groups had the same error, and so did the shares of `tabulate(where=)`. It also happened with Taylor variance under `singleton="scale"` when every stratum of the domain is a singleton, in `ttest()`, `ranktest()`, `tabulate()` and the `theta_se` of a negative binomial model. The standard error and its limits are now NaN, as `estimation.mean()` reports them. Estimates do not change.
- **The weight column can be the variable you estimate when rows are left out.** With `drop_nulls=True` and missing values, calls such as `ratio("income", "w")` or `corr(["income", "w"])`, where `w` is the design's weight, stopped with a polars `ComputeError` about a duplicate name. Means and medians by domain, t-tests, rank tests and models had the same error, and so did replicate weight columns. The results are now those of a copy of the column under another name. `prop()` of a weight that holds whole numbers also works, and the levels of `svy.Cat("w")` for an integer weight are named `w_2`, not `w_2.0`.
- **Missing values in a replicate weight that you estimate as a variable are treated as missing.** Ratios, means with `by=` and all means with `method="replication"` counted them as 0 without a message. Covariances with replication were also wrong, medians with Taylor variance stopped even with `drop_nulls=True`, and other estimates left the rows out without a message. With Taylor variance these calls now stop with `MISSING_VALUES` unless you pass `drop_nulls=True`, as for any other variable; with `method="replication"` they stop either way. `prop()` of a replicate weight that holds whole numbers also works with `method="replication"`, and with `where=` it no longer reports a level 0 that is not in the data.
- **`ratio()` accepts the same column as numerator and denominator.** With missing values and `drop_nulls=True`, or with an integer column, it stopped with a polars `ComputeError` about a duplicate name. The ratio is 1 and its standard error 0.
- **A missing replicate weight raises with `method="replication"`.** The estimates, `ttest()` and `ranktest()` counted it as 0 without a message, so the standard error could be wrong. `tabulate()` and the models already stopped. Every method now raises `MISSING_VALUES` and names the columns, as for a missing stratum, PSU or weight; an infinite value raises too. If a blank in your file means that the row is not in that replicate, fill it with 0 before you create the Sample. Taylor variance does not use replicate weights, so `tabulate()` no longer refuses such a design with it.
- **`categorical.tabulate("x", "x")` raises a clear error.** It stopped with a polars `DuplicateError`. The error is now `INVALID_VALUE`, and it says to drop `col=` for a one-way table.
- **`wrangling.clean_names()` leaves svy's own columns alone.** The snapshots that `poststratify()`, `rake()` and `calibrate()` keep, named `__svy_*` and hidden from `describe()`, lost their prefix and showed up as `svy_*`.
- **The error for the removed `sample.singleton` gives a `recode()` call that runs.** To merge PSUs it advised `replace=True`, which `recode()` no longer takes; it now says `into=psu_column`.
- **`sample.viz.retention()` and `sample.viz.trimming()` follow `svy.set_print_options(use_labels=False)`.** They kept showing variable and value labels where every other chart and table showed names and codes.
- **`write_stata()` keeps the labels of the answers when missing values have labels too.** A Stata file can label its missing values `.a` to `.z`, as the GSS does. One such label made svy drop all the value labels of the variable, and the warning gave the wrong reason. Now only the labels of the missing values are left out, and the warning says so.

## [2026.2] — 2026-12-24

Charts of the results, the weights and the design, and `sample.compare()` for what differs between two samples (all experimental). Wilson intervals are narrower when there are few degrees of freedom. `svy-rs` and `svy-io` are the ones 2026.1 needs.

### Added

- **`sample.compare(other)`: what differs between two samples (experimental).** It compares the design setting by setting, the metadata (labels, value labels code by code, the catalog) and the data (columns, types, rows and values), and returns a `SampleCompare`: `.equal`, a printed report of the parts that differ, `.to_polars()` with one row per difference (`component="design" | "meta" | "data"` for one part in detail), and `.mismatches(col)` with the rows where a variable differs. Rows are matched on the designs' case id (with the wave on a panel), on `on=`, or by position when neither design has one. `abs_tol=` and `rel_tol=` follow `polars.testing.assert_frame_equal`, for integers too; `cols=` limits the variables, the design's columns always included. A variable held as codes in one sample and as labels in the other is recognised and compared as labels. Different case ids raise `COMPARE_KEY_MISMATCH` and a key that repeats raises `COMPARE_KEY_NOT_UNIQUE`.
- **`Estimate.plot()`: estimates with their confidence intervals (experimental).** It draws the numbers the result holds, as dots over interval lines, with the variable and value labels. Domains, categories and several outcomes go to rows, colors and panels; `rows=`, `facet=` and `group=` move them, and `ax=` draws on your own axes. The list that `mean(["income", "age"])` returns has it too, with a panel per outcome. `svy.viz.estimates()` does the same for results of several calls or a saved `to_polars()` frame. A chart that would hide or overlay an estimate raises instead.
- **`plot()` on the GLM fits: coefficients with their confidence intervals (experimental).** A dashed line marks no effect. `exponentiate=True`, or `style(exponentiate=True)`, draws odds, rate and other ratios on a log axis. `MultinomialFit.plot()` colors by outcome, or gives each its panel with `facet="outcome"`. The intercept is left out unless `intercept=True`, and a separated coefficient keeps its row with no value drawn.
- **`plot()` on `margins()` results: predictions and marginal effects with their confidence intervals (experimental).** Levels are rows. A numeric `at` variable set to several values goes across, as a line with a band; `rows=` draws it as rows. Effects get a dashed line at zero, and `fit.margins().plot()` draws every predictor's in one chart. Outcomes of ordinal and multinomial fits are colors, or panels with `facet="outcome"`.
- **`Estimate.reliability()`: each estimate's CV against its size (experimental).** `caution=` and `suppress=` shade the CVs above your own cut-offs, given as fractions (`0.3` for 30%); svy sets none. The least reliable estimates are named first, where there is room. A CV above 100%, or a zero estimate, is drawn at the top edge and says so. `svy.viz.reliability()` does the same for several results or a frame.
- **`Estimate.likert()`: the answers to a question as stacked bars around the center of its scale (experimental).** The middle one of an odd number of categories is neutral, an even number is split in half, and `neutral=` names another; the axis title says where the center is. It raises when a category nobody chose would move the center, or when text answers have no order. `svy.viz.likert()` draws several questions of one scale, or a frame.
- **`sample.viz`: charts of the weights (experimental).** `weights()` draws the distribution of the current weight and of those it was made from, one panel per step, with the Kish design effect and effective sample size; `relative=True` compares weights on different scales. `factors()` draws what one adjustment multiplied the weights by. `trimming()` draws each weight before and after `trim()`, with the bounds it used, in a panel per domain after `trim(by=...)`. Zero weights are counted, not drawn.
- **Charts over waves (experimental).** `Estimate.trend()`, and `svy.viz.trend()` for several results or a frame, draws estimates by wave or year as a line with their intervals as a band. `sample.viz.retention()` draws the share of a panel's cases still there at each wave, a line per wave they joined at.
- **Charts of a design in the making (experimental).** `Power.plot()` draws power, or after `mde_*` the smallest detectable difference, against the sample size; `SampleSize.plot()` draws the margin of error or the power other sizes would give, or the strata of an allocation. `svy.viz.allocations({"Proportional": a, "Neyman": b})` compares allocations, and `sample.viz.selection()` draws selection probabilities against the measure of size.
- **`Table.plot()` and `TTest.plot()` (experimental).** A table draws each cell with its confidence interval: shares as percentages, or counts, with the shares of one row or column side by side. A t-test draws the group means and, beside them on its own scale, their difference against zero, with domains as rows; a one-sample or paired test draws its mean against `mean_h0`.
- **A `viz` extra**: `pip install "svy[viz]"` adds matplotlib, and so does `svy[all]`. svy loads it only when a chart is drawn; without it, charts raise `VIZ_UNAVAILABLE`.

### Fixed

- **`sample.check()` prints text in square brackets.** An example such as `[north]` was read as print markup and left out.
- **`wrangling.mutate()` adds new columns in the order they are given.** Several new columns in one call came out in an order that changed from one Python session to the next; the values were right. A column computed from another in the same call keeps its place too, and an overwritten column stays where it was.
- **`create_jk_wgts()` documents its random draw.** With `paired=True` each replicate drops one PSU of its variance stratum at random, so the standard errors change between calls unless `rng=` is set; the help said `rng` was for `shuffle` only. The weights are unchanged.
- **A finite population correction keeps the rows in order.** Its joins relied on a row order polars does not guarantee; they now ask for it. No result changes.
- **`sampling.multistage()` selects the same units for a seed whatever order polars joins in.** Each stage drew from joined rows whose order polars does not guarantee; the join now asks for it. Seeds keep the samples they gave.
- **`ci_method="wilson"` no longer corrects twice for few degrees of freedom.** It shrank the effective sample size by `(t(n−1)/t(df))²` and also used the `t(df)` quantile, so intervals were too wide: at p = 0.349, se = 0.035 and 7 degrees of freedom, 0.259 to 0.452 instead of 0.273 to 0.435. It now uses `p(1−p)/se²` with `t(df)`, as R's `svyciprop(method="wilson")`. Estimates, standard errors and the other intervals are unchanged.
- **A variable named like a result column no longer disappears.** Estimating by, or tabulating, a variable called `est`, `se`, `lci`, `uci`, `cv`, `df` or `n` overwrote its levels in `to_polars()` without a word; `p` on a quantile, and `t`, `p_value`, `y_var` or `group_var` on a test, lost a column the same way. Estimates, tables, t-tests, rank tests and GLM margins now raise `RESULT_COLUMN_CLASH`, as `param` and `alpha` did, and so do their saved forms. `to_polars(tidy=False)` still works.
- **Printed estimates show every domain.** A domain named like a number column was missing from the table, and two domains with the same variable label printed as one. The first now prints as `est (level)`; the others print under their names.

## [2026.1.1] — 2026-12-14

Printed and exported GLM tables name their levels and ratios. No number changes, and `svy-rs` and `svy-io` are the ones 2026.1 needs.

### Fixed

- **`margins()` and ordinal or multinomial `predict()` carry value labels.** Their printed tables show a level by its label, or its code when it has none, where `margins()` printed codes as `1.00` and `predict()` as `P(1)`. `to_polars()` keeps the codes and adds `<var>_label`, `outcome_label` and `level_label` columns for the variables with value labels, as estimates do. Saved `glm_margins` and `glm_pred` results keep the labels; older payloads read without them.
- **A log link's exponentiated coefficients print under the name of what they are.** `style(exponentiate=True)` headed them `Rate ratio` for every family; it is now `Risk ratio` on a `binary()` fit and `Ratio of means` on a `continuous()` one. `count()` keeps `Rate ratio`. The numbers and the `rate_ratio` column of `to_polars(exponentiate=True)` are unchanged.

## [2026.1] — 2026-12-11

One GLM method per kind of outcome, with ordinal and multinomial models (experimental). Requires [`svy-rs`](../svy-rs/CHANGELOG.md) 0.23.0, which carries their kernels, and [`svy-io`](../svy-io/CHANGELOG.md) 0.10.0, which fixes reading SAS, SPSS and Stata files on Windows.

### Added

- **One GLM method per kind of outcome: `sample.glm.continuous()`, `binary()` and `count()`.** `continuous()` fits the gaussian (default), gamma and inverse Gaussian families, `binary()` the binomial on a 0/1 outcome (logit by default; probit, cauchit, cloglog, log, identity), and `count()` the Poisson (default) and negative binomial, with `theta=`. Each takes only its own families and R's links for them; another family raises `INVALID_CHOICE` naming the method that fits it. They return the same `GLMFit`, with the same numbers, as `fit(family=...)`.
- **`svy.Ord(name, levels=None)`, an ordered categorical term (experimental).** `levels=None` orders the values as `Cat` does (numeric codes ascend, an Enum keeps its order); `levels=[...]` gives the order and must list every observed value once, so a String column can be ordered. As a GLM predictor, `x=[svy.Ord("sat", levels=["low", "mid", "high"])]` gives `Cat`'s dummies with the first level as reference. Calibration, raking, poststratification cells and `tabulate` refuse it (`ORD_NOT_ACCEPTED`); a duplicate level raises `ORD_LEVEL_DUPLICATE` and an observed value missing from `levels` raises `ORD_LEVEL_MISSING`. `@experimental` now also marks a class, warning on its first construction.
- **`sample.glm.ordinal()`, the cumulative link model for an ordered outcome (experimental).** `P(Y <= j) = F(kappa_j - x'beta)` with links `logit` (default), `probit`, `cloglog`, `loglog` and `cauchit`, as MASS `polr` means them; R `svyolr(method="cloglog")` fits svy's `loglog`. The outcome is a column name or `svy.Ord(y, levels=[...])`, ordered by `Ord`'s rule; a String outcome without `levels` raises `ORDINAL_Y_UNORDERED`, fewer than three levels `ORDINAL_TOO_FEW_LEVELS` (use `binary()`), a level with no weight in the domain `ORDINAL_EMPTY_LEVEL`. It takes `where=`, `offset=`, calibrated and replicate designs, and gives R `svyolr`'s coefficients, standard errors and design df minus the slopes to 1e-6. It returns an `OrdinalFit`: slopes in `coefs`, cut points `"1|2"` in `cuts`, `stats` with the slopes' Wald F and the deviance, and `contrast()`, `term_test()`, `to_polars(component="coefs" | "cuts" | "stats")` and `style(exponentiate=True)` for cumulative odds ratios under logit. Separation follows the GLM: coefficients the data do not identify keep their estimate with NaN standard errors and tests (`ORDINAL_SEPARATION`). Saved results have the kind `ordinal_fit`. Needs svy-rs 0.23.0, which carries the ordinal kernel.
- **`OrdinalFit.predict()` and `OrdinalFit.margins()` (experimental, with the fit).** `predict(new_data)` gives the probability of every outcome level with delta-method standard errors and t intervals, one row per row and level, the level varying fastest: `GLMPred` gains a `level` field and column, None on GLM fits. `margins()` takes `at=` and `variables=` as `GLMFit.margins()` does and gives predictive margins and average marginal effects on each level's probability; `GLMMargins` gains an `outcome` field and column, None on GLM fits. `margins(outcome=)` picks levels by code or value label, and an unknown one raises `MARGINS_UNKNOWN_OUTCOME`. Logit and probit fits, with `where=` and on a jackknife design, match Stata's `predict` and `margins, predict(outcome(#))` (with `at()` and `dydx()`) after `svy: ologit` / `oprobit` to 1e-6; cloglog probabilities match R's `predict.svyolr`, and every link's standard errors match numerical gradients. A coefficient separation leaves unidentified gives NaN only where a prediction depends on it. Saved `glm_pred` and `glm_margins` results carry `level` and `outcome`; older payloads read them as null.
- **`OrdinalFit.parallel_test()`, the design-based parallel-lines (Brant) test (experimental).** It refits the model as one binary split `Y <= j` vs `Y > j` per cut, with the fit's link, design, domain and variance method (replication refits every split under each replicate weight), and tests whether each term's slopes are equal across the cuts by a Wald F on adjacent differences. It returns a `ParallelTest` (in `svy.glm`): one row per term, a `Cat` or `Cross` term's columns together, and the overall row `_all_`, each with the F on (q, d) and the adjusted `F (d - q + 1) / d` on (q, d - q + 1), d the design df; `to_polars()` gives `term, y_var, df_num, f, df_den, p, f_adj, df_den_adj, p_adj` and the `link`, `where`, `variance` settings. A row with more contrasts than half the design df raises `ORDINAL_PARALLEL_UNSTABLE`; a term whose slopes a split does not identify (a level on one side of a cut, also in a replicate refit) is NaN with `ORDINAL_PARALLEL_SEPARATION`, as is the overall row. It matches R (per-cut influence functions through `svyrecvar`, replicate refits, and the stacked `svyglm` + `regTermTest`) to 1e-6 on cluster, stratified, domain, raked and BRR designs with logit, probit, cloglog and loglog. Saved results have the kind `parallel_test`.
- **`sample.glm.multinomial()`, the baseline-category logit for an unordered outcome (experimental).** `log P(Y = j) / P(Y = b) = x'beta_j`, one equation per level but the base, as Stata `mlogit`. The outcome is a column name or `svy.Cat(y, ref=)`, the base its `ref` (a level or its value label), else the first level in `Cat`'s order; text outcomes are accepted. An `svy.Ord` outcome raises `MULTINOMIAL_Y_ORDERED` (use `ordinal()`), fewer than three levels `MULTINOMIAL_TOO_FEW_LEVELS` (use `binary()`), a level with no weight in the domain `MULTINOMIAL_EMPTY_LEVEL`. It takes `intercept=False` (Stata's `noconstant`), `where=`, calibrated and replicate designs, and gives Stata `svy: mlogit`'s coefficients, standard errors, intervals, model F and `test` term tests to 1e-6, with t tests on the design df (no coefficient subtracted, as Stata). It returns a `MultinomialFit`: `coefs` keyed by outcome level, `base`, `stats` with the slopes' Wald F and the deviance, `contrast()` on (outcome, term) keys, `term_test()` across every equation, `to_polars()` with an `outcome` column and `style(exponentiate=True)` for relative-risk ratios. Separation follows the GLM: a covariate level that never reaches an outcome leaves that equation's coefficient, or every equation's when the outcome is the base, with NaN standard errors and tests (`MULTINOMIAL_SEPARATION`). Saved results have the kind `multinomial_fit`. Needs the svy-rs release that carries the multinomial kernel.
- **`MultinomialFit.predict()` and `MultinomialFit.margins()` (experimental, with the fit).** As on an ordinal fit: `predict(new_data)` gives the probability of every outcome level, the base included, with delta-method standard errors and t intervals in `GLMPred`'s `level` column, and `margins()` gives predictive margins and average marginal effects per level in `GLMMargins`' `outcome` column, `outcome=` picking levels by code or value label (`MARGINS_UNKNOWN_OUTCOME` otherwise). Clustered, `where=`, jackknife, non-default base and `intercept=False` fits match Stata's `predict` and `margins, predict(outcome(#))` (with `at()` and `dydx()`) after `svy: mlogit` to 1e-6, and the standard errors match numerical gradients. The base level does not change the numbers. A coefficient separation leaves unidentified gives NaN only where a prediction depends on it.

### Deprecated

- **`sample.glm.fit()`**, removed in 2027.0. Its `DeprecationWarning` names the replacement for the call's family: `continuous(family=...)` for gaussian, gamma and inverse Gaussian, `binary()` for binomial, `count(family=...)` for Poisson and negative binomial. It works as before until then.

### Changed

- The two-sample `ttest` and `ranktest` header names the groups in the order `diff` subtracts them: `Groups: sex = [Male - Female]` instead of `[Female vs Male]`. The numbers are unchanged.

### Fixed

- **A GLM fit refuses the outcome among its predictors.** `y` listed in `x`, by name or inside a `Cat`, `Ord` or `Cross`, raised a polars duplicate-column error or fitted a model that predicts the outcome from itself; every outcome method now raises `DUPLICATE_TERM` naming the column.
- **A model with no intercept and no predictor raises instead of fitting nothing.** `intercept=False` without `x` returned a fit with no coefficients whose `predict()` failed with an `IndexError`; `continuous()`, `binary()`, `count()` and `multinomial()` now raise `INVALID_VALUE` on `intercept`. `ordinal()` without `x` still fits its cut points.
- **`GLMFit.predict()` orders its interval under a decreasing link.** With `link="inverse"` or `"inverse_squared"` the mean falls as the linear predictor rises, so `lci` came back above `uci`; the two bounds are now the lower and upper of the back-transformed ends. Estimates and standard errors are unchanged.
- **The bundled World Bank synthetic datasets cite the study they come from.** `ea_frame_wb_2023`, `hld_pop_wb_2023`, `hld_sample_wb_2023` and `ind_sample_wb_2023` named catalog 5906, the World Bank's synthetic survey sample, with the DOI of its census study. They are built from the census, so `info()` now gives catalog 5908, the study's title and ID with its DOI, and the license `CC BY 4.0` in place of "World Bank synthetic microdata terms". The data is unchanged.
- **`svy.serialize.to_dict` gives the JSON `to_json` writes.** It kept NaN and infinities, so `json.dumps(..., allow_nan=False)` failed, and wrote dates as bare strings, so `from_dict` read a date level, or a design's date strata in `Singleton("collapse", using=)`, back as text. NaN now reads `null` with its value under `"nonfinite"`, as in `to_json`.
- **`to_json` and `to_dict` accept numpy numbers.** A `SampleSize` or `Power` goal given a numpy float (`estimate_prop(p=np.float64(0.3), ...)`) raised `TypeError: Encoding objects of type numpy.float64 is unsupported`.
- **A payload that does not decode raises `SerializationError` (`PAYLOAD_INVALID`), naming where.** Invalid JSON, a non-object, a field of the wrong type or a bad `"nonfinite"` or `"temporal"` entry raised `AttributeError`, `IndexError` or msgspec's errors; a null level read back as NaN.
- **A failed dataset download raises `DatasetError` (`DATASET_DOWNLOAD_FAILED`) on Windows.** The temp file was still open when svy removed it, which Windows refuses, so a `PermissionError` came out instead and `source="auto"` did not fall back to the bundled subset. A download refused for an insecure redirect no longer leaves its temp file in the cache.
- **Printed results keep their borders on Windows when output is not a console.** In a pipe, a file or CI, rich took Windows for a legacy console and swapped the heavy header rule and rounded corners for plain ones, so `str(result)` and `describe()` differed from every other platform.

## [2026.0] — 2026-12-05

The first stable release, first published as 2026.0rc1 on 2026-12-03. Requires [`svy-rs`](../svy-rs/CHANGELOG.md) 0.22.0, which carries the kernel changes below.

### Migrating from 0.37

The renames and removals below fail loudly: an old keyword is Python's `TypeError`, and most old names raise an error naming their replacement. The first table is the exception. Those changes raise nothing, so check them first. Each row is described in full under **Changed** or **Removed**.

**Changes that raise nothing**

| 0.37 | 2026.0 |
| --- | --- |
| `frame.sampling.srs()`, the `pps_*` methods and `multistage` drew into `frame` | They return a new `Sample` and leave `frame` as it was: `sample = frame.sampling.srs(...)`, or `inplace=True` |
| `update_data()`, `set_design()` and `update_design()` changed the sample | They return a new `Sample`: `sample = sample.update_design(...)`, or `inplace=True` |
| A `SampleSize` or `Power` goal, and `allocate()`, wrote into the object | Each returns a new object |
| A one-sided `SampleSize` or `Power` test took the side the effect was on | It takes the side `alternative=` names |
| `fit.margins(variables="x")` gave a list of one | One `GLMMargins`; `variables=["x"]` keeps the list |
| `create_sdr_wgts` sorted a non-integer order column by its integer part | It sorts by the values |
| A legacy `RandomState` gave a new seed on each `n_draws=` or `show_data` call | It draws as `numpy.random.default_rng` of it does |

**Requirements:** Python 3.12, numpy 2.3 and scipy 1.15 or later.

**Saved results:** a 0.x payload raises `PAYLOAD_SCHEMA_MISMATCH`. Read it with `svy<2026`, or rerun the analysis.

**Modules and names**

| 0.37 | 2026.0 |
| --- | --- |
| `svy.selection`, `Selection` | `svy.sampling`, `Sampling` |
| `svy.regression` | `svy.glm` |
| `svy.TargetMean`, `TargetProp`, `TargetTwoMeans`, `TargetTwoProps` | `svy.size.TargetMean`, ... |
| `EstimateList`, `GLMMarginsList` | `svy.estimation.ResultList`, also `svy.glm.ResultList` |
| `TTestOneGroup`, `TTestTwoGroups`, `TTestByResult` | `TTest` |
| `RankTestTwoSample`, `RankTestKSample`, `RankTestByResult` | `RankTest` |
| `TtestEst`; `DiffEst`, `TTestStats` | `TTestEst`; `TTestRow` in `result.tests` |
| `svy.RandomState`, `svy.typing.RandomState`, `svy.utils.RandomState` | `svy.typing.RNGLike` |
| `svy.utils.seed_from_random_state` | `svy.utils.seed_from_rng` |
| `svy.core.Sample` and other re-exports | `svy.Sample`, `svy.enums.X`, `svy.typing.X` |
| `svy.Cap` | `svy.Threshold` |
| `svy.metadata.MetadataSource` | `svy.enums.MetadataSource` |
| `svy.datasets.DatasetError` | `svy.errors.DatasetError` |

**Parameters**

| Call | 0.37 | 2026.0 |
| --- | --- | --- |
| Every random step: draws, replicate weights, `show_data`, `Singleton` | `rstate=` | `rng=` |
| `median`, `quantile` | `q_method=` | `quantile_rule=` |
| `tabulate` | `rowvar=`, `colvar=` | `row=`, `col=` |
| `remove_columns`, `keep_columns`, `describe`, `show_data`, `svy.io.read_*` | `columns=` | `cols=` |
| `top_code`, `bottom_code`, `bottom_and_top_code`, `recode`, `categorize` | `replace=True` (Python suggests `inplace`) | `into="<column>"` |
| `lag` | `name=` | `into=` |
| `create_sdr_wgts` | `order_col=` | `order_by=` |
| `allocate` | `power=` | `exponent=` |
| `SampleSize` and `Power` tests and comparisons | `two_sides=` | `alternative=` |
| `glm.fit` | `family="nb"`, `"negativebinomial"`, `"inversegaussian"` | `"negative_binomial"`, `"inverse_gaussian"` |
| `svy.datasets.info`, `load` | `use_cache=`, `force_download=` | `refresh=` |
| `svy.datasets` lookups | `slug` | `name` |
| t-test `to_polars` | `component="test"` | `component="tests"` |
| Estimation calls | `fay_coef=`, `variance_center=` | On the design's replicate weights: `design.update_rep_weights(...)` |

**Attributes**

| 0.37 | 2026.0 |
| --- | --- |
| `ParamEst.prob` | `ParamEst.p` |
| `Estimate.q_method` | `Estimate.quantile_rule` |
| `Estimate.method`, `Contrast.method`, `Design.method` | `.variance` |
| `where_clause` on results | `where` |
| `Table.rowvar`, `colvar`, `rowvals`, `colvals` | `row`, `col`, `row_levels`, `col_levels` |
| `GLMFit.cov_matrix` | `covariance` |
| `GLMPred.yhat`, `GLMMargins.margin` | `est` |
| `model.fitted.coefs` and the fit's other fields | `fit.coefs`: `glm.fit()` returns the `GLMFit` |
| `result.stats.t`, `result.diff[0].diff` | `result.tests[0].t`, `result.tests[0].diff` |
| A rank test's `stats.value`, `stats.df` | `tests[0].t`, `tests[0].df`; with more than two groups `tests[0].f`, `df_num`, `df_den` |
| A rank test's `method_name` | `score` |
| `TargetAllocation.power` | `exponent` |
| `Dataset.slug`, `DatasetCatalog.slugs` | `name`, `names` |
| `sample.rep_wgts`, `n_reps` | On `sample.design` |
| `sample.dtypes`, `n_columns` | `sample.data.schema`, `sample.data.width` |
| `Design.specified_fields` | `Design.columns()` |
| Saved-result fields: `EstimateData.method`, `ParamEstData.prob`, `EstimateListData.estimates`, ... | The live result's names: `variance`, `p`, `ResultListData.members`, ... |

**Calls**

| 0.37 | 2026.0 |
| --- | --- |
| `sample.glm.predict()`, `sample.glm.margins()` | `fit = sample.glm.fit(...)`, then `fit.predict()`, `fit.margins()` |
| `sample.set_var_label(s)`, `set_value_labels`, `use_scheme`, `set_categories`, `set_type`, `wrangling.apply_labels` | `sample.meta.set_var_labels({...})`, `set_value_labels`, `set_scheme`, `set_categories`, `set_type` |
| `meta.inspect`, `coverage`, `unlabeled`, `orphaned` | `meta.summary()` |
| `LabellingCatalog.pick` | `get` |
| `svy.io.read_*(path)` returned a DataFrame | It returns a labelled `Sample`; the frame is `svy.io.read_*(path).data` |
| `read_*_with_labels`, `create_from_*` | `svy.io.read_*`, which returns a labelled `Sample` |
| `read_sav`, `read_dta`, `read_xpt` and the other `sav`/`dta`/`xpt` names | `read_spss`, `read_stata`, `read_sas` |
| `scan_csv`, `scan_parquet` | `pl.scan_*`, then `svy.Sample` |
| `write_csv(frame)`, `write_parquet(frame)` | polars' own writers; svy's take a `Sample` |
| `set_data`, `use_weight` | `update_data`, `update_design(wgt=)` |
| `clone(data=)`, `clone(design=)`, `clone(rep_wgts=)` | `update_data`, `set_design`, `update_design(rep_wgts=)` |
| `wrangling.drop`, `select` | `remove_columns`, `keep_columns` |
| Iterating a `by=` t-test or rank test: `for r in result`, `result[i]`, `len(result)` | `result.tests`, a row per domain |
| `controls_margins_template`, `control_aux_template` | `rake_template`, `calibrate_template` |
| `set_default_print_width`, `set_print_width`, `Table.set_decimals`, `PRINT_WIDTH`/`DECIMALS`/`USE_LABELS` | `svy.set_print_options(...)`, or `result.style(...)` for one object |
| `show()` on results and designs | `print()`; `print(fit.style(exponentiate=True))` |
| `Estimate.to_polars_printable()` | `to_polars()`, or `str()` |
| `Table.to_dataframe()`, `to_records()`, `to_dict()` | `crosstab()`, `to_polars().to_dicts()`, `svy.serialize.to_dict()` |
| `SampleSize.to_polars(order_by=, ...)` | `to_polars(component="sizes" \| "allocation")`, then sort with polars |
| `SampleSize.to_rich_table()` | `print()` |
| `Design.fill_missing` | `Design.update` |

**Removed**

| 0.37 | Use |
| --- | --- |
| `mean(as_factor=True)` | `prop()` |
| `prop(ci_method="beta")` | `ci_method="korn-graubard"` |
| `use_labels=` on `tabulate`, `ttest`, `ranktest`, `glm.fit` | `result.style(use_labels=)` or `to_polars(use_labels=)` |
| `method=None` | Leave it out: `"taylor"` is the default |
| `glm.fit` dropping incomplete rows by default | `drop_nulls=True` |
| `filter_records(None)`, `check_singletons=` | A `where=`; `on_singletons=` |
| `predict(y_col=)` | Residuals come whenever `new_data` holds the response |
| `calibrate_matrix(weights_only=)` | `out.data["calib_wgt"]` |
| `rake(display_iter=)`, `corr(kind=)`, `Estimate(rstate=)`, `Table` builder methods | Nothing |

### Added

- **`sample.meta.import_labels(meta)` applies the labels `svy_io.read_*` returns beside the data.** `data, meta = svy_io.read_sav(path)`, `sample = svy.Sample(data)`, then `sample.meta.import_labels(meta)` gives the variable labels, value labels and measurement types `svy.io.read_spss` would; a type set by hand is kept, a label the file lacks is kept, and variables the data lacks are skipped. Anything other than svy-io's metadata raises `INVALID_TYPE`. It and `svy.io.read_spss`, `read_stata` and `read_sas` check every labelled column's values in one polars pass, about 5x faster on a 5,000-column file.
- **`write_parquet` keeps the sample's design and metadata in the file, and `read_parquet` restores them,** so a sample saved to Parquet reads back with its weights, strata, replicate weights, variable and value labels. They are stored as Parquet key-value metadata, `svy-design` (a `svy-design/1.0` payload) and `svy-meta` (`svy-meta/1.0`), which other tools can read. `design=` replaces the saved design; when `cols=` leaves out a column the design needs, or a payload cannot be read, the data reads without it and `IO_DESIGN_NOT_READ` or `IO_METADATA_NOT_READ` says why. A design that cannot be saved, such as a collapse rule with a `Generator` `rng`, is left out with `IO_DESIGN_NOT_WRITTEN`. A file written by another tool reads as before.
- **`svy.serialize` saves a sample's metadata,** as it saves designs: `to_json(sample.meta)` writes `svy-meta/1.0` (each variable's record and the label schemes they reference), and `to_meta(from_json(...))` gives the `MetadataStore` back, to apply with `sample.meta.update(store, overwrite=True)`. A pandas adapter can carry it in `DataFrame.attrs`.

### Changed

- **Breaking: svy needs Python 3.12 or later, numpy 2.3 or later and scipy 1.15 or later,** following the Scientific Python ecosystem's SPEC 0: numpy and scipy are supported for two years from their release, and a Python version for three years or until numpy and scipy drop it, whichever is later. Python 3.11, numpy 2.0 to 2.2 and scipy 1.13 and 1.14 are no longer supported.
- **Breaking: `median(q_method=)` and `quantile(q_method=)` become `quantile_rule=`,** and so do `Estimate.q_method` and `EstimateData.q_method`. Values are unchanged.
- **Breaking: a quantile row's probability is `ParamEst.p`, as in `quantile(p=)`,** no longer `prob`; `to_polars()` names the column `p` and `ParamEstData.prob` becomes `.p`.
- **Breaking: `Estimate.to_polars_printable()` is private.** Use `to_polars()`, or `str()` for the printed table.
- `ranktest(score=)` is annotated with the score names only, without the internal enum.
- Estimation methods given several variables are annotated as returning a `ResultList`; `estd()` as returning a `ContrastExpr`.
- Batched Taylor means, totals, and proportions partition their result rows once. This reduces the time spent returning estimates for surveys with many outcome columns.
- **Breaking: `sample.glm.fit()` returns the `GLMFit`,** not the `GLM` accessor holding it in `.fitted`. `predict()` and `margins()` move onto the fit, which already had `contrast()`, `term_test()`, `keys()` and `to_polars()`; the accessor keeps only `fit()`. `model.fitted.coefs` becomes `model.coefs`, and so on for every field of the fit. Before, `sample.glm.predict()` raised because `sample.glm` builds a new accessor each time, and refitting a held `GLM` replaced the fit other code still read.
- **Breaking: `GLMFit.cov_matrix` is `covariance`,** as on `Estimate` and `Contrast`; `GLMPred.yhat` and `GLMMargins.margin` are `est`, as their frames already named them.
- **Breaking: `fit(family=)` takes one spelling per family** (`"inverse_gaussian"`, `"negative_binomial"`); `"inversegaussian"`, `"negativebinomial"` and `"nb"` raise `INVALID_CHOICE` naming it. `GLMFit.family` and the `family` column hold that spelling, so it goes straight back into `fit()`; `"NegativeBinomial"` and the other printed names are print-only. `family=` and `link=` are annotated with the names only, without the internal enums.
- **Breaking: `predict(new_data, *, alpha=None)`.** `alpha` is keyword-only and, with `margins(alpha=)` and `contrast(alpha=)`, defaults to the fit's. `y_col=` goes: residuals come whenever `new_data` holds the fit's response.
- **Breaking: `margins()` returns one `GLMMargins` when the call names one term** (`variables="x"`, or one `at` key without `variables`), and a `ResultList` otherwise. A marginal effect on one variable used to come back as a list of one; `variables=["x"]` still does. `variables=` also takes a string.
- `GLMFit.to_polars(component="stats")` gives the model statistics as one row (`n`, deviance, scale, AIC, BIC, R², iterations, theta, the Wald test as `f, df_num, df_den, p_value` and its adjusted form as `adj_*`). Coefficient and statistics frames carry the fit's `where`; prediction frames carry `y_var` and `row`, the position in `new_data`; margins frames carry `y_var`.
- **Breaking: weighting methods are annotated as returning a `Sample` and take only their own keywords.** A misspelled or renamed keyword (`by=`, `factors=`, `strict=`, `bounded=`, `ll_bound=`, `cat_na=`, ...) is Python's `TypeError` instead of a `PARAM_RENAMED` error naming the replacement.
- **Breaking: `trim(upper, lower, *, ...)`:** its other parameters are keyword-only, as on every other weighting method. `trim(ignore_reps=True)` leaves the replicates untrimmed and the trimmed weight without replicate weights, as `ignore_reps` does elsewhere; otherwise each replicate is multiplied by the main weight's trim factor, row by row.
- **Breaking: `controls_margins_template(margins={name: column})` is `rake_template(margins=<column or columns>)`,** keyed by the columns as `rake` takes its controls (a margin named apart from its column could not go back to `rake`); `control_aux_template` is `calibrate_template`.
- **Breaking: `create_sdr_wgts(order_col=)` is `order_by=`,** as on BRR and jackknife, and takes several columns, which sort as a tuple. A non-integer order column now sorts by its values instead of their integer part.
- `create_brr_wgts` and `create_jk_wgts` take a generator or seed sequence as `rng`, as `create_bs_wgts` and selection do.
- **Breaking: wrangling names a derived column with `into=` alone.** `replace=` goes from `top_code`, `bottom_code`, `bottom_and_top_code`, `recode` and `categorize`: `into=` the source's own name (or `{col: col}`) overwrites it, so `replace=True` is `into="income"`. Without `into=` the output is still `svy_<col>_<step>`. An `into=` name that is another existing column raises `OUTPUT_COLUMN_EXISTS` (a `DataError`) instead of a bare `ValueError`; before, `replace=True` silently won over `into=`. `lag(name=)` is `into=`, a name for one column or `{col: name}` for several, and `LAG_NAME_MISMATCH` goes with it.
- **Breaking: `filter_records` checks for singletons on every call;** `check_singletons=` goes and `on_singletons=` (default `"ignore"`, recorded at INFO) decides, as every `on_*` does. `where=` is required: `filter_records(None)` raised nothing and kept every row.
- **Breaking: `remove_columns(columns=)` and `keep_columns(columns=)` are `cols=`,** as on every other wrangling method.
- **Breaking: `srs`, the `pps_*` methods and `multistage` return a new `Sample` and leave the frame as it was.** They replaced the calling sample's data and design with the drawn ones and returned that same object; code that ignored the return value now keeps the whole frame, so assign it (`sample = frame.sampling.srs(...)`). `inplace=True` draws into the frame as before, and is refused with `n_draws` (`METHOD_NOT_APPLICABLE`). A failed draw leaves the frame untouched either way.
- **Breaking: `svy.selection` is `svy.sampling` and its class `Selection` is `Sampling`,** as the accessor `sample.sampling` already said. `svy.selection` and `svy.Selection` raise naming the new spelling; `import svy.selection` is Python's `ModuleNotFoundError`.
- **Breaking: `svy.regression` is `svy.glm`,** as the accessor `sample.glm` already said; the classes keep their names (`from svy.glm import GLMFit`). `svy.regression` raises naming `svy.glm`; `import svy.regression` is Python's `ModuleNotFoundError`.
- **Breaking: `SampleSize` and `Power` goals return a new object.** `SampleSize()` and `Power()` are empty starts; each goal and `allocate()` used to write into the object and return it, so a second goal on the same object overwrote the first, `compare_*(group_labels=)` carried into later goals, and `allocate()` dropped the goal it was given. `allocate()` now keeps the goal: `.target` and `.size` stay the goal's, beside `.allocation`.
- **Breaking: `SampleSize.to_polars(component="sizes" | "allocation")` replaces `order_by=`, `ascending=`, `natural=`, `overall_first=`, `group_labels=` and `include_stratum=`;** the default is the allocation after `allocate()`, else the sizes. Rows keep the goal's stratum order. Both frames end with the goal (`goal`) and every input it was given, a per-stratum input as that stratum's value; the allocation frame ends with `method`, `exponent`, `min_n`, `cap_at_population`, `from_goal` and `from_n`. `n` is an integer column, and `SampleSize.n` holds integers.
- **Breaking: `Power.to_polars()` has one row per group in a comparison** (`group`, `n`, `n_eff`), as `SampleSize` has, instead of `n1, n2, n_eff1, n_eff2`; it ends with `goal`, `solve` and the goal's inputs. `Power.compare_means()` and `compare_props()` take `group_labels=`.
- **`Power` is stable;** its methods no longer warn `ExperimentalWarning`.
- **Breaking: `method=` goes where `"wald"` was its one value:** `estimate_mean`, `test_mean`, `compare_props` and `compare_means` on `SampleSize`, and `test_mean`, `compare_means`, `compare_props`, `mde_mean`, `mde_means` and `mde_props` on `Power`. `estimate_prop`, `test_prop` and `mde_prop` keep theirs. The `Target*` records lose the field with it.
- **Breaking: `SampleSize.compare_means(sigma2=)` is keyword-only,** as on `Power`.
- **Breaking: `allocate(power=)` is `exponent=`** (`n_h` proportional to `N_h ** exponent`), so it no longer shares its name with statistical power; `TargetAllocation.power` is `exponent`, and the record gains `min_n` and `cap_at_population`.
- **Breaking: `SampleSize.size` is always a list of `Size`,** one per stratum; `svy.size.Size` is exported.
- **Breaking: `TargetMean`, `TargetProp`, `TargetTwoMeans` and `TargetTwoProps` leave the top level** for `svy.size`, where the other records are; `svy.TargetMean` raises naming `svy.size.TargetMean`. Their `method` and `var_mode` fields are typed with their values.
- **Breaking: `SampleSize.to_rich_table()` goes;** `print()` renders the table.
- **Breaking: `alternative="two-sided" | "less" | "greater" | "equivalence"` replaces `two_sides=` on every `SampleSize` and `Power` test and comparison,** as `ttest()` and `ranktest()` name it. `"equivalence"` is what `two_sides=True` with a margin was, and needs `delta > 0`; `"two-sided"` with a margin raises naming it. `"less"` is new: H1 epsilon < delta, so a non-inferiority margin works in either direction.
- **Breaking: a one-sided test takes the side it names.** `two_sides=False` tested the side the effect was on, so `mu1 = 11` and `mu1 = 9` against `mu0 = 10` had the same power. Now `SampleSize` raises `INFEASIBLE_DESIGN` (`param="alternative"`) when the effect is on the null side, and `Power` returns the power of the test as named, at most `alpha` there.
- **Breaking: `mde_*(direction=)` defaults to `None`, which follows `alternative`** (`"less"` looks down, the others up); `"upper"` or `"lower"` picks the side of a two-sided test, where a proportion's two sides differ, and raises against a one-sided `alternative`. `"less"` with a margin is now allowed, and `"equivalence"` raises, as a two-sided margin did.
- **Breaking: `svy.io.read_*` returns a `Sample`,** with the file's variable and value labels in `.meta` and `design=` to set the design in the same call; the frame is `.data`. `read_spss` and the other plain readers dropped the labels. `create_from_*` and `read_*_with_labels` go (`svy.io.read_spss(path)` is both), and so do `scan_csv` and `scan_parquet` (`pl.scan_*`, then `svy.Sample`). `Sample.to_code()` writes `svy.io.read_parquet(path).data`.
- **Breaking: one name per format:** `spss`, `stata` and `sas`. `read_sav`, `read_dta`, `read_xpt` and the other `sav`/`dta`/`xpt` names raise naming the kept one.
- **Breaking: reader and writer options are keyword-only and named;** nothing passes through to svy-io or polars. Readers: `cols=` (was `columns=`), `encoding=`, `n_rows=`, `skip_rows=`, `user_missing=` (SPSS), `catalog=` (SAS formats catalog); `read_csv` takes `cols=`, `n_rows=` and `separator=`, `read_parquet` `cols=` and `n_rows=`. Writers: `write_stata(version=, label=)`, `write_sas(version=, label=)`, `write_spss(compress=)`. An unknown keyword is Python's `TypeError`. `write_sas(format=)` and `write_stata(encoding=)`, which were ignored, go, with the code `IO_OPTION_IGNORED`.
- **Breaking: every writer takes a `Sample`;** `write_csv` and `write_parquet` took a polars frame too (write it with polars). `write_sas` raises on a `.sas7bdat` path: it writes SAS Transport, which SAS refuses under that name.
- **Breaking: labels are set on `sample.meta`, one setter per kind, a mapping for several variables:** `set_var_labels({var: label})`, `set_value_labels({var: {code: label}})`, `set_scheme({var: concept})`, `set_categories(var, categories, *, ordered=)`, `set_type(var, mtype)`. They change the store in place and return `None`. On `sample.meta` a name that is not a column raises `MISSING_COLUMNS` (it used to leave orphaned metadata); a standalone `MetadataStore` adds the variable. `sample.set_var_label`, `set_var_labels`, `set_value_labels`, `use_scheme`, `set_categories`, `set_type`, `meta.set_var_label` and `wrangling.apply_labels` go, each raising naming the new call; so do the codes `MISSING_LABELS`, `LABEL_KEY_NOT_IN_DATA`, `DATA_VALUE_NOT_LABELED` and `LABEL_VARIABLE_UNKNOWN`. `sample.meta` now follows the data: a column added by `mutate` has metadata, a removed one has none.
- **Breaking: `meta.summary(vars=None)` is the one review frame** (name, label, mtype, value labels, scheme, categories, unit, notes, source; an unknown name raises). `inspect`, `coverage`, `unlabeled` and `orphaned` go; `require`, `remove`, `rename_variables`, `infer_from_dataframe`, `align_to_dataframe` and `import_from_schema` are svy's to call and go private or away (`set` and `update` stay, for extensions). `VariableMeta.with_label`, `with_value_labels`, `with_scheme_ref`, `with_categories` and `clone` go private.
- **Breaking: `LabellingCatalog` keeps one name per action:** `pick` (use `get`), `register_many`, `add_schemes`, `list(concept=)` and `to_label` go, and with it `svy.metadata.Label`. `ValueLabel` and `SchemeEntry` are exported from `svy.metadata`; `MetadataSource` moves to `svy.enums`.
- **`svy.serialize.from_json` and `from_dict` check `schema_version`:** a payload written under another schema (a result read as a design) or another major version raises `PAYLOAD_SCHEMA_MISMATCH`, naming both; it used to decode into whatever fields still matched. A newer minor, which only adds fields, reads as before.
- The serialization design record no longer ships inside the package.
- **Breaking: a dataset is a name throughout `svy.datasets`:** `Dataset.slug` is `name`, `DatasetCatalog.slugs` is `names` and `get(slug)` is `get(name)`, `clear_cache(slug=)` is `clear_cache(name=)`, the catalog column is `name`, the `DatasetError` constructors take `name=`, and the code `DATASET_INVALID_SLUG` is `DATASET_INVALID_NAME`.
- **Breaking: `info(name)` describes a dataset in the types `load` gives:** `.design` is a `svy.Design` (it was a dict), and `.variables` maps each column to a `VariableMeta` whose value-label codes are numbers where they look like numbers, as the data holds them (they were strings, so `{"1": ...}` never matched the integer 1). `mtype` is `None` there: the type comes from the data, in `load(name).meta`. `VariableMeta.mtype` accepts `None` for that.
- **Breaking: `refresh=False` replaces `info(use_cache=True)` and `load(force_download=False)`.**
- **Breaking: `DatasetCatalog.to_polars()` uses the field names** (`name, title, version, n_rows, n_cols, size_bytes, license, source, tags`; it gave `slug, title, rows, cols, size_mb`), and `Dataset.summary()` goes. `DatasetError` is no longer re-exported from `svy.datasets`; import it from `svy.errors`.
- The draws are annotated as returning a `Sample`, or a `list[Sample]` with `n_draws`; `n` as an `int` or a mapping to `int`, which is what they accept; `add_stage(next_stage=)` as a DataFrame, LazyFrame or `Sample`.
- **Breaking: `update_data`, `set_design` and `update_design` return a new `Sample` and leave the caller's as it was,** as every other method does; `inplace=True` changes it in place. Code that ignored the return value keeps the old data or design, so assign it (`sample = sample.update_design(wgt="w2")`). `update_design(wgt=)` refuses a non-numeric weight (`WEIGHT_NOT_NUMERIC`), as `use_weight` did.
- **Breaking: `clone()` takes no arguments** and is an exact, independent copy. `clone(data=)` is `update_data()`, `clone(design=)` is `set_design()`, `clone(rep_wgts=)` is `update_design(rep_wgts=)`.
- **Breaking: `describe(columns=)` and `show_data(columns=)` are `cols=`,** as in wrangling; `describe(weight_col=)` goes, and `weighted=True` uses the design's weight.
- **Breaking: `Design.method` is `Design.variance`.**
- **Breaking: `svy.core` exports only the types with no other home** (`ChiSquare`, `FDist`, `DescribeResult`, `WgtAdjustment`, `Expr`, `SingletonInfo`, `StratumInfo`); `svy.core.Sample` and the other re-exports raise naming `svy.Sample`, `svy.enums.X` or `svy.typing.X`.
- **Breaking: `combine_samples` takes only its own keywords;** `adjust=` and `wave_labels=` are Python's `TypeError` instead of `PARAM_RENAMED`.
- **Breaking: `method=` defaults to `"taylor"` on every analysis** (estimation, `tabulate`, `ttest`, `ranktest`, `glm.fit`), which is what `None` meant; an explicit `method=None` raises `INVALID_TYPE`. The docstrings that said the method was auto-detected from the design are corrected.
- **Breaking: `variance_center` is a field of the replicate weights, beside `fay_coef`,** as R's `svrepdesign(mse=)` and Stata's `svyset, mse` set it once for the design. Every `RepWeights` kind takes `variance_center="rep_mean" | "estimate"` (default `"rep_mean"`), saved with the design and set on an existing one with `design.update_rep_weights(variance_center=)`. `tabulate`, `ttest`, `ranktest` and `glm.fit` now honour it; before, only estimation could centre on the full-sample estimate. `fay_coef=` and `variance_center=` leave the estimation calls: set them on the design. A design's `fay_coef=0.0` now means plain BRR; the per-call `fay_coef=0.0` could not undo a Fay design.
- **Breaking: print settings are set once for all of svy with `svy.set_print_options(width=, decimals=, use_labels=)`,** and for one object with its `style()`. Only the options passed change; `None` restores one. `SVY_PRINT_WIDTH` still applies when no width is set. These go: the `PRINT_WIDTH`, `DECIMALS` and `USE_LABELS` class constants; `set_default_print_width` on every class and `set_default_use_labels` on `Estimate` and `Table`; `set_print_width` on `Sample` and `Estimate`; `Table.set_decimals`; and assigning `decimals`, `print_width`, `use_labels` or `layout` on an `Estimate` or `Table` (`style()` sets them, and they still read). Each removed name raises naming its replacement.
- **Breaking: `show()` goes from `Table`, the t-test, rank-test and GLM results;** `print()` renders them. `GLMFit.style(exponentiate=, decimals=, print_width=)` returns a styled copy, so `print(fit.style(exponentiate=True))` replaces `fit.show(exponentiate=True)`.
- `style()` errors name `print_width` (they said `width`), `Table.style(decimals={...})` refuses unknown keys as `Estimate.style` does, and `Estimate.style(decimals=0)` is honoured; it fell back to the default.
- **Every result with `to_polars()` saves.** `GLMMargins` saves as `glm_margins` (`GLMMarginsData`), `SampleSize` as `sample_size` (`SampleSizeData`: the rows of its sizes and allocation frames) and `Power` as `power` (`PowerData`: the rows of its frame). A `ResultList` of any kind saves as `result_list` (`ResultListData`), each member in its own kind's form; it replaces `estimate_list` and `EstimateListData`. `svy.serialize.to_polars()` gives each the frame its live result gives, `component=` included for sizes, and `row_index` counts through a list's members.
- **Breaking: a t-test is one `TTest`, a rank test one `RankTest`,** replacing `TTestOneGroup`, `TTestTwoGroups`, `TTestByResult`, `RankTestTwoSample`, `RankTestKSample` and `RankTestByResult`. `by=` domains are rows, as in `Estimate` and `Table`: `TTest.estimates` holds a `TTestEst` per domain and group, and `tests` a `TTestRow` per domain (`diff, se, lci, uci, t, df, p_value`); `RankTest.tests` holds a `RankTestRow` per domain, two groups filling `diff` to `df` and more `f, df_num, df_den`, with the `levels` it compared. Read `result.tests[0].t` for `result.stats.t`, `result.tests[0].diff` for `result.diff[0].diff`, and `result.tests` for a by-result's members; a row's `by_level` is a tuple, one value per `by` variable. `ttest` and `ranktest` take several `by=` variables. `TtestEst` is `TTestEst`; `DiffEst` and `TTestStats` go. A rank test's `method_name` is `score`, holding the `score=` name (`"kruskal-wallis"`, also for two groups) or `score_fn`'s name; the frame's `method` column is `score`, and `group_var`/`group_levels`/`groups` are `group` and `levels`. `to_polars(component=)` takes `"tests"` (was `"test"`). `style(use_labels=)` on both prints codes instead of labels. The old names raise naming the new.
- **Breaking: saved results are `svy-result/1.0`, designs `svy-design/1.0`.** Fields take their Python names: `prob` is `p`, `q_method` `quantile_rule`, `yhat` `est`, `where_clause` `where`, `method` `variance` (`EstimateData`, `ContrastData`), and `rowvar`, `colvar`, `rowvals`, `colvals` are `row`, `col`, `row_levels`, `col_levels`; `TableData.type` and `GLMCoefData.wald_adj` go. The four t-test kinds are one, `ttest` (`TTestData`), and rank tests save as `ranktest` (`RankTestData`). A 0.x payload is refused with `PAYLOAD_SCHEMA_MISMATCH`, which says svy before 2026.0 wrote it; read it with `svy<2026`, or rerun the analysis. `DiffEstData`, `TtestEstData`, `TTestStatsData` and the four t-test `*Data` classes go.
- **Breaking: calls that give several results return a `ResultList`,** one generic list (`svy.estimation.ResultList`, also `svy.glm.ResultList`) replacing `EstimateList` and `GLMMarginsList`. It is still a `list`; `to_polars()` stacks the members' frames, and printing shows estimates as one table and other results one after another, as before. `EstimateList.contrast()` goes: it worked only on a list of one, so call `contrast()` on the member (`result[0].contrast(...)`); `CONTRAST_LIST_AMBIGUOUS` goes with it. The old names raise naming `ResultList`. A list saves as `result_list` (see below).
- **Breaking: every random step takes `rng=`, not `rstate=`,** as the Scientific Python ecosystem's SPEC 7 names it: `srs`, the `pps_*` methods and `multistage`; `create_bs_wgts`, `create_brr_wgts` and `create_jk_wgts`; `show_data`; and `Singleton(rng=)`, saved as `rng` in `svy-design/1.0`. It accepts what `numpy.random.default_rng` does (an int, a `SeedSequence`, a `Generator`, a legacy `RandomState`, or `None`) and draws as `rstate=` did, so every seeded result is unchanged. A legacy `RandomState` draws as `default_rng` of it does; under `rstate=` it gave a fresh seed in `n_draws=` and `show_data` on every call. `rstate=` is Python's `TypeError`. The type alias is `svy.typing.RNGLike` (was `RandomState`, in `svy.typing` and, with fewer types, `svy.utils`), and `svy.utils.seed_from_random_state` is `seed_from_rng`; the old names raise naming the new. `Expr.sample(seed=)` and `Expr.shuffle(seed=)` keep polars' name.
- **Breaking: the error factories `reserved_columns` and `weight_overwrite` take `cols=`,** as every column-list parameter in svy does; `columns=` is Python's `TypeError`. Their messages are unchanged.
- **Breaking: `tabulate(rowvar, colvar)` is `tabulate(row, col)`,** and a `Table` names them `row`, `col`, `row_levels` and `col_levels` (were `rowvar`, `colvar`, `rowvals`, `colvals`); a cell's levels are `CellEst.row` and `.col`, and `to_polars(tidy=False)` names those columns `row` and `col`. The old keywords are Python's `TypeError`; the old attributes, and the unset `Table.type`, raise naming the new.
- **Breaking: a result's domain is `where`, not `where_clause`,** on `Estimate`, `GLMFit` and the t-test and rank-test `by=` results, and on their saved records (`EstimateData.where`, ...). **`Estimate.method` and `Contrast.method` are `variance`,** as the other results and every frame already name it; `Contrast(variance=)`. The old names raise naming the new.
- A contrast of a GLM fit carries the fit's variance method (`"Taylor"`, `"Bootstrap"`, ...) in `variance`; it said `"GLM"`.
- **Breaking: `glm.fit(drop_nulls=)` defaults to `False`,** as on every other analysis: a missing response or covariate raises `MISSING_VALUES` naming the columns instead of leaving the row out of the fit unannounced. Pass `drop_nulls=True` to fit the complete rows, as before; they keep their place in the variance.
- **Errors on a `Sample` used as a DataFrame name the fix.** `svy.Sample(sample)` says it is a `Sample` already; `sample.shape`, `group_by`, `columns` and other DataFrame names point to `sample.data`, and `with_columns`, `select`, `drop`, `rename` and `write_parquet` to the svy call that keeps the design; `svy.read_stata` and the other moved readers say they return a `Sample`.

### Removed

- **Breaking: `mean(as_factor=)`.** `prop()` estimates the same thing, with `ci_method=`; `total(as_factor=)` stays.
- **Breaking: `prop(ci_method="beta")`.** It was Korn–Graubard without the cap of the effective sample size at `n`; `ci_method="korn-graubard"` gives the same interval wherever that cap does not bind (design effect at least 1) and a one-sided interval at 0 and 1.
- **Breaking: `corr(kind=)`.** Its one value was `"pearson"`, which `corr()` estimates. The codes `CORR_KIND_NOT_IMPLEMENTED` and `CORR_KIND_UNKNOWN` go with it; `CORR_METHOD_IS_KIND` becomes `CORR_METHOD_IS_COEFFICIENT`.
- **Breaking: `Estimate(rstate=)`,** which nothing read.
- **Breaking: `use_labels=` on `tabulate`, `ttest` and `ranktest`.** Results always keep the value labels; show or hide them on the result, with `table.style(use_labels=)` or `to_polars(use_labels=)`.
- **Breaking: the `Table` builder methods** `add_estimate`, `add_param`, `extend_estimates`, `extend_params`, `set_stats`, `set_levels`, `update`, `fill_missing`, `one_way` and `two_way`, and `CellEst.from_param`. A table is read-only; `tabulate()` builds it.
- **Breaking: `Table.to_dataframe()`** (use `crosstab()`, which it called with other defaults), **`Table.to_records()`, and `to_dict()` on `Table` and the t-test and rank-test results.** For records use `to_polars().to_dicts()`; for the whole result, `svy.serialize.to_dict()`.
- **Breaking: `Table.type`, `Table.is_crosstab` and `svy.enums.TableType`.** A table is two-way when `col` is set.
- **Breaking: `glm.fit(use_labels=)`.** A categorical term's levels print by their value labels whenever the column has them.
- **Breaking: `to_dict()` on `GLMFit`, `GLMCoef`, `GLMStats`, `GLMPred` and `GLMMargins`; `conf_level` on `GLMPred` and `GLMMargins`** (it is `1 - alpha`); **`GLMFit.feature_names`** (`keys()`) **and `GLMFit.term_info`** (now private); **`GLMCoef.wald_adj`**, which nothing set, and the saved `GLMCoefData.wald_adj`.
- **Breaking: `calibrate_matrix(weights_only=)`.** The call returns the calibrated sample, leaving the caller's alone; the weights are `out.data["calib_wgt"]`.
- **Breaking: `rake(display_iter=)`,** which printed to stdout. Non-convergence reports through `on_nonconvergence`.
- **Breaking: `svy.Cap`,** a second name for `svy.Threshold`, **and `svy.weighting.TrimResult`,** which nothing public returned.
- **Breaking: `wrangling.drop` and `wrangling.select`,** aliases of `remove_columns` and `keep_columns`; they raise a guiding error naming those.
- **Breaking: `Sample.set_data`** (`update_data`), **`use_weight`** (`update_design(wgt=)`), **`rep_wgts` and `n_reps`** (on `sample.design`), **`dtypes` and `n_columns`** (`sample.data.schema`, `sample.data.width`) **and `internal_columns`.** Each raises naming its replacement.
- **Breaking: `Design.specified_fields`** (`columns()`), **`fill_missing`** (`update()`) **and `show()`** (`print(design)`).

### Fixed

- **`glm.fit` with a design column as a covariate.** Using the weight, the offset or a replicate weight as a covariate (`glm.fit("y", x=["pw"])` with `pw` the weight) raised `ValueError: Failed to prepare data` from a duplicate column in the model frame. The fit now runs and matches R's `svyglm`.
- **BRR and paired jackknife undercounted variance strata when PSU IDs repeat across strata.** This could halve the degrees of freedom and pair PSUs from different strata. Contributed by @chenyangsu (#470).
- **`ranktest(by=)` where domains compare different numbers of groups.** A domain left with two levels of `group` (by `where=`, or by its data) beside domains with three raised an internal shape error; each domain now gets its own test, a t test for two groups and an F test for more, matching R's `svyranktest` on each domain.
- **Taylor SEs of totals after `poststratify(shares=)` and `rake(shares=)` carry the variance of the free weight total.** `poststratify(shares=)` and a bounded `rake(shares=)` linearized a different estimator (the SE of a total could be 20% low to 45% high), and an unbounded `rake(shares=)` held the total fixed, so `total("one")` had SE 0. Totals now match the delta method and R's `svycontrast`; means, proportions and ratios are unchanged. Thanks to @soodoku for the report and the fix (#452).
- **Negative binomial fits with an estimated `theta` credit a calibration in their SEs.** After `poststratify`, `rake` or `calibrate`, the coefficient and `theta` SEs answered as if the weights were fixed (a fixed-`theta` fit already credited it); they now match R's `svymle` on the calibrated design, with `where=` too. Thanks to @soodoku (#456).
- **Taylor SEs of `cov()` and `corr()` credit a calibration**, as R's `svyvar` does. After `poststratify`, `rake` or `calibrate` they answered as if the weights were fixed. Thanks to @soodoku (#457).
- **Replicate weights after `poststratify(shares=)` and `rake(shares=)` keep each replicate's own total.** Every replicate was scaled to the full-sample total, so `method="replication"` gave `total("one")` an SE of 0 and left the variance of the weight total out of other totals' SEs. Each replicate now keeps its own in-scope total, bounded raking included, as the Taylor variance does. Thanks to @soodoku (#458).
- **The adjusted Wald F of a GLM (`stats.wald_adj`) reports the denominator df its p-value uses,** `d - p + 1`, instead of the design df `d`. The statistic and p-value were already right.
- **Every weighting method checks that its replicate columns `<wgt_name>1..R` are free, not just `<wgt_name>`, before any work.** `trim` silently overwrote an existing `<wgt_name>1`, and no method checked those names. `WGT_NAME_EXISTS` names the taken columns, and its suggested name avoids them.
- **Replicate weights from a frame with a missing stratum or PSU.** BRR, jackknife and Rao-Wu bootstrap raise `MISSING_VALUES` naming the column, instead of a `TypeError` or a false singleton or odd-PSU-count error. With `drop_nulls=True` those rows are left out before PSUs are paired and singletons checked, as they already were before the replicates were computed; the paired jackknife no longer fails on a variance stratum left with one PSU. A missing value in one column of a multi-column stratum or PSU is now dropped too.
- **Printed results carry colour codes only on a terminal or in a notebook.** Printed to a file, a pipe or a log, they are plain text, as rich decides for `sys.stdout`; `NO_COLOR` and `FORCE_COLOR` apply.
- **A number too wide for its column folds onto the next line instead of losing its last digits to "…",** in estimates, result lists, contrasts, GLM coefficients, margins and sample sizes, as tables and t-tests already did. A total near 1e11 lost digits at the default width.
- **A two-way table's plain-text print sets its Rao-Scott tests apart from the table with a blank line,** as the rich print and t-tests already did.
- **An accessor from `register_sample_accessor` acts on the sample it is read from.** A sample derived after the accessor was first used (`update_data`, `update_design`, `clone`, `wrangling` calls) answered with the parent's accessor and worked on the parent's data.

## [0.37.0] — 2026-11-09

Requires [`svy-rs`](../svy-rs/CHANGELOG.md) 0.21.0, which carries the kernel changes below.

### Added

- **`Power().mde_mean`, `mde_prop`, `mde_means` and `mde_props` give the minimum detectable effect.** Given `n` and `power`, they return the smallest effect on the `direction="upper"` or `"lower"` side of the null that the test detects, in `.effect` (alternative = null + effect); `n`, `deff`, `resp_rate`, `pop_size`, `method`, `var_mode`, `rho`, `overlap` and per-stratum maps mean what they mean in the power methods, and the power at the returned effect is `power`. `power` must exceed `alpha`; an equivalence test has no minimum effect (`INVALID_VALUE`); `POWER_UNREACHABLE` when no proportion reaches the power. Experimental.
- **Breaking: `rake(bounds=)` holds g within the bounds instead of checking it afterwards.** Raking used to run unconstrained and raise `BOUNDS_EXCEEDED` when a factor fell outside; it now solves the raking distance with g held in `(lo, hi)`, as R's `calibrate(calfun="raking", bounds=)`, in the main and every replicate weight. Margins no g within the bounds can meet stop at `max_iter` with `WEIGHTING_NOT_CONVERGED` (or keep the last iterate with `on_nonconvergence="warn"`). The solve takes R's Newton step when it helps and otherwise a damped one, so it reaches R's weights wherever R converges and also converges where R's step cycles, e.g. bounds that do not even bind. A bounded rake is recorded for variance as R records it, a GREG calibration on the margins' indicator matrix (with `shares`, on their composition only); Taylor SEs match R. `bounds=` with `trimming=` raises `NOT_SUPPORTED`; `tol` and `max_iter` are validated. The `BOUNDS_EXCEEDED` code is removed: nothing raises it any more.
- **Bounded calibration.** `calibrate(bounds=(lo, hi))` and `calibrate_matrix(bounds=)` hold the factor g = new/old weight within the bounds during the solve, as R survey's `calibrate(bounds=)` with the linear distance (`grake`), instead of raising `NOT_SUPPORTED`. New `tol=` (default `1e-7`, R's `epsilon`: every control within `|achieved - target| / (1 + |target|)`) and `max_iter=` (default `50`, R's `maxit`) apply with bounds. A solve that stops short raises `WEIGHTING_NOT_CONVERGED` naming the domains or replicate weights, or with `on_nonconvergence="warn"` keeps the last iterate, as R's `force=TRUE`. Weights far below the controls are rescaled first, as in R. Weights, Taylor SEs and replicate weights match R. `bounds=` with `trimming=` raises `NOT_SUPPORTED`; no side set keeps the closed form.
- **A saved estimate keeps its covariance (`svy-result/0.13`).** `to_dict`/`to_json` write `covariance` (rows and columns in `estimates` order, so the variance of a difference of two domains is `c[i,i] + c[j,j] - 2 c[i,j]`) and `covariance_filled`, which is false when each row was estimated alone, as `median(by=)` does, and the off-diagonals are zeros rather than a covariance. Older payloads decode with `None`.
- **A saved tabulation and t-test by domain keep their value labels (`svy-result/0.13`).** `TableData` stores the labels of its row and column variables, and the t-test-by kinds those of their `by` variables, for the levels present, in the estimate's `labels` shape. With the bundled datasets in codes, a payload no longer shows `1`/`2` where the sample says Rural/Urban. Older payloads decode with `None`.

### Changed

- **Tabulation and `by=` estimates do less per call.** `tabulate` keeps the design keys the sample already holds instead of rebuilding them on every call (about 30% faster), and estimation builds its `by` key as text directly instead of as a categorical it then cast back (`mean(by=)` about 25% faster). Results are unchanged.
- **Breaking: every result's `to_polars()` gives the full record of each row.** Columns run identity, levels, numbers, settings, so a frame reads without its result:
  - identity first: `y_var` (and `x_var` for a ratio or a pair, `group_var` for a test, `term` for a GLM), on every frame; correlation pairs' `y`/`x` and an estimate list's leading `y`/`x` become `y_var`/`x_var`;
  - numbers named alike: `est, se, lci, uci, cv`, then the test as `t, df, p_value` or `f, df_num, df_den, p_value`, then `n`. GLM `estimate, std_err, conf_low, conf_high, statistic` become `est, se, lci, uci, t` (`odds_ratio` and the other ratio names stay with `exponentiate=True`); margins' `margin`, a prediction's `yhat` and a t-test's or rank test's `diff` become `est`; the k-sample rank test's `chisq, f_stat, ndf, ddf` become `f, df_num, df_den`; `df` is Float64 everywhere;
  - settings last: `param`, `variance` (`"Taylor"` or the replicate method, now stored on tables, t-tests, rank tests and GLM results too), `alpha`, and where they apply `share_of`, `units`, `alternative`, `mean_h0`, `paired`, `method`, `family`, `link`, `margin_type`. `table_type` is dropped;
  - tables gain `cv`; rank tests lose `to_polars("estimates")`, which was always empty; `GLM.to_polars()` takes `exponentiate=` as the fit does.

  A variable named like one of these columns raises `RESULT_COLUMN_CLASH`.
- **Breaking: untidy t-test and rank-test frames give `by` as a list and `by_level`/`by_label` as structs keyed by variable, with one `by` variable too**, as untidy estimate frames do. An empty estimate or table keeps its number and settings columns instead of returning a frame with none.
- **`import svy` no longer loads `scipy.stats` or `scipy.optimize`**, which the size and power code imported at module level; they load on the first call that needs them. `import svy` takes about half the time it did.
- **Tables, t-tests and rank tests export their levels as estimates do.** `Table.to_polars()` gives each level in its column's type (Float64 `1.0`, Boolean `true`, no longer the text `"1"`, `"true"`) with a `<var>_label` column beside each labelled variable; t-tests and rank tests by domain add one for each labelled `by` variable (`by_label` with `tidy=False`). `to_polars(use_labels=)` switches them off: on `Table` it defaults like `Estimate`, on t-tests and rank tests it defaults to on and also drops the group's label column. A name taken by a variable raises `LABEL_COLUMN_CLASH`, as for estimates.
- **Taylor quantiles and medians are about twice as fast.** Their confidence limits invert the weighted CDF the kernel estimated from, instead of filtering, sorting and summing the data again in Python; results are unchanged. Needs svy-rs with `return_cdf`.
- **GLM fits are about three times as fast, replicate quantiles and medians about 40% faster, and replicate estimates by domain 15–30% faster.** Estimates are unchanged except GLM fits, whose sums run in a different order: estimates and SEs can move in the last digits (at most 5e-14 in the cases compared).

### Fixed

- **`ttest` and `ranktest` by several variables export their domains.** `to_polars()` raised `unhashable type: 'list'`; it now gives one column per `by` variable, in the column's type (a struct keyed by variable with `tidy=False`). The rows carry the levels as a tuple, no longer as joined text, and a saved multi-by t-test loads back.
- **A k-sample `ranktest` by domain names each row's domain** in `to_polars()`; its rows had no `by` column at all.

## [0.36.0] — 2026-10-28

Requires [`svy-rs`](../svy-rs/CHANGELOG.md) 0.20.0 and [`svy-io`](../svy-io/CHANGELOG.md) 0.8.0, which carry the kernel and reader/writer changes below.

### Added

- **`Power().compare_means` and `compare_props` give the power of the two-group comparisons.** `n` is group 1's size (group 2 gets `alloc_ratio * n`) or the `(n1, n2)` pair `SampleSize().compare_*` returns; `deff`, `resp_rate` and `pop_size` take one value or a `(group 1, group 2)` pair; `var_mode`, `rho`, `overlap`, `delta` and `two_sides` mean what they mean in sizing, and full overlap reproduces a paired test (Stata `power pairedmeans`). Experimental, like the rest of `Power`.
- **`SampleSize.test_mean` and `test_prop` size a one-sample test, and the new experimental `svy.Power` gives its power given n.** `test_mean(mu0, mu1, sigma)` and `test_prop(p0, p1, method="wald"|"score"|"arcsine")` follow `compare_*` (`two_sides`, `delta` margin or equivalence, `alpha`, `power`, `deff`, `pop_size`, `resp_rate`, per-stratum mappings, `INFEASIBLE_DESIGN` when the effect does not clear the margin); `Power().test_mean(..., n=)` and `test_prop` invert the same deff, FPC and nonresponse steps exactly, count both tails, and return `.power`, `.effect`, `.rows` and `to_polars()`. z tests only; matches R and Stata `power onemean ..., knownsd` / `power oneproportion`. New codes `SIZE_METHOD_MARGIN` and `POWER_N_EXCEEDS_POPULATION`; new `svy.enums.OnePropTestMethod`.
- **`deff=` works with `method="replication"`.** `mean`, `total` (also `as_factor=True`), `prop`, `ratio`, `corr` and `cov`, with `by=` and `where=`, report the replicate variance over the same SRS reference as Taylor (`"wor"` = R `deff=TRUE`, `"wr"` = `deff="replace"`); it was silently `None`. Mean, total and proportions match R `svrepdesign` to 1e-8. The ratio's deff uses the replicate variance svy reports, where R's replicate `svyratio` deffs the linearized total. `"wor"` raises `DEFF_NOT_COMPUTABLE` under rescaled weights, as on Taylor.
- **`svy.io.write_sav` takes text user-missing codes for string columns**, as haven's `write_sav` does (`user_missing={"s": {"na_values": ["x"]}}`); a range on a string column, which SAV cannot store, raises instead of being dropped.
- **`svy.utils.deprecated_param(old, new, since=, remove_in=)`** keeps a renamed keyword working through a deprecation period: `old=` warns (`DeprecationWarning` naming `new=`, at the user's line) and is passed on as `new=`; both together raise `UsageError.TypeError` (`PARAM_GIVEN_TWICE`). Stack one per renamed keyword.
- **`@experimental` (`svy.utils`) and `svy.errors.ExperimentalWarning`.** A decorated function warns once per session (`EXPERIMENTAL`), notes every result it returns (`note: Experimental method [EXPERIMENTAL]`, kept in saved payloads) and says so in its docstring. The warning is not recorded in `sample.warnings`, and filtering it out keeps the result note. An experimental feature may change in any release without a deprecation period.
- **Every error and warning links to its code.** `docs_url` defaults to the code's entry in the new reference page, https://svylab.com/docs/svy/reference/codes.html, and errors print it as `Docs:`. The page lists every code with the class it is raised as, its message and hint; `scripts/render_codes.py` writes it from the source.
- **Findings print.** `print(sample.warnings)` lists each finding as a block of `Level`, `Code` and `Detail` lines, and a single finding (`SvyWarning`) prints as a panel like an error, marked by its level (ℹ info, ▲ warning) instead of ✗.
- **Results keep the warnings their call raised (`svy-result/0.11`).** Estimates, tables, t-tests, rank tests and GLM fits hold every WARNING-level finding of the call in `findings`, also when the sample's store already recorded it on an earlier call, so a repeat `glm.fit` still carries `GLM_SEPARATION`. Each prints once as `note: title [CODE]`, and saved results carry them as `findings` (code, level, title, detail, hint, var, got; INFO left out; `None` when empty or decoded from an older payload).
- **A paired t-test names its two variables (`svy-result/0.10`).** `ttest(y, y_pair=...)` results, with or without `group=` or `by=`, carry `pair = (y, y_pair)`, serialized too, and print `Y = 'y' - 'y_pair'`; `y` still holds the difference's name. `None` when unpaired or decoded from an older payload.

### Changed

- **BREAKING: `svy.datasets.load(name)` returns a ready `Sample`**: the data, its design (`info(name).design`) and its variable and value labels in `sample.meta`, so `svy.datasets.load("hld_sample_wb_2023").estimation.mean("pc_exp")` needs no `svy.Design` or `svy.Sample` call. `load` keeps only `source=` and `force_download=`: for the frame use `.data`; for `n`, `rate`, `by`, `where`, `select`, `order_by`, `order_type` and `rstate` use the `Sample` tools (`wrangling.filter_records`, `keep_columns`, `selection.srs`, ...) or `where=` at estimation, which keeps the design's PSUs and strata; for `lazy=True` use `.data.lazy()`.
- **BREAKING: the bundled datasets hold codes, not label text** (version 2.0.0, so cached copies are not reused). Filters and mappings on label text now raise: write `svy.col("urbrur") == 2`, not `== "Urban"`, and key controls and sample sizes by code (`{"urbrur": {2: 38_322, 1: 19_545}}`), or by the full stratum where codes repeat across stratum variables (`geo1` and `urbrur` both use 1 and 2); `svy.datasets.info(name).variables` lists each code's label (`water` 96 is *Other*, `geo2` 96 a district). Printed results show the labels, and `svy.Cat("urbrur", ref="Urban")` still resolves through them. The household and individual samples are re-drawn by the current selection code, so their rows and estimates differ from 1.0.0: `hld_sample_wb_2023` keeps 825 households, other ones, and `ind_sample_wb_2023` has 3,140 individuals, not 3,246. `panel_syn_2026` (1.1.0, same data) labels `sex`, `urban`, `age_grp`, `emp` and `resp`. A remote copy cached by an earlier svy is read offline again once the catalog has been reached, because the cache now keeps each file's registry entry beside it.
- **BREAKING: `svy.datasets.info()` replaces `catalog()`, and `info(name)` replaces `describe(name)`**; the old names raise `NAME_MOVED` naming the new call.
- **Weighting no longer depends on the units of the weights.** `calibrate` with redundant controls whose totals disagree gives the same weights at any scale (they were rounding noise for large values; the result now differs from R's `grake` there, which svy reports as `CALIBRATION_NOT_MET` by default), and `normalize`, `rake` and `adjust` handle weights in very small units instead of treating their sums as zero.
- **`calibrate(scale=)` must be finite and greater than 0 in every row**, raising `WeightingError.ValueError` (`INVALID_RANGE`); a zero or negative scale was replaced by 1e-10 and gave extreme weights without a word.
- **`corr` and `cov` over a `where=` domain with no weight return a NaN row** (n 0, df 0), as `mean`, `median` and their own `by=` rows do, instead of an empty result.
- **BREAKING: the top level holds what you write.** `svy.__all__` goes from 115 names to 39: `Sample`, `Design`, `PopSize`, `Singleton`, `combine_samples`, the replicate-weight classes, the expressions (`col`, `when`, ...), the model terms (`Cat`, `Cross`, `Cap`, `RE`), the inputs (`estd`, `SampleSize`, `Target*`, `Threshold`, `TrimConfig`), `SvyError`, `SvyWarning`, and the modules `datasets`, `io` and `serialize`. The rest moved to their package: readers and writers to `svy.io`; result types to `svy.categorical`, `svy.estimation`, `svy.regression`, `svy.selection` and `svy.weighting`; enums to the new `svy.enums`; type aliases to the new `svy.typing`; `DatasetError`, `LabelError`, `ModelError` and `SerializationError` to `svy.errors`; logging and seeding helpers to `svy.utils`; `register_sample_accessor` to `svy.extensions`; `ChiSquare`, `FDist`, `DescribeResult`, `SingletonInfo`, `StratumInfo` and `WgtAdjustment` to `svy.core`. `svy.read_sas` raises `NAME_MOVED` naming `svy.io.read_sas` (Python's own `ImportError` for `from svy import read_sas`), and `Sample.to_code()` writes `svy.io.read_parquet`.
- **BREAKING: a warning is one object.** `SvyWarning` is now the Python warning class, replacing `SvyUserWarning`, and carries the fields an error does (`code`, `title`, `detail`, `hint`, `got`, ...). The instance recorded in `sample.warnings` is the one `warnings.catch_warnings` hands back, so read `w.message.code` instead of parsing the text. Filter with `category=svy.SvyWarning`; `str(warning)` is still `"[CODE] title: detail"`, so message filters keep working; a warning that had no code (the dataset catalog fallback, accessor overwrites, a few readers) now starts with `[SVY_WARNING]`, so a filter on its first words needs that prefix. `svy.SvyUserWarning` raises `UNKNOWN_NAME` naming `svy.SvyWarning`.
- **BREAKING: errors and warnings live in `svy.errors`.** `SvyWarning`, `Severity`, `WarnCode` and `WarningStore` move there from `svy.core.warnings`, which is removed; `IoError`, `SingletonError`, `UsageError` and `UnknownNameError` join `svy.errors.__all__`. The modules inside are private: import from `svy.errors`, not `svy.errors.model_errors`.
- **BREAKING: `to_dict()` has one shape for errors and warnings**: the fields plus `type` and `level` (`"ERROR"`, `"WARNING"`, `"INFO"`), without the `{"error": ...}` / `{"warning": ...}` envelope; a warning adds `var`, `rows` and `ts`. `WarningStore.to_dicts()` and `to_polars()` use it, and so do the findings in GLM and t-test `to_dict()`.
- **BREAKING: errors and warnings name the part of svy that raised them.** `DesignError`, `SingletonError`, `EstimationError`, `ModelError`, `WeightingError`, `SelectionError`, `LabelError`, `DataError`, `IoError`, `DatasetError` and `SerializationError` in `svy.errors`, each with a warning class of the same area (`ModelWarning`, `WeightingWarning`, ...). `UsageError` covers svy's API used the wrong way: unknown or removed names, wrong arguments, and option values every call shares (`alpha`, `on_*`). Each error is also the builtin it is: `ModelError.ValueError` is caught by `except ModelError`, `except ValueError` and `except SvyError`, and tracebacks read `svy.errors.ModelError.ValueError`. Warnings take their area's class, so `warnings.filterwarnings("ignore", category=svy.errors.WeightingWarning)` silences one area; `category=svy.SvyWarning` still silences all, and Python prints the class (`WeightingWarning: [CODE] ...`). Errors without a code take their area's default (`DESIGN_ERROR`, ...).
- **BREAKING: `sample.warn()` takes the warning**, `sample.warn(DataWarning(code=..., title=..., detail=..., where=...))`, instead of its fields as keywords; so does `emit_finding()`. `to_dict()["type"]` and `repr()` name the class with its kind (`"ModelError.ValueError"`). Selection findings with no sample to record them on are raised with their code, not as an uncoded message.
- **BREAKING: one list of codes, `svy.errors.Code`.** Every error and warning code is a member, grouped by the part of svy that raises it, and a code means one thing in one area (the shared constructors' codes, such as `INVALID_CHOICE`, are raised by any area). `WarnCode` is gone, with its nine members svy never raised; `svy.errors.WarnCode` raises naming `Code`. `err.code` stays plain text, so it equals both `Code.GLM_SEPARATION` and `"GLM_SEPARATION"`.
- **BREAKING: non-convergence codes.** Weighting reports `WEIGHTING_NOT_CONVERGED` whether `on_nonconvergence` raises or warns (it raised `CONVERGENCE_FAILED` and warned `MAX_ITER_REACHED`); a GLM that stops at `max_iter` warns `GLM_NOT_CONVERGED`.
- **Warnings that had no code have one, and an area.** The dataset catalog fallback (`DATASET_CATALOG_OFFLINE`, `DATASET_BUNDLED_SUBSET`), SAS and Stata export (`IO_OPTION_IGNORED`, `IO_LABELS_NOT_WRITTEN`, `IO_BLANK_ROWS_LOST`, `IO_TEMPORAL_AS_NUMBER`), allocation (`ALLOCATION_EXCEEDS_FRAME`, `ALLOCATION_CAPPED`, `ALLOCATION_MIN_N_IGNORED`) and an overwritten `Sample` accessor (`ACCESSOR_OVERWRITTEN`, a `UsageWarning`, new). Their message reads `"[CODE] title: detail"`, so a filter on its old first words needs the code instead.
- **BREAKING: bad input to estimation raises svy errors.** A column missing from the data raises `DataError.KeyError` (`MISSING_COLUMNS`) naming the parameter it came from (`y`, `x`, `by`, `where`, `group`, `cols`) instead of polars' `ColumnNotFoundError`; a text column where a number is needed raises `COLUMN_NOT_NUMERIC` instead of polars' `InvalidOperationError`. Missing values (`MISSING_VALUES`), `method=` (`INVALID_CHOICE`, `INVALID_TYPE`), replication without replicate weights (`REP_WGTS_MISSING`), quantile `p` (`QUANTILE_P_INVALID`) and `q_method`, `ci_method`, `prop()` of a continuous variable (`PROP_NOT_CATEGORICAL`), `estd()` without a key (`ESTD_KEY_MISSING`), contrast arithmetic with a non-number (`CONTRAST_OPERAND_INVALID`) and an estimate's print options raise their area's error, still a `ValueError` or `TypeError`; a non-numeric `p` is now a `TypeError`.
- **BREAKING: bad input to selection raises svy errors.** `n` that is negative, fractional or not finite raises `SelectionError.ValueError` (`SELECTION_N_INVALID`) instead of an `OverflowError` from the kernel or a silent truncation (`n=1.5` drew 1), and a non-numeric `n` a `TypeError` (`INVALID_TYPE`); `n` beyond a group without replacement raises `SELECTION_N_EXCEEDS_GROUP`. A missing `by`, `order_by` or `where` column raises `SelectionError.KeyError` (`MISSING_COLUMNS`) naming the parameter instead of polars' `ColumnNotFoundError`; an unknown `order_type` raises `INVALID_CHOICE` instead of sorting ascending; an `rstate` that is not a seed, `Generator` or `SeedSequence` raises `UsageError`, and a negative seed `INVALID_RANGE`.
- **BREAKING: bad input to `svy.io` raises the right svy error.** An argument a reader or writer does not take raises `UsageError.TypeError` (`UNKNOWN_ARGUMENT`, with a did-you-mean) instead of `IO_READ_FAILED`; an option the engine rejects (`compress=`, `version=`) stays a `ValueError` (`IoError.ValueError`) instead of becoming an `OSError`; a missing `columns=` entry raises `IoError.KeyError` (`MISSING_COLUMNS`); a `path` that is not a str or `Path`, or writing something that is not a `Sample` (or, for CSV and Parquet, a polars frame), raises `INVALID_TYPE` instead of a bare `TypeError` or `AttributeError`. `scan_*` failures are reported as reads, not writes.
- **BREAKING: bad input to `SampleSize` raises svy errors.** A goal input that is not a number raises `SelectionError.TypeError` (`INVALID_TYPE`) naming it, instead of a bare `AssertionError` (which `python -O` skipped); an unknown `method=` or `var_mode=` raises `INVALID_CHOICE`; per-stratum mappings with different strata, or an empty one, raise `UsageError.ValueError` (`MAPPING_KEYS_MISMATCH`); Fleiss's method with `moe >= 0.5` raises `INVALID_RANGE` instead of `ZeroDivisionError`. Values that gave a wrong size without a word now raise: `pop_size <= 0` (the correction was skipped; `None` still skips it), `alloc_ratio <= 0` (n of about 1.9e14), `group_labels` that are not two strings (`GROUP_LABELS_LENGTH`), a non-bool `two_sides` (`"no"` ran two-sided) and `allocate(min_n=)` below 0.
- **BREAKING: a missing stratum, PSU or weight raises at estimation, with or without `drop_nulls`.** `drop_nulls=True` deleted such rows without a word, taking their PSU out of the variance; estimation, `tabulate`, `ttest`, `ranktest` and `glm.fit` now raise `MISSING_VALUES` naming the column, inside or outside a `where` domain. Fill those values or remove the rows (`wrangling.filter_records`) first. Rows missing an analysis value are unchanged: with `drop_nulls=True` they leave the estimate and keep their place in the variance, which the `MISSING_VALUES` hint and the docstrings now say instead of "leave those rows out". `glm.fit` defaults to `drop_nulls=True`, so a GLM on such data raises without the argument.
- **BREAKING: bad input to `tabulate`, `ttest` and `ranktest` raises svy errors.** A missing `rowvar`, `colvar` or `where` column in `tabulate` raises `DataError.KeyError` (`MISSING_COLUMNS`) instead of polars' `ColumnNotFoundError`; a `group=` with the wrong number of levels in the analysis domain raises `EstimationError.RuntimeError` (`TEST_GROUP_COUNT`), still a `RuntimeError`, instead of the kernel's bare one; an unknown `units=`, `score=` or `to_polars(component=)` raises `INVALID_CHOICE`; print widths and decimals on tables and test results raise `EstimationError`, and setting an attribute on a `Table` raises `EstimationError.AttributeError` (`TABLE_FROZEN`). An unknown `alternative=` raised nothing and returned a one-sided `"greater"` p-value; it now raises `INVALID_CHOICE`.
- **BREAKING: bad input to `Design`, `Sample`, replicate weights, expressions and thresholds raises svy errors.** Design fields of the wrong type or empty raise `DesignError` (`INVALID_TYPE`, `INVALID_VALUE`, new and shared); a frame missing a design column or holding text where a number is needed raises `DataError` (`MISSING_COLUMNS`, `WEIGHT_NOT_NUMERIC`, `COLUMN_NOT_NUMERIC`), each still the `ValueError`, `KeyError` or `TypeError` it was; `case_id` problems raise `CASE_ID_INVALID`; `n_reps`, `df`, `fay_coef` and other replicate-weight settings raise `DesignError` (a non-integer `n_reps` no longer fails on a comparison); `Design` is frozen with `DESIGN_FROZEN`; `svy.col`, `svy.lit`, `svy.when` and `svy.coalesce` raise `DataError`; `svy.Threshold` raises `WeightingError` (`THRESHOLD_INVALID`); `svy.Sample(df, "w")` raises `INVALID_TYPE` instead of an `AttributeError`, and `combine_samples` suggests the keyword you meant.
- **BREAKING: the last builtin raises in weighting are svy errors.** An argument a weighting method does not take raises `UsageError.TypeError` (`UNKNOWN_ARGUMENT`, still Python's wording, with a did-you-mean hint); a text auxiliary in `calibrate` raises `DataError.TypeError` (`COLUMN_NOT_NUMERIC`) instead of polars' `InvalidOperationError`; a non-numeric `scale=` raises `INVALID_TYPE`; `create_bs_wgts(n_reps=)` below 2 or not an integer raises `INVALID_RANGE`/`INVALID_TYPE` instead of failing in the kernel or, for 1, when the replicate spec is built.
- **BREAKING: bad input to `glm` raises svy errors.** An unknown or non-string `family=` or `link=` raises `ModelError` (`INVALID_CHOICE`, `INVALID_TYPE`); a link the family does not admit raises `LINK_NOT_ADMITTED`; a text predictor without `svy.Cat` raises `DataError.TypeError` (`COLUMN_NOT_NUMERIC`) instead of "Failed to prepare data"; a missing `offset` column `MISSING_COLUMNS`; `max_iter` below 1 or not an integer and `tol` not a positive number raise `INVALID_RANGE`/`INVALID_TYPE` (`max_iter=0` returned zero coefficients with a warning, `max_iter=1.5` failed inside the engine); `predict` of something that is not a polars frame, a variable not in the model in `margins` (`MARGINS_UNKNOWN_VARIABLE`) or without an effect (`MARGINS_NO_EFFECT`), `exponentiate=True` on a non-ratio link (`EXPONENTIATE_NOT_RATIO`) and print widths raise `ModelError`, each still the `ValueError` or `TypeError` it was.
- **BREAKING: bad input to `sample.wrangling` raises `DataError`.** A missing column in `rename_columns`, `remove_columns`, `keep_columns`, the top/bottom codes, `recode`, `categorize`, `cast`, `fill_null`, `order_by` or `distinct` raises `DataError.KeyError` (`MISSING_COLUMNS`) naming the parameter, instead of polars' `ColumnNotFoundError` or a bare `KeyError` (`keep_columns` reported `KEEP_DROPS_PROTECTED`); text where a number is needed raises `COLUMN_NOT_NUMERIC`; unknown `case_style`, `letter_case`, `strategy` and `keep` raise `INVALID_CHOICE`; a failed strict `cast` raises `CAST_FAILED`; `percentiles` below 2, a `descending` list of the wrong length and a `with_row_index` name already taken raise instead of failing in polars. Two inputs that gave a wrong result now raise: unsorted `categorize(bins=)` made every row null, and `fill_null` with both `value=` and `strategy=` ignored the value.
- **BREAKING: an unknown `source=` in `svy.datasets.load` and `info` raises `DatasetError.ValueError` (`INVALID_CHOICE`)** instead of acting as `"auto"`.
- **BREAKING: bad input to metadata raises `LabelError`.** `meta.require(var)` for a variable the store lacks raises `LabelError.KeyError` (`LABEL_VARIABLE_UNKNOWN`); `VariableMeta` with both `value_labels` and `scheme_ref` raises `LabelError.ValueError` (`LABEL_SOURCE_CONFLICT`); value labels that are not a mapping, categories that are not a list, and the wrong type to `rename_variables`, `coverage`, `set` or `update` raise `INVALID_TYPE` instead of a builtin `ValueError`, `TypeError` or `AttributeError`.
- **A column spec that is not names raises `UsageError`.** `by=3`, `order_by=3`, `columns=3` and the like, in estimation, selection, wrangling and `describe`, raise `UsageError.TypeError` (`INVALID_TYPE`, param `columns`) instead of a bare `TypeError` or "'int' object is not iterable".
- **BREAKING: the checks that live in the engine raise svy errors.** Wrangling's `into=` as one name for several columns, a mapping with keys that are not input columns (ignored before) or of the wrong type, duplicate rename targets and `categorize` with fewer than 2 bin edges raise `DataError` instead of a bare `ValueError`/`TypeError`; Neyman allocation with a negative or non-finite `sigma` raises `ALLOCATION_INVALID` instead of allocating a negative sample size.
- **`Table.rowvals` and `colvals` hold the levels as the column holds them**: `[False, True]` for a Boolean, `[1, 2, 10]` for an integer column, not their text. Cells keep their text keys. Saved tables keep the types.
- **Errors and findings print at most 88 columns wide** (`SVY_TEXT_PRINT_WIDTH`), so they fit notebooks and docs pages; result tables keep 120. `SVY_PRINT_WIDTH` still overrides both. `str(error)` is unchanged.
- **`STAGE_TAKES_ALL` names the parents.** The message reads `geo1=geo_02, geo2=geo_02_02; ...` and names the stage's unit; `got` holds the parents as `{column: value}` mappings rather than a count.
- **Stage-1 `n` in `multistage` is keyed as in `srs` and `pps_*`.** Besides the full stratum (a tuple for several stratum columns), a mapping keyed by one stratum variable is broadcast, e.g. `Stage("ea", n={"Urban": 6, "Rural": 4}, mos="hh")` on a design stratified by `("region", "urbrur")`. Keys that match no stratum now raise `MULTISTAGE_N_MISSING` instead of being ignored.
- **Table headers name an unlabelled variable** instead of `Row` or `Col`, and the row and column headers are left-aligned with their levels whether labelled or not.
- **`GLM_SEPARATION` names terms as the coefficient table prints them** (`classe_B`, not `classe_2.0`); `got` keeps the coded names of `GLMCoef.term`.
- **Printed estimates list labelled levels in code order**, as `to_polars()`, tables and GLM terms do: `prop(y="a4", by="area")` prints `URBANA` (1) before `RURAL` (2) and answers in questionnaire order. Unlabelled levels still sort on their text.

### Removed

- **Error constructors svy never raised.** `ModelError.convergence_failed`, `insufficient_dof` and `singular_matrix`; `LabelError.ambiguous_pick`, `inconsistent_missing_kinds`, `invalid_locale`, `invalid_missing_codes` and `invalid_scheme_id`; `IoError.engine_contract_violation` and `unsupported_ext`; and the shared `domain_keys_mismatch`, `invalid_mapping_keys`, `invalid_n`, `mutate_cycle` and `sample_too_large`, with their codes.
- **BREAKING: `MethodError` and `DimensionError`.** They named kinds of problem; the area class and its builtin replace them, and their constructors (`invalid_choice`, `missing_columns`, ...) are on every area class, so `WeightingError.invalid_choice(...)` is a `WeightingError` and a `ValueError`. `svy.MethodError` and `svy.errors.MethodError` (and `DimensionError`) raise `UNKNOWN_NAME` saying so. `UsageError` and `WeightingError` are no longer a `TypeError` and a `MethodError` themselves; their kinds are.
- **BREAKING: `Severity.ERROR` and `WarningStore.raise_if_errors()`.** A finding is `INFO` (recorded) or `WARNING` (recorded and raised); what must stop the call raises an error. `escalate()` now defaults to `min_level=Severity.WARNING`. `trim()` on negative weights raises without first recording a `NEGATIVE_WEIGHT` finding.
- **BREAKING: `OnePropSizeMethod.WILSON`, `AGRESTI_COULL` and `CLOPPER_PEARSON`.** `estimate_prop` refuses those methods, so the enum now lists only the ones it takes, `WALD` and `FLEISS`.

### Fixed

- **`corr` and `cov` with `deff="wor"` raise `DEFF_NOT_COMPUTABLE` when the weights sum to no more than the sample size**, as `mean`, `total`, `prop` and `ratio` do, instead of returning a NaN design effect. A constant column still gives a NaN row.
- **Integer weight columns work everywhere**, as a CSV's often are: `tabulate(units="count")` raised `expected Float64, got i64`, and `calibrate` (and `rake` with integer replicate weights) raised `'ndarray' object is not an instance of 'ndarray'`.
- **A `Cat` term on an integer column keeps its level names when another covariate has a missing value.** The covariates were cast to Float64, so the dummies were named `race_2.0` and `contrast(estd("race_2"))` failed.
- **`pps_brewer` selects with the probabilities it reports for any `n`.** Above `n = 2` it drew with the two-unit rule, so the realised inclusion probabilities missed the reported n·p (by up to 1.3% relative at `n = 3`) and the design weights were off; after certainty units were taken, it also drew with the full-frame p. It now uses Brewer's general draw-by-draw rule. A seed gives the same sample as before at `n = 2` without certainties, and a different one otherwise.
- **A fractional replicate df is kept.** `RepWeights(df=16.9)` used t(16), so intervals came out slightly too wide; every replication estimator, `tabulate` and the GLM now use t(16.9), and `ParamEst.df` reports it (an integral df stays an int; saved results widen `df` to `int | float`, `svy-result/0.12`). The default `n_reps - 1` is unchanged.
- **Proportional allocation honours `cap_at_population=False`**, as Neyman and equal allocation do: an `n` above the frame size is split in full (500 over frames of 100 and 200 gives 167/333, not 100/200), and `ALLOCATION_EXCEEDS_FRAME` is raised only when it caps.
- **One-sided sizing against a margin the effect does not clear raises** `SelectionError.ValueError` (`INFEASIBLE_DESIGN`, `param="delta"`) in `compare_props` and `compare_means`. The test has H0: epsilon <= delta, so `compare_props(0.65, 0.85, two_sides=False, delta=0.2001)` cannot be powered; it returned n = 219,480,782.
- **The `self_representing`, `collapse` and `pool` singleton rules no longer depend on how PSUs are labelled.** They built the variance strata and PSUs from bare PSU ids, so when ids repeat across strata (1, 2 in every stratum) singletons merged into unrelated strata, PSUs from different strata merged, and `collapse` miscounted a target's PSUs; standard errors and df were wrong without a word. They now match R on the equivalent recoded design.
- **`svy.io.write_xpt` writes infinity and NaN as missing**, as haven does; infinities were stored as values and NaN came back as +inf. `write_dta` now does the same explicitly (its files already read back as missing).
- **`ranktest` credits a calibration in its variance**, as R's `svyranktest` does through `svyglm`, for two-sample, k-sample and custom `score_fn` tests. After `poststratify`, `rake` or `calibrate` it answered as if the weights were fixed.
- **`ranktest` applies the design's finite population correction**, as R's `svyranktest` does, for two-sample, k-sample and custom `score_fn` tests. With `pop_size` it answered the FPC-free question; results on designs without `pop_size` are unchanged.
- **`svy.io.read_sav` now reads a string variable's user-missing codes as missing**, as haven and SPSS do; they came through as data.
- **Selecting again from a selected sample raises instead of writing `*_right` columns.** A second `srs` or `pps_*` call wrote its probabilities and hits next to the first ones as `svy_prob_selection_right` and `svy_number_of_hits_right`, left the design and the weight on the first draw's, and a third call failed with a raw polars `DuplicateError`. Selection now raises `SelectionError.ValueError` (`METHOD_NOT_APPLICABLE`) when a column it would write already exists, naming the columns and `prob_name=`, `wgt_name=`, `hit_name=`, or `svy_certainty` for PPS, and pointing to `add_stage()`. Once the design has a probability, the weight column it would write counts too. With new names, the probability is the product of the earlier one and this draw's, and the design points at the new columns; `srs` on a design with `prob=` writes `svy_prob_selection` and keeps the given column, as `pps_*` does.
- **`tabulate` shows the value labels of a Boolean variable**, under Taylor and replication alike, in print and `crosstab()`: a variable labelled `{False: 'No', True: 'Yes'}` printed `false`/`true`. A level without a label prints as its cells spell it.
- **`tabulate(drop_nulls=True)` without `where` deleted rows missing a table value**, so a PSU whose rows were all missing left the variance and the SEs, df and Rao-Scott tests came out too small. Those rows now leave the table's domain and keep their place in the variance, as with `where` and in `prop()`, matching R's `svymean(na.rm=TRUE)` and `svychisq` on the subset design. A NaN in a float table variable counts as missing, as in estimation.
- **A paired two-group t-test reported `paired=False`** and printed "unpaired". `ttest(y, y_pair=..., group=...)` now sets `paired=True`.
- **`prop` under replication returned a Boolean `y`'s levels as 0/1 and rejected an Enum `y`.** Both now come back as under Taylor, so `to_polars()` has the same schema whatever the method.
- **`tabulate` panicked on a `where=` domain whose weights are all zero.** Its Rao-Scott tests are now NaN, and its cells are NaN in the estimate, SE and interval, under Taylor and replication alike (the SE was 0).
- **Rao-Scott tests reported `F(0, 0) = 0.00, p = 1.000` where they are undefined**: one row or column level, or no design variance. They are now NaN; without design variance the uncorrected X² is still reported.
- **One by-group with no weight, or without both groups, failed a whole `ttest(by=)` or `ranktest(by=)`.** That group now gets a NaN row labelled with the frame's groups; without `by=` the error stands.
- **`corr` with a constant column raised a `RuntimeError`, and with `by=` gave a NaN estimate with SE 0.** Both now give NaN for the estimate, SE and interval, as R does; other pairs in the same call are unaffected.
- **Paired JK2 (`create_jk_wgts(paired=True)`) without `rstate` always deleted the same PSUs**, because the kernel read a missing seed as 0. It now draws a fresh seed, as bootstrap does; a given `rstate` gives the same replicates as before.
- **`adjust` silently lost the weight of a class with nonrespondents but no respondents.** That now raises `NO_RESPONDENTS` naming the classes; collapse them first. When only a replicate loses a class's respondents, the replicate keeps losing that weight and a `REPLICATE_NO_RESPONDENTS` warning names the replicates and classes.
- **Calibration on a singular system used an approximate ridge solve**, so redundant but consistent controls (one implied by others) gave weights about 1e-8 off. It now uses the minimum-norm pseudo-inverse, as R's `grake` does with `MASS::ginv`.
- **Calibrated replicate weights were never checked against the controls.** A replicate that misses them (a deleted PSU can take an auxiliary's only units) now raises `CALIBRATION_NOT_MET` naming it, or warns under `on_nonconvergence="warn"`, before anything is written.
- **A GLM on a design with no residual df left (too few PSUs for its coefficients) reported df 1**, so its intervals and p-values looked finite. The df, intervals and p-values are now NaN, as R `svyglm` reports with `df.residual <= 0`; estimates and SEs are unchanged.

## [0.35.0] — 2026-10-16

Requires [`svy-io`](../svy-io/CHANGELOG.md) 0.7.1, which fixes writing Stata files.

### Added

- **Joint predictive margins.** A tuple key in `GLM.margins(at=...)` sets several variables together, one row per cell: `at={("frailty", "insurance"): [("frail", "medicaid"), ...]}`. `None` as the value means every fitted level of a categorical, or every combination for a tuple key. The result has term `"frailty#insurance"` and one column per variable.
- **Marginal effects at fixed values.** `variables=` with `at=` gives each effect with the `at` variables set to each cell, e.g. the effect of frailty within each insurance group. `variables=` was ignored when `at=` was given.
- **`GLMMarginsList`.** `GLM.margins()` returns it wherever it returned a list. It is still a `list`; printing shows every table instead of object reprs, and `to_polars()` stacks the members into one frame.
- **Sample size for overlapping rounds.** `SampleSize().compare_props` and `compare_means` take `rho=` (a unit's correlation between rounds) and `overlap=` (share of the smaller round in both), scalar or per stratum. Var(d) gains Kish's `-2 rho m sqrt(V1 V2)/(n1 n2)`; full overlap matches Stata `power pairedmeans`. The defaults keep the independent-samples result.
- **`sample.sampling.multistage([Stage(...), ...])`.** Draws every stage in one call from a frame that holds all stages' ids: stage 1 within the design's strata, each later stage within every selected parent, SRS or PPS (`mos=`). Each stage's conditional probability and weight is a column (`svy_prob_selection_stage{k}`), with their products as `prob`/`wgt`; the design gets `psu` (stage-1 unit) and `ssu` (stage-2 unit). A parent with fewer units than asked gives all of them, with one INFO finding. `add_stage` remains for frames listed in the field.
- **Serialized results carry what a report needs (`svy-result/0.9`).** A table records its `units` (`"proportion"`, `"percent"` or `"count"`, also on `Table`). `ttest(..., by=...)` serializes, as `ttest_one_group_by` or `ttest_two_groups_by`. A GLM fit carries its `terms` (type, levels, reference, value labels), and each coefficient its printed `label` and `parts`, the (variable, level) of each factor, so names like `sex_Male` need no parsing. All new fields are optional; older payloads decode with `None`.
- **`svy.serialize.from_dict`** decodes the output of `to_dict`, or `to_json` read by any JSON parser.
- **`to_code()` on `Design`, the replicate-weight variants, `WgtAdjustment`, `Singleton` and `PopSize`.** Python source that rebuilds the object with `import svy`: `eval(design.to_code()) == design`.
- **`SvyError.to_dict()` names the error class** under `"type"` (e.g. `"ModelError"`), so callers need not match the message.

### Changed

- **BREAKING: `GLMMargins.values` is split into `at` and `contrast`.** `at` holds the value each variable was set to, one column per variable, for single-variable margins too; `contrast` holds the `"k - ref"` labels of a categorical effect. In `to_polars()` the `value` column becomes a column named after each variable, or `contrast`. A single result and a stacked list now share the same columns.

### Fixed

- **A serialized two-group t-test lost its group's value labels**, so its `to_polars()` had no `<group>_label` column.
- **`Design` printed a short form of its replicate weights**, dropping `fay_coef`, scale and units, and did not show `wgt_adjustment`. It shows both in full.
- **Replicate weights printed as invalid Python:** the method and kind unquoted and `fay=` for `fay_coef=`.
- **`add_stage` chains more than two stages.** A third call raised `DuplicateError` on `svy_prob_selection_stage1`. Each stage k now keeps `svy_prob_selection_stage{k}` and `svy_sample_weight_stage{k}`, its hits and certainty get the `_stage{k}` suffix, and the overall probability is the product of every stage's. The next stage links on its Design `psu`, matched to the same-named column of the current sample, else to the stage-1 PSU. A link that matches several rows of the current sample, such as a bare frame past stage two, now raises instead of duplicating rows; so does `add_stage` before selecting from the stage just added.

## [0.34.0] — 2026-10-15

Requires [`svy-io`](../svy-io/CHANGELOG.md) 0.7.0, which carries the reader and writer changes below.

### Added

- **Python 3.15.** CI tests 3.11 to 3.15.

### Changed

- **BREAKING: dates read as dates.** `read_spss`, `read_stata` and `read_sas` (and their `create_from_*`) return Date, Datetime and Duration columns; they returned the raw numbers (seconds since 1582, days since 1960). Pass `coerce_temporals=False` for the old result.
- **BREAKING: SPSS variable names are kept as written.** They were lowercased and had dots turned into underscores, unlike Stata and SAS names. Pass `normalize_names=True` for the old names.
- **`write_sas` writes variable labels and dates.** Only value labels are left out, with a warning.
- **`write_stata` writes dates as `%td` and datetimes as `%tc`**, so they read back as dates. Times of day and durations are written as milliseconds, with a warning.

### Fixed

- **A Stata file read with svy could not be written back as Stata.** Value-label codes arrive as text and the Stata writer rejected them. `write_spss`, `write_stata` and `write_sas` now build labels in one place.
- **`write_stata` failed on label sets Stata cannot hold** (fractional or text codes, as SPSS files carry). It writes the rest and warns which sets were skipped.
- **Every kind of missing reads as a null.** Stata's `.a`–`.z` arrived as an Object column of `TaggedNA` that could not be estimated or written, and SAS's `.A`–`.Z` as NaN, which `drop_nulls` keeps.
- **Write failures were reported as `IO_READ_FAILED`.** They are now `IO_WRITE_FAILED`.
- **A sample with no rows wrote an empty file** that no reader could open. `write_spss`, `write_stata` and `write_sas` now write its columns.
- **`write_sas` warns when the last rows are blank in every text column.** XPT cannot tell them from padding, so they do not read back.
- **`glm.fit(where=)` sees `y` with its own dtype.** `where` ran after `y` was cast to Float64, so `is_in` with an integer list on an integer `y` raised `InvalidOperationError` on polars 2.

## [0.33.1] — 2026-10-12

### Fixed

- **`wrangling.recode` casts lookup values to the column dtype before `is_in`.** polars 2.0 dropped lossy coercion in `is_in`, so int literals (e.g. `[7, 9]`) against a Float64 column (common for survey data read from Stata/SPSS/SAS files) raised `InvalidOperationError`.

## [0.33.0] — 2026-10-12

### Added

- **Agent skills ship with svy.** Guidance for coding agents, matching the installed version: an entry file (namespace map, a complete example, getting full-precision numbers out, rules, common wrong names) and one file per namespace (io, design, wrangling, estimation, categorical, glm, weighting, sampling). Run `svy-skills` once per project (or `svy.skills.install()`) to link them into `.claude/skills/`; upgrades then update them. Rerun it when a release adds a skill or after recreating the environment; `--copy` copies instead. Other packages can ship skills under the `svy.skills` entry-point group, and one run installs them all.
- **Wrong names say what to use.** A name that does not exist on `svy`, a `Sample`, a `Design`, a sample namespace or a result raises `UnknownNameError` (an `AttributeError`, code `UNKNOWN_NAME`) that names the replacement: `svy.SurveyDesign` → `svy.Sample(data, svy.Design(...))`, `sample.mean` → `sample.estimation.mean`, `estimation.tabulate` → `categorical.tabulate`, `estimation.proportion` → `prop`, `result.est` → `result.to_polars()`, plus close matches. `svy.Design(data)`, unknown `Design` arguments (`strata=` → `stratum=`, `weights=` → `wgt=`, `cluster=` → `psu=`) and a pandas frame passed to `Sample` raise `UsageError` (a `TypeError`) with the fix. `help(svy)` now shows where to start.
- **Many samples in one call.** `srs` and every `pps_*` method take `n_draws=R` and return a list of R samples, each equal to a single call with its own seed (child r of `SeedSequence(rstate)`); the input sample is left as it was. Checks, groups and size measures are prepared once and the draws run in parallel: 1,000 draws of 800 from a 53k-row frame take 0.9 s, against 7.2 s for a loop.

### Changed

- **No unit is taken with certainty unless asked: `certainty_threshold` defaults to `None`** (was 1.0) on every `pps_*` method. **`pps_sys`, `pps_brewer` and `pps_rs` now raise when a unit's n × size share reaches 1** in its stratum, since its selection probability would exceed 1; pass `certainty_threshold=1.0` for the previous behaviour, which set such units aside with probability 1. `pps_wr` and `pps_murphy` never used the threshold and draw as before.
- **Small samples are cheaper to build and estimate.** On 800 rows, `Sample()` takes 0.5 ms (was 1.6 ms) and `Sample()` plus a `mean` 1.2 ms (was 2.6 ms); `mean(by=)` 1.7 ms (was 5.5 ms). Singletons are detected once per construction, a missing-value check runs no query when nothing is missing, and small aggregations use polars' in-memory engine, whose start-up is 1–2 ms shorter than streaming's. Results are unchanged, with two edge cases in how the variance groups PSUs and strata: `-0.0` and `0.0` are one unit, as in R, and a literal `"__Null__"` label no longer merges with missing values.
- **Replication estimates are fast on data read from files.** CSV and Parquet reads, `concat` and filters leave columns in chunks, and the replication kernels copied every weight on every call. The data is now made contiguous once, on its way to the first estimate after a change, so wrangling steps pay nothing. At 250k rows × 100 bootstrap replicates read from CSV: `mean` 6 ms (was 207 ms), `prop` 18 ms (was 254 ms), `mean(by=)` over 10 domains 30 ms (was 273 ms).
- **Replicate quantiles and GLMs are faster**, with identical results. At 250k rows × 100 replicates: `median` 69 ms (was 592 ms), three quantiles 56 ms (was 613 ms); a linear `glm.fit` 0.35 s (was 3.4 s) and a logistic one 0.6 s (was 5.2 s), the replicate refits now running in parallel.
- **Many domains with nested strata are faster.** A domain's covariance with another is only accumulated in strata where both have rows: `mean(by=)` over 200 domains whose strata nest in them, 117 ms (was 722 ms) on 160k rows.
- **Selection is faster**, drawing the same units for a given seed. On a 53k-row frame, `srs` takes 6.9 ms (was 15.4 ms) and `pps_sys` 7.5 ms (was 16.5 ms).

### Fixed

- **A `Generator` passed as `rstate` advances.** `srs`, every `pps_*` method and `show_data(order_type="random")` derived their seed from the generator's state without drawing from it, so reusing one generator gave the same sample every time: a loop of draws simulated one sample R times. They now draw their seed from it, as NumPy code expects. **A draw given a `Generator` selects different units than before**; integer and `SeedSequence` seeds are unaffected.
- **No empty-group findings for cells that do not exist.** An `n` keyed by the `by` levels, or by the strata, was spread over every stratum × level pair, so a second stage drawn `by=` PSU raised `SELECTION_STRATUM_EMPTY` and `SELECTION_GROUP_EMPTY` for each PSU of another stratum. It now covers only the pairs in the frame. The draw is unchanged.

## [0.32.2] — 2026-10-10

### Changed

- **Requires polars 2.0 or later** (was 1.36.1). The lock and CI test 2.x only; polars 2.0 needs Python 3.10+, within svy's 3.11+.

### Fixed

- **Wide frames are fast.** `Sample()` cost grew with the square of the column count: 6.3 s at 20k rows × 4000 columns, now 38 ms. Every wrangling step is also 2–5× faster on wide frames, since a derived sample no longer deep-copies each variable's metadata.
- **Wrangling works on a Sample built with `catalog=`.** Every step raised `TypeError: cannot pickle '_thread.RLock' object`; the derived sample now shares the catalog, as `clone()` does.
- **Row order no longer depends on polars internals.** Sorts on two or more columns kept tied rows in an arbitrary order. Tied rows now keep their input order in `wrangling.order_by`, in selection `order_by`, in `show_data` and in `load(order_by=)`. **A seeded draw with `order_by` on two or more columns can select different units than before**; a single sort column is unaffected. Selection results are joined back in the sample's row order. `Estimate.strata` is sorted, as documented, rather than in a different order on each call. `describe(top_k=)` breaks count ties by level, so the same levels are kept on every run.
- **`Sample()` collects a LazyFrame.** Without a design the frame stayed lazy, and every later step resolved its schema again, with a polars `PerformanceWarning` each time. A design already collected it.
- **A seeded `load(order_type="random")` gives the same rows on every polars version.** It shuffled by polars' `hash()`, which changed in polars 2.0, so the same seed already loaded different rows there; it now uses NumPy's frozen legacy stream. Seeds wider than 32 bits and negative seeds are used in full.
- **`INVALID_TYPE` errors name the type passed.** `apply_labels`, column-name lists, `rake` margins and allocation `pop_size` reported `got: str` whatever was passed.
- **Estimation is faster, and the slowdown since 0.26 is gone.** At 1M rows, a stratified clustered mean or total takes 10 ms (was 24–27 ms), `by=` 62 ms (was 110 ms) and `where=` 24 ms (was 47 ms); calibrated designs, `prop`, `median`, `corr` and `cov` are 20–50% faster. The domain-singleton check and the full-design df behind `by=` ran eagerly on every call. GLM fits skip a log per row in the separation check.

## [0.32.1] — 2026-10-08

### Added

- **`sample.wrangling.cast` takes dtype names**: `cast("age", "Int64")` or `cast({"age": "Int64", "region": "String"})`, so a cast needs no `import polars` and can be written in a config file. The names are polars' own (`Int8`…`UInt64`, `Float32`, `Float64`, `String`, `Boolean`, `Date`, `Datetime`, `Categorical`), listed by `svy.wrangling.DtypeName`; an unknown name raises `CAST_UNKNOWN_DTYPE` with the closest match. Polars dtypes still work and are needed for parameterised types (a time-zoned `Datetime`, `Enum`, `Decimal`).

## [0.32.0] — 2026-10-08

### Added

- **Row and column percentages: `tabulate(share_of="row" | "col")`.** Each cell is a share of its row (or column) instead of the table total, the way offices publish crosstabs. Row shares are `estimation.prop(colvar, by=rowvar)` (column shares the reverse): same estimates, SEs and intervals, for Taylor and replication, with `where=`; a level absent from a row shows as 0. The Rao-Scott test is unchanged. The title says `(row shares)` / `(column shares)` and `Table.share_of` records it. Two-way tables only, and not with `units="count"` or `count_total`. Saved tables carry it: schema `svy-result/0.8` adds `TableData.share_of` (`"total"` when read from an older payload).

- **GLM categorical terms read by value label.** On a labelled column, coefficients print `area_RURAL` and categorical margins `RURAL - URBANA`; levels stay in code order. `Cat(ref=)` takes a value label as well as a code (a label shared by two levels raises `CAT_REF_AMBIGUOUS`; shared labels in names get their code appended). `GLMCoef.term` keeps the engineered column name and `to_polars()` adds `term_label`. `glm.fit(use_labels=False)` prints codes. Saved fits keep the codes only.

- **Two-way tables print their Rao-Scott tests.** `print(tab)` on a crosstab ends with `Rao-Scott F(3.30, 49.48) = 11.67, p < 0.001` (second-order) and `Rao-Scott chi2(3) = 35.21, p < 0.001` (first-order); one-way tables are unchanged. `ChiSquare`, `FDist` and `TDist` print in the same form on their own.

- **`ttest(use_labels=)` and `ranktest(use_labels=)` show labelled groups and `by=` levels by their value labels**, as `tabulate` does: `Groups: area = [URBANA vs RURAL]`, the level rows and `── reg = Norte` section headers. None (the default) uses the labels when the variable has any; False shows the codes. The result keeps the codes (`GroupLevels.labels` holds the labels), and `to_polars("estimates")` adds a `<group>_label` column (`group_level_label` with `tidy=False`). Saved results keep the codes only.

- **Choice enums carry a label and a description.** `SingletonMethod`, `DistFamily`, `LinkFunction`, `QuantileMethod` and `RankScoreMethod` members have `.label` and `.description`, and `describe()` lists `(value, label, description)` for every member, so applications show svy's own wording instead of copying it. The enums are unchanged otherwise (still `StrEnum`).
- **`sample.weighting.trim()` annotates `upper`, `lower` and `by`** (a threshold or a number; one or several columns).

- **Contrasts can be saved.** `svy.serialize.to_json(est.contrast(...))` writes a `ContrastData` (kind `"contrast"`): each contrast's `est`, `se`, `cv`, `lci`, `uci`, `t`, `p_value` and `df`, with `method`, `alpha`, `df` and the source estimate's `param` and `y`, which `Contrast.param` and `Contrast.y` now also give; `serialize.to_polars()` returns the live table. The contrasts' joint covariance is not saved: take contrasts on the live estimate, which has it.

- **`sample.internal_columns`** lists the columns of `sample.data` that svy made, not the user: the weight-adjustment record's snapshots (`__svy_cells_*`, `__svy_aux_*`), which the design needs to reproduce the adjustment's variance. Keep them when saving data the design must work with, leave them out when showing it; `describe()` already does.

- **`sample.describe(by=...)` describes each group** of one or several columns (crossed), a null being a group of its own: every item carries `by` and `by_level`, `to_polars()` has a column per `by` variable, and printed names show the group (`hh (reg=North)`). It is where counts and sums per group come from: a categorical column's `levels`, or `n` and `sum` of a numeric one. `top_k=None` lists every level instead of the first 10. Saved describe items carry `by` / `by_level`, and `DescribeResultData.top_k` is `None` when every level was listed (schema `svy-result/0.7`).

- **Results record their interval method: `Estimate.ci_method`.** `"logit"`, `"beta"`, `"korn-graubard"` or `"wilson"` for proportions and factor means, `"fisher"` or `"wald"` for correlations, `"woodruff"` for Taylor quantiles, and `"wald"` (est ± t·se) for means, totals, ratios, covariances and replicate quantiles, so a methods appendix can say which interval was used. Saved results carry it, and GLM fits now also keep `theta` / `theta_se` (negative binomial) and the `offset` column: schema `svy-result/0.7` adds `EstimateData.ci_method`, `GLMStatsData.theta`, `GLMStatsData.theta_se` and `GLMFitData.offset`, `None` when read from an older payload.

- **`Expr.to_polars()`** returns the polars expression a svy expression wraps, to filter or derive on a plain polars frame before a `Sample` exists. It replaces importing `to_polars_expr` from `svy.core.expr`.

- **Dates in expressions.** `svy.date(year, month, day)` builds a date from three columns, expressions or integers; `Expr.str_to_date(fmt)` parses text (`svy.col("dob").to_str().pad_left(8, "0").str_to_date("%d%m%Y")` reads `8082025` as 8 August 2025). Both raise on values that are not dates; `strict=False` gives null instead, for codes such as 98. `Expr.days_between(other)`, `months_between(other)` and `years_between(other)` count from the date to `other` in days, whole months and whole years, as Stata's `datediff()` does (31 January to 29 February is 0 months; a 29 February birthday completes its year on 1 March).

- **`SampleSize().allocate(n, pop_size=...)` splits an overall sample size across strata**, as a sample-size planning goal beside `estimate_prop` and `estimate_mean`: `method="proportional"` (n_h ∝ N_h, or N_h ** `power`; `power=0.5` is square-root allocation), `"neyman"` (∝ N_h · S_h, with `sigma=` per stratum, e.g. from a previous survey) or `"equal"` (n / H). `pop_size` maps each stratum to its unit count or to any size total the split should follow (households per stratum for a PPS design); its keys are any stratum values, tuples for several stratum columns, independent of a design. Largest-remainder rounding makes the strata sum to n; `min_n` floors non-empty strata and `cap_at_population` caps n_h at N_h. `SampleSize.n` gives `{stratum: n_h}`, which `sample.sampling.srs(n=...)` and the `pps_*` methods take as is; `SampleSize.allocation` lists the rows. Without `n`, `allocate` splits the overall n of the goal the `SampleSize` holds, rounded up: `svy.SampleSize().estimate_mean(sigma=12, moe=1.5).allocate(pop_size=N_h)`; `target.from_goal` / `from_n` record it. A stratified goal (already one n per stratum) or a two-group comparison cannot be split this way.

- **`Design.case_id` on several columns.** `svy.Design(case_id=["cluster", "hh", "line"])` identifies a record by the columns together, as a CSPro export does, like `stratum` and `psu` take a list. Everything that uses the case id takes the columns together: uniqueness (duplicates are reported as tuples), nulls, the panel checks, the case as the variance PSU on a panel, `combine_samples(kind="panel", case_id=[...])`, `wrangling.lag`, the panel `adjust`, renames, `to_code()` and the saved design (`DesignData.case_id` is a list). Removing one of the columns removes the case id. Results equal those with the same id built as one column.

- **`sample.check()` checks the data against its design** and returns one report with a section per declared part, `None` for a part the design does not declare: `weights` (null, non-finite, negative and zero counts; min, max, max/min, sum, mean, Kish design effect and effective sample size over the positive weights), `case_id` (unique, within wave on a panel; null ids and examples of repeated ones; several id columns together), `nesting` (PSU codes found in more than one stratum: svy treats a PSU as the (stratum, PSU) pair, as R's `nest=TRUE` does, so this is reported, not refused) and `singletons` (strata with one PSU and whether the singleton rule handles them). It never raises on the data's content; `limit=` caps the examples. `rake`'s margin check, the join duplicate check, the panel case-id check and `deff_w` share its code.

- **`sample.meta.var_labels` and `sample.meta.value_labels`** give every variable's label and code-to-label mapping, catalog schemes resolved: `meta.var_labels["RIAGENDR"]` is `"Gender"`, `meta.value_labels["RIAGENDR"]` is `{1: "Male", 2: "Female"}`. Both are read-only: an edit raises `LabelsReadOnly` (also a `TypeError`) naming the setter, since a copy would silently not change the metadata; `dict(...)` gives an editable copy.

### Changed

- **`ranktest` defaults to the Kruskal-Wallis score** (Wilcoxon for two groups), R's `svyranktest` default. Without `score=` or `score_fn=` it raised `INVALID_CHOICE`, although `score` defaulted to None.

- **`SampleSize().compare_props` and `estimate_mean` take only `method="wald"`.** `compare_props` listed `"miettinen-nurminen"`, `"newcombe"` and `"farrington-manning"`, and `estimate_mean` listed `"fleiss"`, but none were implemented and they raised `NotImplementedError`. They now raise `MethodError` (`INVALID_CHOICE`) with a hint, as `compare_means` does; `var_mode=` still sets the Wald variance for two proportions. The `compare_*` docstrings now state that the two groups are independent samples: correlation between panel rounds is not accounted for.

- **`SampleSize.target` records every argument of the goal**, for `estimate_prop`, `estimate_mean`, `compare_props` and `compare_means` as for `allocate`: the formula (`method`, `var_mode`), `alpha`, `power`, `two_sides`, `delta`, `pop_size`, `deff` and `resp_rate`, scalars or per-stratum dicts as given (it was None except after `allocate`). Stratum keys are kept as given, in the given order: `Size.stratum` and the keys of `SampleSize.n` are the input's values (tuples for several stratum columns) instead of their text, so `n` goes to `srs(n=...)` as is; tables print a tuple as `N, u`, and a stratum keyed `0` no longer prints as `overall`.

- **`read_stata` returns Stata integer variables as Int64.** `byte`, `int` and `long` variables were Float64, and `write_stata` wrote integer columns as `double`. Integer columns now keep their type both ways, so a code `1` matches the value label keyed `1`. Needs the svy-io release with integer storage (see its changelog).

### Removed

- **BREAKING: `combine_samples(adjust=..., wave_labels=..., kind="cs")`.** `adjust=None` averaged the weights and `adjust="none"` kept them; the choice is now `average_wgts=` (True divides by k, False keeps each wave's weight, unset picks True for cross-sections and False for a panel). Wave labels are the keys of a mapping, so a label cannot drift from its sample: `svy.combine_samples({"2015-16": s1, "2017-18": s2})`; a list still works and labels the waves "wave 1".."wave k". The `"cs"` alias of `kind="cross_sectional"` is gone. `adjust=` and `wave_labels=` raise `PARAM_RENAMED` naming the replacement.

- **BREAKING: `meta.resolve_labels()`, `meta.resolve_all()`, `sample.resolve_labels()` and `sample.labels`.** Use `meta.var_labels` and `meta.value_labels`. `meta.set_label()` / `set_labels()` are now `set_var_label()` / `set_var_labels()`, the names `Sample` already used. `ResolvedLabels` is no longer exported from `svy.metadata`. Each old name raises `LabelAPIRemoved` (also an `AttributeError`) naming its replacement.

- **BREAKING: `sample.sampling.allocate()`, `sample.sampling.group_sizes()` and `svy.selection.allocate()`.** Allocation is planning, not a sampling action: use `svy.SampleSize().allocate(n, pop_size=...)`, with `pop_size` the strata's counts (e.g. from `sample.estimation.total(...)` or your frame) or size totals, and pass `.n` to the selectors. The `"rate"` method is gone (a fixed fraction is n = f · N, proportional allocation), as is `"size"` (pass the size totals as `pop_size`).

## [0.31.0] — 2026-09-30

### Added

- **Replication variance for `tabulate`, `ttest` and `ranktest`: `method="replication"`.** They took only a Taylor variance, so a replicate design still needed its strata, PSUs and a singleton rule. With `method="replication"`, `tabulate` re-estimates cell proportions and totals with each replicate weight and computes the Rao-Scott F and chi-square from their replicate covariance. `ttest` re-estimates the mean, or the two group means and their difference. `ranktest` re-totals the full-sample influence values with each replicate, as R's `svyranktest` does. The df is the replicate df (`n_reps - 1` unless the design records one), minus 1 for the t-tests and minus k - 1 for the k-sample rank test; it does not shrink on a domain. `where=`, `by=`, paired t-tests and `score_fn` work as with Taylor. The singleton rule, FPC and calibration sweep do not apply, and no domain-singleton findings are reported. `method=None` is Taylor, as in estimation: replication is never picked implicitly. Checked against R survey 4.5 (`svymean`, `svytotal`, `svychisq`, `svyttest`, `svyranktest` on `svrepdesign`) for BRR, Fay-BRR, JK1, JKn, bootstrap and SDR.

- **`read_spss` and `read_stata` read zip archives**, like `read_sas`: the first `.sav`, `.zsav` or `.por` member, or the first `.dta` member, is read, labels included. Needs svy-io with zip support for SPSS and Stata (see its changelog).

- **`read_xpt`, `read_xpt_with_labels`, `create_from_xpt` and `write_xpt`**, aliases of the SAS functions: `read_sas` reads SAS Transport, and `write_sas` writes it. With svy-io's content-based dispatch, `read_sas` reads transport files under any name (e.g. `.ssp`) and refuses SAS CPORT files with a hint on converting them. `catalog_path=` labels transport files too.

- **Strata with one PSU inside a domain are detected.** A stratum can hold several PSUs in the sample but only one with rows in an estimation domain (`where=` crossed with a `by=` level). Two settings of the rule cover it. `domains=` picks the variance: `"standard"` (default, R's default) uses the usual domain variance; `"apply"` (`center` and `scale` only) handles such a stratum as a singleton, R's `options(survey.adjust.domain.lonely = TRUE)`: under `center` its PSU totals (the domain's and the zero totals of the others) are centred at the grand mean, under `scale` it is left out and counted with the singletons. `on_domain_singletons=` says what svy reports: `"ignore"` (default, also without a rule) records a `DOMAIN_SINGLETON_PSU` finding on the result's new `findings` (`Estimate`, `Table`, t-test and rank-test results, `GLMFit`, whose `to_dict()` includes it) and in `sample.warnings` at INFO; `"warn"` also prints one note under the table (`note: 577 domain × stratum pairs with one PSU in the domain (VARSTR=2002 in sex=1; ...); standard domain variance used`); `"error"` raises `DOMAIN_SINGLETON`. The finding is never a Python warning. `sample.domain_singletons(by=..., where=...)` lists the pairs. This applies to every Taylor estimate, table, t-test, rank test and GLM, and matches R. A domain row is one inside `where=` and the `by=` level with the analysis variables present, whatever its weight, as R's `subset()` keeps zero-weight rows (the degrees of freedom and `n` keep counting nonzero weights, as R's do). A calibrated design has none, as in R.

- **`n` on every estimate row.** `ParamEst.n`, `TtestEst.n` and a table's `CellEst.n` give the records behind the row: those in its domain (`where=`, `by=` level, t-test group, or the table) with a nonzero weight and the estimate's variables present. It is the count proportion CIs already use, for Taylor and replication alike; a proportion's category rows carry the domain's count, each group of a two-group t-test its own, and every cell of a table the table's count. A GLM fit's `stats.n` already followed the same rule. `to_polars()` has an `n` column (the printed table does not). Saved results carry it: schema `svy-result/0.5` adds `ParamEstData.n`, `TtestEstData.n` and `CellEstData.n`, `None` when read from an older payload. With `deff="wr"`, `n / deff` is the effective sample size.

- **`sample.to_code(data=None)`** writes the Python that rebuilds the sample: `import svy`, `data = svy.read_parquet(path)` when `data` points to a `.parquet` file (the pair of `svy.write_parquet(sample, path)`), and `sample = svy.Sample(data, svy.Design(...))` with every setting that changes the estimates: replicate weights, the weight-adjustment record and singleton handling. Running it on the same data gives the same design and estimates. The data is the caller's; metadata (labels) is not included. `svy.WgtAdjustment` is exported so the script can name it.

- **A design can be saved and restored.** `svy.serialize.serialize(design)` / `to_json(design)` give a `DesignData` (schema `svy-design/0.1`) holding every field: strata, PSUs, weights, `PopSize`, replicate weights with all their settings and the weight they go with, and the weight-adjustment record. `svy.serialize.to_design(data)` returns the live `Design`, equal to the original. Estimates on `Sample(data, to_design(...))` equal those on the live sample, SEs included, after poststratification, raking, calibration, standardization and trimming, Taylor and replication alike. The design history is not part of it.

- **The singleton rule is declared on the design: `svy.Singleton`.** `svy.Design(..., singleton=svy.Singleton("center"))`, or `singleton="center"` for short, or `sample.update_design(singleton=...)`, like R's `lonely.psu` and Stata's `singleunit()`. `method` is `"center"`, `"scale"`, `"skip"`, `"self_representing"` (the former `certainty()`: R's and Stata's "certainty" is svy's `skip`), `"collapse"` or `"pool"`; the other options are keyword-only and belong to one method: `collapse`'s `using` (`"smallest"`, `"largest"`, `"next"`, `"previous"`, a mapping `{singleton stratum: target}` in the stratum columns' values, or a callable), `within`, `order_by`, `descending`, `rstate`, and `pool`'s `name`; an option for another method raises `INVALID_SINGLETON_RULE`. The rule is intent: svy applies it to the singletons the data has now, when the sample is built and after every filter, recode or design edit, and is idle without singletons. `sample.singletons` lists the singleton strata of the current data and how the rule handled each (`handled`: `center`, `collapse -> Center`, `pool -> __pooled__`, ...), and `sample.n_singletons` counts them; the rule is read back from `sample.design.singleton`. An explicit mapping that does not fit the data raises at the next Taylor analysis (`SINGLETON_UNMAPPED`, `SINGLETON_TARGET_MISSING`, `SINGLETON_TARGET_SINGLETON`); its entries for strata that are no longer singletons are ignored with an INFO finding, and a strategy whose mapping changes records `SINGLETON_COLLAPSE_CHANGED`. `within=` takes any column constant within a stratum, missing values ignored (it silently did nothing for a non-stratum column); an explicit mapping across it raises `SINGLETON_TARGET_OUTSIDE_WITHIN`. `order_by=` is checked the same way: a column taking several values within a stratum raises `SINGLETON_ORDER_BY_INVALID` (it used to order the strata by whichever value came first). The rule is in `design_history`, saved by `svy.serialize` (`SingletonData`, schema `svy-design/0.1`, defaults left out; a callable `using` or a Generator `rstate` cannot be saved) and written by `to_code()`; `repr` and the printed design show it (`Singleton('collapse', within='region')`). It stays through renames (`within`/`order_by` follow them), stratum/PSU/SSU edits, weighting and `use_weight`; `remove_columns` protects `within`/`order_by` columns, and the rule goes when the design loses its stratum. `combine_samples` carries a rule every input declares (different rules, or an explicit mapping on cross-sections, raise) and `add_stage` carries stage 1's. Replicate weights are built from the rule's strata and PSUs under `collapse`, `pool` and `self_representing`; under `skip` the singletons contribute nothing (recorded); `create_jk_wgts` and `create_bs_wgts` raise `SINGLETON_REPLICATES` under `center`/`scale` or without a rule, where they used to drop the singletons silently. `filter_records(check_singletons=True)` reports singletons the rule handles at INFO. `svy.SingletonMethod` names the methods; `svy.utils.deprecated` marks deprecated API.

- **Strata named by their own values.** A collapse mapping (`svy.Singleton("collapse", using={49: 48})`), a `using` callable's return value, `candidates_for` and `compare` take the stratum columns' values (a tuple for tuple strata: `{(True, 4): (False, 1)}`). svy's key strings (`"49"`, `"true__by__4"`) still work; a string that names two strata raises.

- **`design.columns(data_columns=None)`** lists every column a design needs from the data, de-duplicated and in order: design fields, `pop_size`, replicate weights, the units the replicates were built from, then the weight-adjustment record's `new_wgt`, `prev_wgt`, `cells` and `aux`. `data_columns` resolves auto-detected replicate padding. `specified_fields` is unchanged.

- **`wrangling.rename_rep_wgts({"w": "final_w", "ps_wgt": "ps_final"})`** renames replicate-weight sets by prefix: the design's and those of earlier designs in `design_history`. Each column keeps its number and zero-padding (`w01` → `final_w01`), only the set's own columns are renamed, and every design using the set, current or earlier, follows through the `rename_columns` path. An unknown prefix (the error lists the sets the sample carries), an empty new prefix, a new name that is already a column, and two sets renamed onto the same names are refused before anything changes; a prefix mapped to itself is a no-op.

- **`RepWgts.wgt`**, the full-sample weight the replicates go with. `Design` fills it from its own `wgt`; `create_*_wgts` and weighting with replicates pair them with the weight they produced.

- **`Threshold.quantile(p)` and `Threshold.absolute(v)`.** Trimming bounds say what they are: the `p` quantile of the positive weights, or the value itself. Both compose with the statistic kinds (`Threshold.quantile(0.99) + 2 * Threshold("sd")`), and reprs are runnable (`Threshold.quantile(0.99)`). `quantile(99)` is refused with a pointer to 0.99. `Threshold` is now the class and `Cap` its alias, so existing code runs unchanged.

- **`svy.serialize.to_polars(data, *, row_index=None, **options)`** gives a serialized result's table, the same frame its live result's `to_polars()` returns, from the payload alone (for example after `from_json`). It covers every result kind that serializes (estimates, estimate lists, t-tests, tables, chi-square tests, GLM fits, GLM predictions and describe results), with the same options (`tidy`, `use_labels`, `component`, `exponentiate`). A serialized estimate stores the labels of the variables and levels it holds, so its label columns come back without the sample's metadata. `row_index="row"` adds a first column holding each table row's position in the payload's rows; estimate tables are sorted for display, so this is how a table row is matched back to its payload row. The live and payload tables are built by the same function per result kind.

- **`ChiSquare.to_polars()` and `DescribeResult.to_polars()`.** A one-row frame of `df`, `value` and `p_value`, and one row per described column with its scalar fields (nested frequency tables and percentile lists are left out).

- **`GLMFit.alpha`**, the level of the coefficient intervals, from `glm.fit(alpha=)`. The printed interval headers follow it (`[0.05  0.95]` at `alpha=0.1`; they always read `[0.025  0.975]`), as does the p-value highlight. `GLMFitData` carries it; a payload without it decodes as 0.05.

- **`GLMFit.where_clause`**, the `where=` domain of the fit, formatted as `Estimate.where_clause` is and printed under the modeled variable. `GLMFitData` carries it (default `None`).

### Changed

- **Breaking: `httpx` is optional; a base install makes no network calls.** The online dataset catalog moves to the new `remote` extra (`pip install "svy[remote]"`, also in `svy[all]`), and `import svy` no longer imports `httpx`. Without it, `datasets.load(source="remote")`, `catalog(source="remote")` and `describe(source="remote")` raise `REMOTE_UNAVAILABLE`, whose hint names the extra; under the default `source="auto"` they return the bundled subsets without a warning (a dataset with no bundled subset, or `force_download=True`, raises). `source="auto"` now reads a full copy already in the local cache (`~/.svy/datasets`, or `SVYLAB_CACHE_DIR`) before trying the network, the most recently downloaded version first, so a dataset downloaded once, or a copied cache folder, loads offline; `force_download=True` and `source="remote"` still go to the catalog. `great-tables` is dropped from `report` and `all`: nothing used it.

- **Breaking: `ranktest` takes the rank score as `score=`; `method=` is the variance method.** `ranktest(y, group=..., method="kruskal-wallis")` becomes `ranktest(y, group=..., score="kruskal-wallis")`, so `method=` means `"taylor"` or `"replication"` as in `tabulate`, `ttest`, `glm.fit` and estimation. Passing a rank score as `method=` raises `INVALID_CHOICE` with a hint naming `score=`.

- **Breaking: `glm.fit` uses Taylor linearization unless `method="replication"` is passed.** It used replicate weights whenever the design had them, unlike estimation and the categorical tests, where replication is never implicit. `glm.fit(..., method="replication")` gives the previous replicate standard errors. With the Taylor default on a replicate design, the singleton rule applies and `TAYLOR_WITHOUT_DESIGN` warns when the design has no stratum or psu.

- **Breaking: `PROP_CI_BOUNDARY` is a note under the table, not a warning.** When a proportion is 0 or 1 and the interval method has none there (logit, beta, wilson), `prop()` and `mean(as_factor=True)` no longer raise a `SvyUserWarning`; the estimate prints one line under its table, `note: CI undefined at p = 0 or 1 for 19 rows (ci_method='logit')`, on every such result, a repeat on an unchanged sample included. The NaN bounds are in the table, so the note is shown by default. The finding is kept like `DOMAIN_SINGLETON_PSU`: it keeps its detail and hint, is on the estimate's `findings` (WARNING) and in `sample.warnings` (INFO), and its `extra` holds `n_rows` and every cell (`by`, `level`, `p`). A list of estimates prints one note, split by variable (`for 5 rows (a: 3, b: 2; ci_method='logit')`). Code that relied on the warning, e.g. running with warnings as errors, should check `estimate.findings`. `to_polars()` is unchanged.

- **Breaking: t-tests, rank tests, tables and GLMs refuse unhandled singleton strata.** `categorical.ttest`, `categorical.ranktest`, `categorical.tabulate` and `glm.fit` (Taylor variance) raise `SINGLETON_ERROR`, as estimation always has, when the design has strata with one PSU and no rule for them. They used to leave those strata out of the variance silently. Declare a rule, `sample.update_design(singleton=svy.Singleton(...))`; `svy.Singleton("skip")` reproduces the old numbers. A GLM on replicate weights is unaffected.

- **Breaking: `__svy_` columns are svy's; everything in `sample.data` is your data or your design's.** svy's bookkeeping is renamed and kept out of sight: the row index `svy_row_index` is now `__svy_row_index__`, the design keys `stratum_svy_internal_cols_concatenated` (and `psu_`, `ssu_`) are now `__svy_stratum_key__`, `__svy_psu_key__`, `__svy_ssu_key__`, and the singleton variance columns keep their `__svy_var_*__` names. None of them is shown by `sample.data`, `show_data`, `dtypes`, `meta` or the printed column count, or written by `svy.write_parquet` and the other writers; svy rebuilds them on construction and on every change. `sample.data` and the saved file hold the user's columns plus `design.columns()`, the weight-adjustment record's `__svy_cells_*`/`__svy_aux_*` snapshots included. The `svy_*` selection outputs (`svy_prob_selection`, `svy_sample_weight`, ...) are unchanged. A column named like the bookkeeping, in `Sample(...)`, `set_data`, `update_data`, `clone(data=)`, `mutate`, the value writers (`into=`), `cast` or `with_row_index`, raises `RESERVED_COLUMN` naming it; drop it from a frame taken from `sample._data`, or from a file written by an earlier version (its `__svy_var_*__` columns). Such a file's `svy_row_index` and `*_svy_internal_cols_concatenated` columns are now ordinary columns; drop them too.

- **The `PROP_CI_BOUNDARY` warning names the `by` columns** (`pov=0 in quint=poorest`, `q=poorest, zone=y` for several) instead of svy's key column, and lists the cells in domain order.

- **Breaking: the templates are consistent.** `controls_margins_template` and `control_aux_template` return the columns' own values as keys (an Int column gave `{'1': nan}`) and take one missing-value option, `na="error" | "level" | "drop"` (default `"error"`) with `na_label`; `cat_na=` and `by_na=` (also on `build_aux_matrix`) are refused with a pointer to `na=`. `controls_margins_template` no longer includes nulls as a level by default.

- **Breaking: weighting parameters are named for their values.** `rake(ll_bound=, up_bound=)` become `rake(bounds=(lo, hi))`: bounds on the factor g = new/old weight, `None` on a side for open, `None` for none. They are checked after raking, not enforced, as before (`BOUNDS_EXCEEDED`, now with `expected={"bounds": [lo, hi]}`). A bad `bounds` (not a 2-tuple, a non-number side, NaN or infinity, lo > hi) raises `INVALID_TYPE` or `INVALID_RANGE`. `calibrate(bounded=)` and `calibrate_matrix(bounded=)` become `bounds=`, which raises `NOT_SUPPORTED` (a `NotImplementedError`) when a side is set. `calibrate_matrix(control=)` becomes `controls=`. `strict=` on `poststratify`, `rake`, `calibrate` and `calibrate_matrix` becomes `on_nonconvergence="error" | "warn" | "ignore"` (default `"error"`; `strict=True` is `"error"`, `strict=False` is `"warn"`), covering `MAX_ITER_REACHED`, `CONVERGENCE_FAILED`, `CALIBRATION_NOT_MET` and the trim cycles. The old names are refused with `PARAM_RENAMED`, whose hint names the new parameter and shows the caller's values in the new form (`bounds=(0.5, None)`). Every public weighting method now documents every parameter.

- **Breaking: `standardize`, `adjust` and `trim` raise on non-convergence by default.** They take `on_nonconvergence="error" | "warn" | "ignore"` (default `"error"`) like the other iterative methods: for `standardize`'s trim-standardize cycle, `adjust`'s `trimming=` pass and `trim`'s iterations in any domain. They used to keep the result and warn (`MAX_ITER_REACHED`), which is now `on_nonconvergence="warn"`. With `"error"` the call raises `CONVERGENCE_FAILED` (for `trim`, naming the domains that did not converge) and the sample is left as it was.

- **Breaking: `rake`'s trim-rake cycles are capped by `trimming.max_iter`**, as in `poststratify` and `calibrate`; `rake(max_iter=)` now caps only the raking iterations of each pass. The cycles used to be capped by `rake(max_iter=)` and `trimming.max_iter` was ignored there. The finding and error name `trimming.max_iter`.

- **Breaking: every `on_*` parameter means the same.** `"error"` raises and leaves the sample as it was; `"warn"` records the finding and raises it once; `"ignore"` records it at INFO without raising (it used to record nothing). This applies to `on_nonconvergence`, `wrangling.join(on_unmatched=)` (`JOIN_UNMATCHED`), `wrangling.filter_records(on_singletons=)` (`SINGLETONS_DETECTED`) and `combine_samples(on_mixed_design=)` (`COMBINE_MIXED_DESIGN`, which was only logged). Defaults are unchanged. `filter_records(on_singletons="error", inplace=True)` now leaves the sample unfiltered when it raises, and an unknown `on_singletons` value is refused with `INVALID_CHOICE`.

- **Breaking: weighting errors are data.** Each input failure has a specific code (`CONTROLS_KEYS_MISMATCH`, `MARGINS_DISAGREE`, `RESP_STATUS_UNKNOWN`, and others under `svy.errors.WeightingError`, a `MethodError`), `expected`/`got` hold structured values (the cells present, `{"missing": [...], "extra": [...]}`, `{margin: total}`, `{status: count}`) instead of text, and hints use the caller's names and values. `SvyError.to_dict()` keeps them structured and JSON-safe. Rake's `INVALID_CONTROL_TOTALS`, `ZERO_CONTROL_TOTALS` and `INVALID_SHARES` become `CONTROLS_*` codes.

- **Breaking: weighting targets match the column's values, with a text fallback.** Every keyed input (`poststratify`/`normalize` controls and shares, each `rake` margin, `standardize` shares, `calibrate` controls and domains, `adjust` `resp_mapping`) matches a key to the column's own value first, then to its text form (`"1"` for 1, `"true"`/`"True"` for booleans, `"1.0"`/`"1"` for 1.0, ISO strings for dates), so controls stored as JSON work unchanged. Tuple keys match part by part. A key that could mean two levels, or two keys naming one level, is refused. One rule for extra keys everywhere: a key naming no level in scope is an error unless its target is 0 (calibrate used to drop them silently; rake failed in the kernel). A value listed under two `resp_mapping` codes is refused instead of the last one winning.

- **Breaking: one rule for findings.** A finding about the data or a sample is recorded in `sample.warnings` and raised once as a `svy.SvyUserWarning` (a `UserWarning`) at the caller's line, with the message `"[CODE] title: detail"`. `Sample.warn` applies it for every finding. An identical finding (same code and detail) is recorded and raised once per sample state: the state is the sample's data version, which changes on every data or design rebind (`set_design`, `update_design`, wrangling), so the same finding after such a change is a new event and is raised again, while repeating it on an unchanged sample is not. A fork has its own state and does not raise its parent's findings; the store's per-code cap (100) counts across states. A finding is raised when it tells the caller something they did not ask for, and only recorded (INFO) when it confirms a consequence of an explicit choice: trim audits, `WEIGHT_SUM_CHANGED` from `trim(redistribute=False)` (it was a WARNING), and `SELECTION_N_EXCEEDS_GROUP` under `wr=True`. `force=True` removals stay raised, since they also report what else was dropped. Findings that svy raised as a bare `UserWarning`, or only logged, now follow the rule with a code: combining samples (`COMBINE_*`, `PANEL_UNITS_LOST`, `PANEL_SMALL_OVERLAP`, `WAVE_LABELS_UNORDERED`, recorded on the combined sample), `add_stage` (`STAGE_PSUS_UNMATCHED`), selection (`SELECTION_*`), GLM (`GLM_ROWS_DROPPED`, `GLM_TERM_DROPPED`, `MAX_ITER_REACHED`), removed design fields (`DESIGN_FIELDS_REMOVED`), uncredited weight adjustments (`ADJUSTMENT_NOT_CREDITED`), replicate weights removed by a weight change (`REP_WGTS_RESET`) and cleared singleton handling (`SINGLETON_RULE_CLEARED`). Where there is no sample (a bare `Design.update`, allocation, datasets, SAS export, accessor registration) the warning is raised only, with the same category and line. Code that runs with warnings as errors now sees svy's findings, including ones that were only recorded before (e.g. `TAYLOR_WITHOUT_DESIGN`); filter them with `warnings.filterwarnings("ignore", category=svy.SvyUserWarning)`. Messages now start with the code.

  In weighting: rows left unadjusted because a cells, `by` or trimming-domain value is null are a finding, `CELLS_NULL_UNADJUSTED`, with the count per column in `got` (`{"zone": 3}`) and the number of rows in `extra`, from `poststratify`, `normalize`, `standardize`, `adjust`, `trim` and calibrate's `trimming.by`; the rows still keep their previous weight, and nulls outside `where=` are not a finding. Non-convergence kept under `on_nonconvergence="warn"` is `MAX_ITER_REACHED` (rake, and the trim cycles of `poststratify`, `standardize`, `rake` and `calibrate`); rake no longer prints "Warning: Raking did not converge". `standardize`'s partial domains are `DOMAIN_LEVELS_PARTIAL` and panel `adjust`'s skipped missing-in-scope rule `PANEL_SCOPE_NOT_WAVES`. Only `display_iter=True` prints. `on_nonconvergence="error"` still raises.

- **Breaking: `adjust(respondents_only=True)` drops only the rows the adjustment handled.** A row in no adjustment class, because its cell is null or it is outside `where=`, was not adjusted, so it now keeps its weight and stays in the sample whatever its response status; before, a nonrespondent, unknown or ineligible among them was dropped and its weight left the sample. This matches the `where=` documentation and panel `adjust`. Null-cell rows are reported by `CELLS_NULL_UNADJUSTED`, with `extra["nonrespondents_kept"]`; rows outside `where=` are the caller's choice and not a finding.

- **Breaking: domain and category levels keep the column's type.** `ParamEst.by_level` and `y_level` held the kernel's text: `by="zone"` gave `("3",)`, a boolean `by` gave `("false",)`, and `mean("zone", as_factor=True)` gave `"1.0"`. They now hold the column's own values (`(3,)`, `(False,)`, `1`) for every estimator, with `where=`, with several `by` variables (a tuple of values), and under Taylor and replication alike; so do `Estimate.domains`, `keys()`, the t-test's `by_level` and `group_level`, the rank tests' `by_level` and `group_levels`, and JSON payloads. A proportion of an integer-valued float column now reports `1.0`, not `1`, and string codes such as `"01"` are no longer read as integers. Test headers print numbers unquoted (`[1 vs 2]`). `contrast()` still accepts the old string keys (`{"3": 1, "1": -1}`, `"false"`, `"1.0"`). A level of a date, datetime, time or duration column goes into JSON as its ISO string with its type recorded under a top-level `"temporal"` field, and `from_json` gives the value back. Printed tables are unchanged, except that `as_factor` levels print as the column's values (`1`, not `1.0`).

- **Breaking: a bare number is always an absolute trimming bound.** `trim(upper=0.9)`, `TrimConfig(upper=0.9)` and `trimming=` read a number in (0, 1] as a quantile and a larger one as a cap, so an absolute cap of 0.9 (common after normalizing) silently became the 90th percentile. A number now always caps at that value; write `Threshold.quantile(0.9)` for the 90th percentile.

- **`Estimate.to_polars()` and `EstimateList.to_polars()` are a data view, no longer the printed table.** Levels keep their codes under the variable's name, and each variable with value labels gets a `<var>_label` column next to it (`by_label` and `y_level_label` with `tidy=False`). Rows sort by code. `EstimateList.to_polars()` leads with a `y` column when its members' variables differ, and an `x` column when their denominators do. Labels are on by default for both (`use_labels=False` drops the label columns); before, `Estimate.to_polars()` gave codes only and `EstimateList.to_polars()` put labels in place of the codes and variable labels in place of the names. A category level now keeps the type the estimator gives it, so a proportion's level column is an integer for an integer variable. Printing is unchanged (`to_polars_printable()`). A label column whose name is already a variable raises `LABEL_COLUMN_CLASH`.

- **Serialization schema `svy-result/0.4`.** `EstimateData` gains `as_factor`, which decides whether the table has a level column, and `labels`. `TDistData.df` is now `int | float`, so a GLM coefficient's design df stays an integer. All additive: `0.3` payloads still decode.

- **Breaking: `sample.singleton` is removed; singletons are handled on the design.** The rule is declared once with `svy.Design(..., singleton=...)` or `sample.update_design(singleton=...)` (`svy.Singleton`, above), so there is one place to specify it. `sample.singleton.center()` becomes `svy.Design(..., singleton="center")`, `.scale()`/`.skip()`/`.pool(name=)`/`.collapse(using=, within=, ...)` the method of that name, `.certainty()` `"self_representing"` (R's and Stata's "certainty" is svy's `"skip"`), `.handle(method, ...)` `svy.Singleton(method, ...)`, and `.combine(mapping)` `svy.Singleton("collapse", using={singleton: target})` for strata or `sample.wrangling.recode(psu_column, {new: [old, ...]}, replace=True)` for PSUs. Accessing `sample.singleton` raises `SINGLETON_API_REMOVED` (also an `AttributeError`) with these spellings. Its inspection methods are replaced by facts on the sample, like `sample.strata` and `sample.n_psus`: `detected()`/`show()`/`keys()`/`exists`/`count`/`last_result` by `sample.singletons` and `sample.n_singletons`; the collapse helpers (`candidates_for`, `suggest_mapping`, `compare`, `rank_strata`, `strata_profile`, `variance_contributions`, `summary()`) and `raise_error()` are gone (helpers for choosing a rule may return in another form). `svy.SingletonResult`, `svy.SingletonSummary` and `svy.SingletonHandling` are removed; `svy.SingletonMethod` names the methods. A rule now follows the data: a filter that changes the singletons applies it to them, instead of leaving variance strata built for the old data.

- **Breaking: `update(wgt=X)` keeps the design consistent with X.** `sample.update_design(wgt=X)` keeps the record and replicate weights when X is the current weight; on a weight an earlier design in `design_history` produced, and whose columns are all still in the data, restores that design's record and replicates (switching back to the raked weight after a trim restores the raking record); on any other column drops the record silently and drops the replicate weights with a warning, unless `rep_wgts=` is passed, which pairs them with X. `use_weight` follows the same rule. A bare `design.update(wgt=X)` keeps the record only if X is its `new_wgt` and the replicates only if X is their `wgt`. An explicit `wgt_adjustment=` or `rep_wgts=` always wins. Edits to other fields keep both.

- **Breaking: a `Design` whose `rep_wgts.wgt` or `wgt_adjustment.new_wgt` is not its `wgt` raises.**

- **Breaking: `Sample(data, design)`, `set_design` and `update_design` raise when the data lacks any `design.columns()` entry**, record columns included. A frame without them is not the frame the design describes; estimation used to fall back to fixed-weight standard errors with a warning.

- **Breaking: `ignore_reps=True` leaves the new weight without replicate weights** in `adjust`, `normalize`, `poststratify`, `standardize`, `rake`, `calibrate` and `calibrate_matrix`. The unadjusted replicates used to stay on the design next to a weight they do not go with. Their columns stay in the data and the previous design keeps them, so `update_design(wgt=<previous weight>)` brings them back.

- **Breaking: wrangling no longer writes new values into a weight column under its name.** The design's weight, every earlier design's weight, replicate weights, and the weight-adjustment record's columns (current and earlier, `__svy_cells_*`/`__svy_aux_*` included) are refused as targets of `mutate`, `recode(replace=True)`, `fill_null`, `top_code`/`bottom_code`/`bottom_and_top_code(replace=True)`, `categorize(replace=True)` and `cast`, inplace or not, and any other wrangling step that would change their values is refused too. An exact widening cast (Float32 to Float64, an integer to a wider integer or to a float that holds it exactly) is allowed. A weight overwritten in place is a new variable that a later weight's record or the replicates would still read as the old one. The `WEIGHT_OVERWRITE` error names each column and what reads it, and shows both ways out: write under a new name, or `rename_columns` first (which the design and its history follow), then write the freed name. Strata, PSUs and other design columns stay writable.

  `set_data`, `update_data` and `clone(data=)` apply the same rule to a new frame, compared positionally: a protected column whose values change is refused with `WEIGHT_OVERWRITE`, and a frame with a different number of rows is refused with `DATA_ROWS_CHANGED` when the sample has a weight-adjustment record, replicate weights or design history (rows changed outside svy cannot be checked against them; the hint points to `filter_records`, `join` and `combine_samples`). A plain design still accepts a new row count. The checks run before anything is rebound, and a later validation failure restores the sample.

- **`combine_samples(kind="panel")`** compares the waves' replicate designs without their paired weight and pairs them with the combined weight.

- **`Estimate.q_method` is `None` except on medians and quantiles**, and so is `EstimateData.q_method` (now `str | None`); every other result carried `Linear`. Payloads that say `Linear` still decode.

- **Every estimator refuses an `alpha` outside (0, 1)**, NaN included, with `INVALID_RANGE`, and a non-number (a string, a bool, `None`) with `INVALID_TYPE`: `glm.fit`, `predict`, `margins` and `contrast`, `estimation.mean`, `total`, `prop`, `ratio`, `median`, `quantile`, `corr` and `cov`, `categorical.tabulate`, `ttest` and `ranktest`, `Estimate.contrast`/`EstimateList.contrast`, and `SampleSize.estimate_prop`, `estimate_mean`, `compare_props` and `compare_means` (each value of a per-stratum mapping). The check runs before any work. `alpha=0` used to give infinite intervals, and a string or `None` failed deep inside.

- **Printed estimates name the estimated variable.** Means, totals, medians and quantiles print a `y: <var>` line above `where:`, and ratios print `y / x: <y> / <x>`. With labels on, the variable label replaces the name. Proportions and `as_factor` means are unchanged, since their level column is already headed by the variable. An `EstimateList` puts what its members share in the same lines, replacing the `: <var>` title suffix, and a `y` or `x` column for what varies; those columns follow `use_labels` too. The plain-text printer of an `EstimateList` now shows `where:`, as the rich one did.

### Fixed

- **`glm.fit(method="replication")` used the Taylor df when the replicate weights recorded none.** Without `RepWgts.df`, the replicate fit kept the design df (#PSUs - #strata - (k - 1)), which also shrank on a `where=` domain. It now uses `n_reps - 1` less k - 1, like estimation and the categorical tests, and does not shrink on a domain. Matches R `svyglm` on `svrepdesign(degf = n_reps - 1)`.

- **The singleton error on a replicate design did not say that the replicates were not used.** `tabulate`, `ttest` and `ranktest` compute a Taylor variance from the stratum and PSU columns even when the design has replicate weights. Estimation does the same unless `method="replication"` is passed. Without a singleton rule they raise `SINGLETON_ERROR`. On a replicate design the error now says that this variance is Taylor linearization and that the replicate weights are not used. Its hint says `method="replication"` uses the replicates (estimation, `tabulate`, `ttest`, `ranktest` and `glm.fit`).

- **`add_stage` results did not detect singletons.** The combined sample was built without its design keys, so a stratum left with one PSU (after a filter, say) went unnoticed and Taylor estimates left it out silently. It is now checked like a constructed sample, and applies a singleton rule carried from stage 1.

- **A zip holding no readable file was reported as missing.** `read_sas` on a `.zip` with no `.sas7bdat`, `.xpt`, `.xport` or `.ssp` member raised `FILE_NOT_FOUND` ("No file at x.zip") for an archive that exists. `read_sas`, `read_spss` and `read_stata` (and their `create_from_*`) now raise `ARCHIVE_MEMBER_NOT_FOUND`, whose detail lists the archive's files. Any other file a reader could not find while the data file exists is now named in the error instead of the data file.

- **`ranktest(method=svy.RankScoreMethod.VANDER_WAERDEN)` raised `Unknown rank method`.** `RankScoreMethod` members are now accepted as they are, and `"vanderWaerden"` is accepted as a string.

- **A printed ratio list with several denominators did not say which row was which.** `ratio("a", ["b", "c"])` printed rows with no `x` column; it has one now, as `to_polars()` already did.

- **`corr`/`cov` rows did not say which pair they were.** `to_polars()`, `to_polars_printable()` and the printed tables now have `y` and `x` columns after any `by` columns, in the order the pairs were requested; with labels on, the display shows variable labels and the data view adds `y_label`/`x_label` when a pair variable has one. `svy.serialize.to_polars` matches. `keys()` end with the pair (`("api00", "api99")`, `("E", "api00", "api99")`) instead of repeating `"api00"` or the domain, and a contrast key may name the pair either way round. A `by` variable named `y` or `x` raises `PAIR_COLUMN_CLASH` from `to_polars()`. Contrasting a multi-row `corr`/`cov` result now says that these results carry no between-row covariance, rather than pointing at `prop()`.

- **Nulls outside the `where=` domain raised.** Without `drop_nulls`, estimation required every analysis column to be complete on every row, so a null `y`, `by` label or domain flag on rows outside the domain (people without events after a full join, skip patterns) forced `drop_nulls=True`. As in R's `subset()`, a null in a column read only by `where=` now makes the row out-of-domain, and nulls in analysis columns on out-of-domain rows are ignored. Nulls inside the domain still raise, now saying so, and design columns must still be complete on every row. Out-of-domain rows keep contributing to the design, so estimates, SEs and df match R's `subset()`. Covers `mean`, `total`, `prop`, `ratio`, `quantile`, `median`, `corr`, `cov`, `ttest`, `ranktest` and `glm.fit(drop_nulls=False)`, Taylor and replication; `tabulate` already worked this way.

- **`cov`/`corr` with `drop_nulls=True` understated Taylor SEs.** A missing value in the second or later column dropped the row from the design, deleting whole PSUs when all their values were missing. It now zeroes the row's weight, as for `y` and R's `na.rm=TRUE`.

- **Int8, Int16, UInt8 and UInt16 columns crashed the estimators.** A stratum, PSU, `pop_size`, `by`, `where` or t-test `group` column of one of these dtypes (a Stata byte read with svy-io, or a `.cast(pl.Int8)` indicator) made every estimator fail with `cannot create series from Int8`, Taylor and replication alike. The response was not affected. Needs svy-rs with small-integer dtype support (see its changelog).

- **`singleton.scale()` on a calibrated design scaled each domain by its own strata.** R keeps a calibrated design's out-of-domain rows, whose scores are nonzero, so `nstrat/nokstrat` counts every stratum of the sample; svy counted the strata of the domain, and `by=`/`where=` SEs after `poststratify`, `rake`, `calibrate` or `standardize` differed from R. They now match.

- **The singleton rule reached only estimation.** `ttest` and `ranktest` never received `singleton.center()` or `singleton.scale()` (the setting was read from an attribute that does not exist), `tabulate` ignored every rule, including the recoded strata of `certainty()`, `collapse()` and `pool()`, and `glm.fit` had no singleton handling. All of them left singleton strata out of the variance, R's `lonely.psu = "remove"`. They now apply the sample's rule as estimation does, R's `"adjust"` and `"average"` included, within `where=` domains too, for every GLM family. t statistics, table SEs and the Rao-Scott F, Gaussian and logistic GLM SEs, and rank tests match R.

- **`singleton.center()` gave the wrong variance for domain totals.** A singleton stratum's PSU total was centered at the mean of every PSU total in the sample, and a singleton stratum without domain rows still contributed. R, which estimates a domain on the subsetted design, averages over the PSUs of the strata holding domain rows and leaves the other strata out. svy now does the same for `where=`, `by=` and rows dropped for missing values, in totals, per-category totals, means, ratios, proportions, quantiles and correlations. Means, ratios and proportions rarely moved, since their scores sum to zero within the domain; totals did (by 5-7% in the test data). A calibrated design keeps the whole sample, as in R: its scores are nonzero outside the domain. Covariances between domains are unchanged, as in R's `svyby(covmat=TRUE)`.

- **Table levels came back in the kernel's order and sorted as text.** `tabulate` cells, `to_polars()`, `rowvals`/`colvals`, `crosstab()` and printed tables listed `10` before `2`, and an Enum's levels alphabetically. Levels are now ordered on the column's values: an Enum's in the Enum's order, numbers numerically. Cells are listed by row level, then column level.

- **`trimming=` cycles stopped after one pass.** `poststratify`, `standardize`, `rake`, `calibrate` and `calibrate_matrix` checked the trimming bounds right after trimming, where they always hold, so every cycle ended after its first pass and `trimming.max_iter` had no effect: a cap that needed more than one trim-and-readjust pass failed however many cycles were allowed. The bounds are now checked on the readjusted weights. Calls that converged before give the same weights.

- **An unreachable control in a `trimming=` cycle is `TRIM_INFEASIBLE`**, not `CONVERGENCE_FAILED` / `MAX_ITER_REACHED` with a hint to raise `max_iter`. When a cycle fails and a control is outside the totals its units can reach within the bounds (a cell, margin level or calibration column; per `by=` domain), the error names it with its total, reachable range, unit count and, for a cell or level, the bound its units need on average. It follows `on_nonconvergence`: `"warn"` and `"ignore"` keep the last cycle's weights and record `TRIM_INFEASIBLE`. For `rake` only fixed bounds (a number or `Threshold.absolute`) are diagnosed, since a relative bound is resolved again each cycle.

- **A GLM fit on separated data reported meaningless standard errors, silently.** When the response is perfectly predicted on some rows (quasi-complete separation, e.g. a `Cat` level that is all 0), the estimates along that direction are infinite; IRLS stops once the deviance settles and printed the stopped values with SEs that are rounding (sometimes NaN, with a raw numpy warning and t = 0, p = 1) or small and finite with p < 1e-20, as R's svyglm does. The fit now finds the rows it drove to the boundary and the coefficients they alone determine, for binomial (every link), Poisson and negative binomial fits, `where=` included. Those coefficients keep their stopped estimate (`predict()` is unchanged) but their SE, t, p, CI and covariance row and column are NaN, as are the model Wald tests and AIC; with replicate weights, a coefficient separated in any replicate refit is NaN too. A `GLM_SEPARATION` finding names the coefficients, the rows, the combination still identified (`_intercept_ + quint_nat_poor`), and for a `Cat`, the levels on which the response never varies. The identified coefficients are unchanged and match R and Stata's `svy: logit`. `term_test`, contrasts, margins and prediction SEs are NaN exactly where they depend on an unidentified coefficient.

- **`trim` lost or gained weight total silently when redistribution was impossible.** With `redistribute=True`, a bound on the wrong side of a domain's mean positive weight (`upper` below it, `lower` above it) ended with every weight at the bound, the total changed and only the INFO audit recorded (`converged=True`, so `on_nonconvergence` never applied). It now raises `TRIM_INFEASIBLE` before anything is written, whatever `on_nonconvergence`, naming each failing domain with its bound, weight range, mean, `n` and total in `got`; the hint suggests a bound relative to the weights (`Threshold.quantile(0.99)`, `Threshold("median", 3.5)`) or `redistribute=False`. Also applies to `trim`'s `by=`/`where=` domains and `adjust(trimming=)`.

- **`create_brr_wgts` and `create_jk_wgts(paired=True)` crashed with a multi-column PSU** when strata had to be paired. The replicates now equal those built from a single column holding the same composite key.

- **`wrangling.distinct()` without `cols` never removed duplicates**: svy's row index took part in the check. Only the user's columns are compared now.

- **`add_stage` with a next-stage `Sample` whose `psu` is the stage-1 PSU made `ssu` equal to `psu`**, and estimation then crashed. The next stage's `psu` only links rows to their stage-1 PSU; the combined design's `ssu` is now `None`.

- **`clean_names` renamed the selection outputs** (`svy_sample_weight`, `svy_prob_selection`, `svy_number_of_hits`, `svy_certainty` and their `_stage1`/`_stage2` forms) under camel, pascal, kebab, upper or title case; it reserved names svy never writes. They are kept now, and a user column cleaned into one of them gets the `_1` suffix instead of the selection output.

- **`add_stage` with a `Sample` as the next stage carried that sample's design keys** into the combined sample, where they described the next stage's strata rather than the combined design's. They are left behind; svy builds its keys from the combined design.

- **`trim` and `calibrate` checked `wgt_name` only after doing the work.** A refused `trim(wgt_name=<existing column>)` still raised the findings of the trim it then discarded, and `calibrate` with a taken name and unmet controls raised `CALIBRATION_NOT_MET` instead of `WGT_NAME_EXISTS`. Both now check the name first.

- **Taylor `mean`, `prop` and `ratio` returned no rows when one domain had only zero weights**, for every `by=` level and silently; a `where=` to such a domain returned nothing too. The domain now keeps its row with NaN estimate, SE and CI (df 0), as R's `svymean(subset())` and as svy's replication path already did; the other domains are unaffected. A ratio domain whose weighted denominator is zero is NaN the same way. `total` is unchanged (0, SE 0). Kernel errors in `mean`/`total`/`prop`/`ratio` are no longer turned into an empty result.

- **`calibrate` and `calibrate_matrix` never checked that the controls were met**, except with `weights_only=True`: a singular system or inconsistent controls stored weights that missed them. Every path now checks `X'w` against the controls (relative tolerance 1e-4, absolute for a zero control; well-posed calibrations in the test suite miss by at most 7.5e-9). `on_nonconvergence="error"` (the default) raises `CALIBRATION_NOT_MET` before anything is written, with the targets in `expected`, the achieved totals in `got` (per domain, only the domains that miss, with `by=`) and the largest relative miss in `extra`; `"warn"` and `"ignore"` keep the weights and record the finding. A trimming cycle keeps its own check (`CONVERGENCE_FAILED` / `MAX_ITER_REACHED`).

- **A failed weighting call could leave an `inplace=True` sample half-changed.** `poststratify(trimming=..., strict=True)` wrote the new weight and design before its trim-cycle check, so on failure the sample was modified although the error said it was not; `adjust` with an invalid `trimming=` failed after its weight and rows were written. Every weighting call now runs on a private copy and is adopted only on success, so a failure leaves the data, design and history as they were, inplace or not (diagnostics recorded before the failure are still kept with `inplace=True`). The poststratify and standardize trim cycles now run before anything is written.

- **`trim(by=...)` with nulls in `by`** crashed on a text column and silently left the rows untrimmed on a numeric one; those rows are left untrimmed and recorded (`CELLS_NULL_UNADJUSTED`). The same for calibrate's `trimming.by`. A `poststratify` whose in-scope rows all have a null cell raises `NO_ROWS_IN_SCOPE` with the null counts.

- **`calibrate(where=..., trimming=...)` lost the diagnostics** recorded while calibrating the scoped rows (skipped trimming domains, non-convergence); they are now on the returned sample.

- **`calibrate_matrix(by=)` with nulls in `by` crashed** with a `TypeError`; it raises `BY_NA`. `poststratify` whose `where=` matched nothing raised a kernel `ValueError`; it raises `NO_ROWS_IN_SCOPE`.

- **String keys failed on non-string columns.** `poststratify({"1": ...})` on an Int column raised a keys mismatch, and `rake` on a Boolean column failed with a bare `np.False_`.

- **`total(y, as_factor=True)` ignored `as_factor`** and returned the total of the numeric column. It now gives one row per level with that level's estimated count, its SE, a Wald interval, the design effect when asked and the covariance across levels and by-groups, so levels can be contrasted (R `svytotal(~factor(y))`, `svyby(..., svytotal)`). Taylor and replication.

- **Replication `mean(y, as_factor=True)` ignored `as_factor`** and returned the mean of the numeric column. It now gives the per-level shares, as the Taylor path does.

- **`as_factor=True` failed on a string or categorical column** (y was cast to float), and with `drop_nulls=True` a missing value became a level of its own (`0.0`, estimate 0). A missing value now takes the row out of the domain, matching R's `na.rm = TRUE`.

- **`prop(y, drop_nulls=True)` dropped the rows with a missing y**, so a PSU with no observed y left the design and the Taylor SE, covariance and intervals were wrong. A missing y (null, NaN or infinity) now takes the row out of the domain, matching R's `svymean(~factor(y), na.rm = TRUE)`. Replication estimates were already right.

- **A two-sample t-test or rank test on a numeric group ordered the groups as text**, so groups 2 and 10 came out as `(10, 2)` and the difference was reported with its sign flipped relative to R. Numeric groups are now ordered by value.

- **Estimate rows came back in a different order on each run.** With `by=`, the kernel returned domains in hash order, so `Estimate.estimates`, `keys()`, `domains`, `covariance` and saved payloads changed order between runs of the same code. Rows are now sorted by domain level, then by category level, in the order `to_polars()` lists them: numbers numerically, strings naturally (`"a2"` before `"a10"`), and levels differing only in case by their exact text (`"B"` before `"b"`). The covariance is permuted with the rows. `to_polars()` and printed tables use the same tiebreak, so such levels no longer interleave. An ungrouped proportion of a numeric variable now lists `10` after `9`, not after `1`.

- **Levels of an Enum column came back sorted as text.** A `by=` column, or the variable of a proportion or `as_factor` mean, cast to `pl.Enum` now lists its levels in the Enum's order, in `estimates`, `keys()`, `domains`, `covariance`, `to_polars()` and printed tables, also when value labels would sort otherwise. Other columns keep the sorted order. `Estimate.level_orders` records each Enum's categories, and saved payloads carry them as `level_orders`, so `svy.serialize.to_polars` lists rows the same way. Schema `svy-result/0.6`.

- **A t-test or rank test group coded `False` or `0` printed an empty Level cell.** The cell was built with `group_level or ""`.

- **Saved results lost NaN and infinity, and `from_json` failed on them.** JSON has neither, so `to_json` wrote each as `null`, which then refused to decode into a `float` field: a singleton domain's interval, a CV of an estimate at 0 or a NaN quantile limit made the saved result unreadable, and a NaN `deff` came back as not requested. `to_json` still writes `null`, and now records the exact value under a top-level `"nonfinite"` field keyed by JSON Pointer (`{"/estimates/3/cv": "inf"}`); `from_json` restores it. Consumers that ignore the field see `null` as before. A payload written without the field reads a `null` plain float as NaN. Schema `svy-result/0.4`.

- **Singleton handling was not part of a saved design.** A design saved and restored, or a `Sample` rebuilt from `sample.design`, lost it and gave different SEs.

- **Singletons were detected only when a sample was built or its data or design replaced.** A `filter_records`, `recode` or `mutate` that left a stratum with one PSU went unnoticed, and estimation ran without the singleton error a freshly built sample raises. Singletons are now detected again after every change to the rows or the stratum/PSU/SSU columns.

- **Singleton variance strata went stale after data changes.** They were built once, when the rule was applied: after `collapse(using={"d": "a"})`, recoding the strata `b` into `c` left the SE at its value before the recode. They are now rebuilt from the current data.

- **After `update_design` changed the strata or PSUs, singleton detection read the old ones** (singleton detection and the estimation check), because the internal stratum/PSU key columns were kept rather than rebuilt.

- **`Design.__eq__` and `__hash__` ignored `wgt_adjustment`**, so a raked design equalled the same design without its record.

- **Wrangling did not know the weight-adjustment record.** `remove_columns`, `keep_columns` and `select` now refuse to drop record columns (including `__svy_cells_*` and `__svy_aux_*` snapshots) without `force=True`. `force=True` also cleans what depended on the column: the record, the design's `wgt` and the replicate weights that went with it (their columns stay), `PopSize` columns, and stale internal stratum/PSU columns; one warning lists what was removed. `rename_columns` and `clean_names` carry renames into the record, `PopSize`, `rep_wgts.wgt` and earlier designs in `design_history`, and an inplace `rename_columns` or `clean_names` that cannot be applied leaves the sample untouched.

- **Replicate weight columns were found by pattern, not by the spec.** Estimation took every column matching `^prefix\d+$` (any case) as a replicate, so a look-alike such as `w2023`, `w21` or `W1` next to `w1..w20` failed with `REP_WEIGHT_COUNT_MISMATCH` or, on one path, entered the variance. `rename_columns` treated renaming such a column as a replicate rename, and a look-alike `w01` next to unpadded `w1..w20` switched the detected padding. Replicate columns are now the spec's own `prefix` + 1..`n_reps`, with the padding and casing under which all of them are present.

- **A failed `set_design` or `update_design` left the sample half-updated**, with the rejected design installed and recorded in `design_history`. The sample is now left as it was.

- **`median()` and `quantile()` always reported `q_method` as `Linear`.** The values used the requested rule, but `Estimate.q_method` and the serialized `q_method` field did not. They now give the rule used, Taylor and replication, and the printed header shows it (`MEDIAN (TAYLOR, q_method=higher)`).

- **GLM predictions and margins truncated their confidence level**: `alpha=0.001` printed `99% CI`. It now prints `99.9% CI`.

- **`GLMFit.to_dict()` raised `TypeError` on every fitted model**: the coefficients and statistics are numpy scalars, which msgspec does not encode. It now returns plain Python values, as do `GLMCoef.to_dict()` and `GLMStats.to_dict()`.

## [0.30.0] — 2026-09-25

### Added

- **`wrangling.join(other, on, cols=None, into=None, suffix=None)`** brings variables from another Sample or frame onto this sample's records: the household weight onto the person file, frame variables onto the sample, response status onto the selected units. A left join that keeps every record in order and leaves the design alone; `other`'s weight arrives as an ordinary column. `on` maps key names when they differ (`{"hh": "hh_id"}`). `cols` picks what comes in (default: every non-key column), `into` names any of it here as `recode(into=)` does (`into={"wgt": "hh_wgt"}`), and `suffix` is appended to the remaining names that already exist. Nothing on this sample is renamed or overwritten: a name that still clashes is refused, design variables included, as are a key that repeats on `other` (`validate="1:1"` checks this side too), key types that do not match (integer widths, text with categorical, and a decimal identifier with an integer one when every value is whole, as SPSS and Stata store IDs, are joined), names svy reserves, and names that would read as this sample's replicate weights. Variable and value labels carry over from a Sample. Unmatched records get nulls and a `JOIN_UNMATCHED` warning with the count (`on_unmatched="ignore"|"warn"|"error"`, as `on_singletons`); `indicator=` adds a column marking the matched records. Inner, semi and anti joins are `indicator=` followed by `filter_records`, which checks singletons. `selection.add_stage` stays the join for chaining a second stage, which rebuilds the design.

## [0.29.0] — 2026-09-13

### Fixed

- **Taylor quantile and median intervals were centered at `p`.** The Woodruff interval inverted the weighted CDF at `p ± t·se_p`, as R's `oldsvyquantile(interval.type="Wald")` does. It is now centered at the estimated CDF at the quantile, `F(q̂) ± t·se_p`, as in R's `svyquantile`. On a step CDF the two differ, so limits and SEs changed wherever `F(q̂) ≠ p`, most on small or tied data. `q_method="higher"` matches `qrule="math"` and `"linear"` matches `qrule="hf4"`. A limit whose probability falls outside [0, 1] is now NaN, and so is the SE, instead of being clamped to the sample minimum or maximum. Replicate-weight quantiles are unchanged.

- **Proportion CIs under `where=` used the whole-sample `n`.** `beta`, `korn-graubard` and `wilson` read the domain sample size in the t-adjustment `(t(n−1)/t(df))²`, in Korn–Graubard's cap `min(n, n_eff*)`, and as the effective sample size at p = 0 or 1. Under `where=` (and `where=` with `by=`) that count included every out-of-domain row, so a `where=` domain got a narrower interval than the same domain through `by=`: a few decimals for `beta`, but a Korn–Graubard bound at p = 0 hundreds of times too narrow on a small domain of a large survey. `n` is now the number of rows in the domain with a nonzero weight, for every design and for Taylor and replication alike. Zero-weight rows represent no population units and are not counted, which differs from R's `nrow()` when a file carries them; R's `svyciprop(method="beta")` also uses the whole sample for calibrated and PPS designs, where svy does not.

- **`singleton.skip()` dropped the singleton strata from the point estimate.** The rows were filtered out before estimation, so `mean`, `total`, `ratio`, `prop`, quantiles, covariances and regressions were computed on the remaining strata alone; only the SE of a total came out as R's `lonely.psu="remove"`. All rows now stay in the estimator and the one-PSU strata contribute nothing to the variance, matching R for every estimator. `tabulate` was unaffected. The docstring, which promised that rows were removed, now describes the variance recipe.

- **`singleton.scale()` did not match R's `lonely.psu="average"`.** SEs for means, ratios, proportions and covariances were computed after dropping the singleton strata's rows, which changes the estimator, and then multiplied by `1 − f` instead of `1/(1 − f)`; the two errors cancelled only when the singleton strata held exactly a share `f` of the weight. The separate full-sample pass for the point estimate read the raw data frame: an unrelated Int8/Int16/UInt8/UInt16 column raised `ComputeError`, `by=` and `ratio()` with an integer denominator raised, and `where=` silently returned the whole-sample estimate. There is now a single pass: all rows stay in the estimator, singleton strata contribute no variance, and every Taylor variance, covariance and design effect is multiplied by `1/(1 − f)`. Totals were already right.

- **`singleton.scale()` inflated every domain by the whole-design singleton fraction.** R's `lonely.psu="average"` counts `nstrat/nokstrat` over the strata present in the rows being estimated, and `subset()` and `svyby()` drop rows, so a `by=` level or `where=` domain that leaves whole strata out gets its own fraction. svy applied the full-design `1/(1 − f)` to every estimate: a domain holding none of the singleton strata was still inflated, and one holding a larger share of them was under-inflated. The factor is now counted per estimate over the strata with in-domain rows, a domain with no singleton stratum is left alone, and a domain lying entirely in singleton strata reports NaN, as in R. Full-sample estimates and domains that touch every stratum are unchanged.

### Changed

- **`logit`, `beta` and `wilson` return NaN bounds at an estimated proportion of 0 or 1**, instead of a zero-width `[p, p]` that read as an interval known with certainty. A `PROP_CI_BOUNDARY` warning names the affected cells and points to `ci_method="korn-graubard"`, which keeps its one-sided interval there. With no residual degrees of freedom every method, `korn-graubard` included, now returns NaN (as R does); `beta` and `korn-graubard` used to skip the t-adjustment and return an interval. A zero SE at 0 < p < 1 still gives `[p, p]`. The comparisons use a 1e-12 tolerance, so floating-point noise in an SE or a p-hat no longer decides which case applies.

- Degrees of freedom count PSUs with a nonzero weight, not a positive one, so a PSU carrying only negative calibrated weights is counted (R's `degf`).

## [0.28.0] — 2026-09-08

### Added

- **Negative binomial**, for counts a Poisson cannot hold. `family="negative_binomial"` (or `"nb"`), with `Var(mu) = mu + mu^2/theta` and R's `okLinks` — `log`, `identity`, `sqrt`.

  ```python
  m = sample.glm.fit(y="visits", x=["age", svy.Cat("region")], family="nb")
  m.fitted.stats.theta, m.fitted.stats.theta_se
  ```

  Left to itself, theta is estimated by maximum likelihood alongside the coefficients and the standard errors come from the **joint `(coefficients, theta)` design-based sandwich** — `survey::svymle` over the negative binomial likelihood, the method in Lumley's *Complex Surveys* (Appendix E) and what `sjstats::svyglm.nb` implements. `stats.theta_se` is the design-based standard error of the dispersion itself.

  Pass `theta=` and it is treated as known: no row for it, and the variance conditions on it, matching `svyglm(family = MASS::negative.binomial(theta))`. These are different numbers, not two routes to one — on `apistrat` the joint standard errors run from 25% under to 13% over the conditional ones, and on Lumley's own NHANES example 2% under to 12% over. The orthogonality that makes them agree asymptotically is a property of the model, and a design-based sandwich is the thing that declines to assume it.

  On a replicate-weight design an estimated theta raises: the spread of the refits would only mean something if every replicate re-estimated it. Pass `theta=` there.

  All of it is in the kernel, like every other family — the dispersion loop and the joint variance included. That needed digamma, trigamma and lgamma written out in `svy-rs`, for the same reason `norm_cdf` already was.

- **`cauchit` and `sqrt` links.** Binomial gains `cauchit` — the inverse Cauchy CDF, the heavy-tailed alternative to probit, so a few observations far out on the linear predictor cannot dominate the fit — and Poisson gains `sqrt`, the variance-stabilising link for counts. `FAMILY_LINKS` is now exactly R's `okLinks` for every family, with no links R has that svy does not. Both refuse `exponentiate=`: exp(β) is not a ratio on either.

  ```python
  sample.glm.fit(y="voted", x=["age", svy.Cat("region")], family="binomial", link="cauchit")
  ```

- **`read_stata(encoding=)` is forwarded to the reader** instead of being dropped with a warning. A Stata 13 file holding UTF-8 text (the Nigeria GHS-Panel Wave 5 free-text sections) now reads with `encoding="utf-8"`, or `encoding="utf8-lossy"` to replace undecodable bytes, an option `read_spss` and `read_sas` accept as well; the parse `IoError` for that failure carries the engine's hint naming the option.

- **Panel surveys, with no new type.** A panel is a long `Sample` whose `Design.case_id` identifies the followed case and whose `Design.wave` orders its rows. `svy.combine_samples(kind="panel", case_id=...)` stacks the waves and validates the pairing (unique id within each wave, consecutive-wave overlap, design columns constant within a case, later waves' units a subset of wave 1's); `Design(case_id=..., wave=...)` declares the same on a long file. When no PSU is declared the case is the variance PSU, so `mean(y, by="wave")` and its contrasts carry the between-wave covariance without being told to — the change SE equals the wide-frame individual-change SE, not the naive independent-waves one. Producer longitudinal weights stay ordinary columns selected with `use_weight()`; identical producer replicate weights are accepted across waves.

  ```python
  s = svy.combine_samples([w1, w2, w3], kind="panel", case_id="person_id")
  s.estimation.mean("inc", by="wave").contrast(svy.estd(3) / svy.estd(1) - 1)  # percent change
  ```

- **`wrangling.lag(cols, n=1)`** — the one panel primitive: the value of a column at the case's wave `n` steps back (a lead if negative), null across a skipped wave as Stata's `L.y` (`gaps="skip"` takes the previous observed row). Transitions are `tabulate("y_lag1", "y", where=wave == t)` or `prop(y, by="y_lag1", where=wave == t, drop_nulls=True)`; paired change is the existing `ttest(y, y_pair="y_lag1", where=..., drop_nulls=True)`.

- **`weighting.adjust()` on a panel** applies the nonresponse factor to the case: every row of the case gets its own weight times the case's factor (so a case-level base weight stays case-level), a nonrespondent case gets 0 on all its rows, and a case with earlier rows but none in scope is a nonrespondent — attriters need no row to be adjusted for. `respondents_only` drops nonrespondents at the scope waves only. Chain one call per wave with `where=col("wave") == t` to build longitudinal weights.

- **`categorical.tabulate(where=)`** — a subpopulation table with R's `subset()` semantics: rows outside the domain keep their design columns and get weight 0, so the PSU structure and the design df are those of the full design (matching `svymean(~interaction(...), subset(d, ...))`, `svytotal` and `svychisq` to 1e-9). Cells are formed from the domain's categories only, and a null key outside the domain is not missing data.

- **Delta-method contrasts.** `svy.estd()` expressions now accept `*`, `/`, constants, `.log()` and `.exp()`: ratios, percent change and log-ratios are estimated by the delta method on the same design df, matching R `svycontrast` to 1e-11. Linear expressions keep the exact `L V Lᵀ` path; the `{key: coef}` dict form stays linear.

- **`panel_syn_2026`** — a bundled synthetic three-wave panel (1200 cases, ~15% attrition per wave, producer longitudinal weights, a binary and a continuous outcome) for the panel tutorial and tests.

### Fixed

- **`svy.col(...).explode()` will not change behaviour under polars 2.0.** polars 1.44 deprecates the default of its `empty_as_null`, and 2.0 flips it: an empty list would stop yielding a null row and yield no row at all. A row that disappears on a dependency upgrade is one fewer observation in whatever is estimated downstream, so svy passes the argument explicitly and keeps today's behaviour. `explode(empty_as_null=False)` selects the other one.

  This raises the polars floor to **1.36.1**, where `empty_as_null` was added (1.35.1 does not have it). The alternative was a runtime version check, and svy has none anywhere else.

  On polars ≥ 1.44 the deprecation warning is also gone; because the test suite escalates `DeprecationWarning` to an error, `test_explode` had been failing there and passing locally only on the lockfile's pinned 1.39.3.

- **IRLS started from the wrong place for binomial and Poisson.** The starting mean is R's `family$initialize` — `(w·y + ½)/(w + 1)` for binomial and `y + 0.1` for Poisson — where svy used `(y + ½)/2` and `max(y, 1e-10)`, ignoring the weight. IRLS stops on a relative change in the deviance, so on a flat surface where it starts decides where it stops: cloglog on `apistrat` landed 3e-5 from R's coefficients, with the deviances agreeing to 14 digits. svy now follows R's iterate sequence, ending on the same iteration.

- **`cauchit`'s inverse link is computed the way R's `pcauchy` is.** `arctan(η)/π + ½` cancels in the tails — three and a half digits gone at η = −1000 — so outside [−1, 1] the tail comes from `arctan(1/η)`. The forward link is `−1/tan(πμ)` rather than `tan(π(μ − ½))`, which is catastrophic as μ approaches 0 or 1.

- **`glm.fit()` reported failures as results.** An empty `where=` domain, or an all-zero weight column, returned a fit of all-zero coefficients (or, for gamma and poisson, a `TypeError` from the response check); `x` and `2 * x` "fitted" with SE 0 and an F statistic around 1e30; more parameters than observations came back through a pseudoinverse. Each of these now raises `ModelError` naming what is wrong — the collinear term by name, in the model's own column order.

- **A GLM that ran out of iterations was reported like a converged one.** `fit()` now warns, giving the iteration count and the tolerance, and so does dropping rows for an invalid weight, dropping a `Cat` with fewer than two levels among the fitted rows, and — as a `ModelError` rather than a polars "duplicate output name" — listing the same predictor twice.

- **`where=` fitted the complement domain too** and threw it away. The predicate now reaches the kernel as a Boolean mask instead of a `"true"`/`"false"` by-column, so only the requested domain is fitted (1e6 rows x 20 covariates: 1.22 s → 0.45 s). The estimates are unchanged.

- **`glm.predict()` and `glm.margins()` were wrong on an int, float or bool-coded `Cat`.** Both rebuilt a dummy column by slicing the level out of the coefficient *name* and comparing it to the raw column as a string, which numpy answers all-False without raising: every row got the reference-level prediction (off by up to 0.26 in probability on the test model) and every categorical average marginal effect came back exactly 0.0 with SE 0.0. The fitted coefficients were correct throughout, which is what kept it quiet. The design matrix is now rebuilt from the level values in their fitted dtype, through the same polars expression the fit used — and, as a side effect, in one pass instead of a Python loop over object arrays (predict on 1e6 rows: 0.72 s → 0.12 s; a 10-level categorical AME: 5.9 s → 0.8 s).

- **Prediction data is validated.** A missing predictor column raises `ModelError` naming it (was a raw polars `ColumnNotFoundError` or a bare `KeyError`), and a categorical value the fit never saw — including a null — raises instead of being silently coded as the reference level, in `predict()` and in `margins(at=)` alike.

- `categorical.tabulate()` ignored `Design.pop_size`: every table on a design with a finite-population correction reported the fpc-free standard errors (the `ttest` facade had the same gap). The fpc is now applied, matching R `svymean(~interaction(...))` and `svychisq` on an `fpc=` design.

### Changed

- **`stats.scale` is the Pearson dispersion for every family**, `Σ wᵢ(yᵢ−μᵢ)²/V(μᵢ) / (n_obs − k)` on the fit's own weight scale — R `glm()`'s and Stata `glm`'s "(1/df) Pearson". Two deliberate departures. Binomial and Poisson used to report a hard-coded 1.0; the estimate is the overdispersion diagnostic a count model needs, and design-based SEs never use it, so nothing else moves. And R `summary.svyglm` reports `svyvar(resid(pearson))` instead, a design-weighted *variance* of the Pearson residuals — not the textbook estimator, and not what someone comparing against `glm()` or Stata expects — so that is not copied.

- The dispersion's divisor is `n_obs − k`, not the design residual df: the dispersion is a moment estimate, while the design df belongs to the t reference distribution. The same model on the same rows used to report a different scale for every design.

- `combine_samples`: `kind="cross_sectional" | "cs" | "panel"` replaces `units="independent" | "shared"`; default wave labels are `"wave 1".."wave k"` instead of `"s1".."sk"`; the combined weight column `wgt_name` is always created from each wave's own weight (divided by k under `adjust="average"`), so the waves may name their weights differently. A panel keeps the base-wave design and now accepts a later wave that lost PSUs (with a warning) instead of requiring identical design units.
- `Design.describe()` shows `Case id` and `Wave` rows, and `PSU  None (variance: <case_id>)` when the case is the fallback PSU; on a panel the design summary lists the case overlap between consecutive waves.

### Removed

- `Design.row_index`. `Design.case_id` is the record identifier on cross-sections and panels alike (non-null, unique; unique within wave on a panel). `Design(row_index=...)` now raises `TypeError`. The hidden `svy_row_index` column is unchanged plumbing.
- `combine_samples(units=...)`, replaced by `kind=` without a shim (pre-stable).

## [0.27.0] — 2026-08-31

### Added

- **`svy.combine_samples()` — repeated cross-sections and panel waves.** Stacks several samples and analyzes them as one stratified design: data pooling, not estimate pooling. Each independent wave contributes its own strata (wave → stratum → PSU), so Taylor variance treats waves as independent without being told to. Caller order is time order, and an existing wave column (NHANES `SDDSRVYR`, say) is reused and validated rather than replaced.

  ```python
  svy.combine_samples([w1, w2, w3], adjust="average")  # period-average population
  ```

  `adjust="average"` divides the weights by k, which matters only for totals — means, proportions and ratios are invariant to it. `units="shared"` is the panel case, where the same units recur across waves.

- **Linear contrasts over estimates, via `svy.estd()`.** Any `Estimate` or `GLMFit` can be contrasted against its own estimands using the between-estimate covariance:

  ```python
  m = sample.estimation.mean("api00", by="stype")
  m.contrast(svy.estd("E") - svy.estd("H"))
  fit.contrast({"H vs E": svy.estd("stype_H") - svy.estd("stype_E")})
  ```

  Accepts a contrast expression, a sparse `{key: coefficient}` dict, or several named contrasts at once. Keys are the row identities `keys()` lists, and metadata value labels are accepted wherever unambiguous. Inference is t-based on the full design df (R's `degf` convention), not the per-row domain-aware df.

  Quantiles and medians raise rather than returning a number: Woodruff intervals do not arise from a linearized score column, so no between-quantile covariance exists to combine.

- **Marginal effects for categorical predictors.** `margins()` now returns a discrete contrast per non-reference level — `mean_w[mu(x, var=k) - mu(x, var=ref)]` with a delta-method SE — instead of skipping the term. Matches R marginaleffects' factor contrasts; on apistrat the `stype` contrasts agree to 1e-9 and the SEs to 2e-10.

  This fixes a wrong-shaped answer, not just a missing feature: `margins(variables=["stype"])` previously returned an empty list, and the default `margins()` dropped categorical terms with only a `log.warning`. A variable with no derivative w.r.t. any fitted coefficient now raises instead of being silently skipped.

- **`exponentiate=` on `GLMFit.to_polars()` and `.show()`.** Reports exp(β) with exp of the link-scale interval — an odds ratio for `logit`, a rate ratio for `log`, a hazard ratio for `cloglog` — and names the column for the link. It refuses the links where exp(β) is not a ratio (`identity`, `probit`, `inverse`, `inverse_squared`) rather than printing a meaningless number.

  The interval is the exponentiated link-scale interval, so it is not symmetric about the ratio, and `std_err`/statistic/p-value stay on the link scale where the Wald test is computed — a symmetric standard error around a ratio is the mistake this is meant to prevent. Matches `exp(coef(f))` and `exp(confint(f))` from R.

- **`offset=` on `glm.fit()`.** A known term on the link scale, coefficient fixed at 1 — what makes a rate model possible:

  ```python
  s.glm.fit(
      y="events", x=["age", svy.Cat("region")], family="poisson", offset="log_exposure"
  )  # coefficients are log rate ratios
  ```

  Carried through the whole model: IRLS working response, deviance, the sandwich, `predict()` and `margins()`. Matches R `survey` 4.5 to 2.5e-15 on coefficients and 5e-10 on SEs. Null deviance is the intercept-only fit *carrying the offset*, found by a one-parameter IRLS the way R's `glm()` refits it — the weighted-mean shortcut is only valid without an offset — and reproduces R's `null.deviance` exactly.

  **`predict()` includes the offset, where R's `predict.svyglm(newdata=)` drops it.** R's own two answers disagree: on the same rows `fitted(f)` returns `exp(Xb + offset)` and tracks the observed counts, while `predict(f, newdata=)` returns `exp(Xb)`. svy follows `fitted()`, which is also what Stata's `predict` after `glm, exposure()` does. Passing `newdata` without the offset column raises rather than silently predicting a rate.

- **Inverse Gaussian family for `glm.fit()`.** `family="inverse_gaussian"` (canonical link `inverse_squared`, R's `1/mu^2`) completes the exponential-family set. The kernel already implemented it and `DistFamily.INVERSE_GAUSSIAN` already named it — only the Python family map withheld it. Matches R `survey` 4.5 to twelve significant figures on coefficients, SEs and deviance across weighted, clustered, stratified and stratified-clustered designs.

- **`DistFamily` is exported.** `svy.DistFamily` and `svy.core.DistFamily` now resolve, matching `LinkFunction`, which was already exported. `family=` and `link=` both accept a plain string or their enum.

- **Probit and cloglog links for `glm.fit()`.** `family="binomial"` now accepts `link="probit"` and `link="cloglog"` alongside `logit`, completing the binomial link set. Both are wired through the whole model: coefficients and sandwich SEs, `predict()` on the response scale, and `margins()` — average marginal effects and predictive margins, whose delta-method SEs need the link's second derivative.

  ```python
  s.glm.fit(y="insured", x=["age", svy.Cat("region")], family="binomial", link="probit")
  ```

  Verified against R `survey` 4.5 across weighted, clustered, stratified and stratified-clustered designs — coefficients and SEs to 1e-7 relative, deviance to 1e-14 — and against `marginaleffects` 0.32.0 for AME and predictive margins. `probit` and `cloglog` map onto (0, 1), so pairing either with a non-binomial family now raises instead of fitting something meaningless.

- **`Sample.weighting.standardize()` — direct standardization.** Reweights each domain to a common composition so rates are comparable across domains that differ in it. Age is the usual axis, but any composition variable works.

  ```python
  s.weighting.standardize(
      cells="agecat",                          # composition axis
      shares={"(0,19]": 55901, "(19,39]": 77670, ...},   # counts or proportions
      by=["race", "riagendr"],                 # domains
      where=svy.col("hi_chol").is_not_null(),  # scope
  )
  ```

  `target(g, c) = share(c) × Ŵ_g`, so domain totals are preserved and only the within-domain composition is reshaped. `Ŵ_g` is computed under the same scope that built the cells, which removes the usual footgun — a domain total estimated over a different set of rows than the one being standardized. Domains missing a level are renormalized over the levels they have, with a warning.

  It is a third name, not a third machinery: it runs on the same engine as `poststratify`. `standardize(by=None)` and `poststratify(shares=…)` are deliberately the same operation, each named for the community that uses it.

  Verified against R `survey::svystandardize` 4.5 — weights to a relative tolerance of 1e-12, and the NHANES `HI_CHOL` by race × sex example to 4.8e-14 across all eight domains.

  **Standardized weights are analysis-specific.** `where` bakes one variable's missingness into the weights and `by` bakes in the domain structure, so estimating a different variable or a different breakdown on the same standardized sample is silently wrong.

- **Calibration-aware Taylor variance.** A weighting method that pins population quantities now records what it pinned, and the Taylor path centres the linearized scores against that structure — R `survey`'s `svyrecvar` `postStrata` loop. Covers `mean`, `total`, `ratio`, proportions, quantiles, tabulation, `glm`, and one- and two-sample t-tests, grouped and ungrouped, under poststratification, raking, GREG calibration and standardization.

  Verified against survey 4.5 on apiclus1 to twelve significant figures or better, including the cases where the two implementations are easy to get subtly wrong: raking centres on the *unweighted* margin mean, GREG fits its residual with the *previous* weights, and cell means are always whole-sample — a subpopulation filter does not restrict them, because the adjustment was not performed inside the subpopulation.

- **`where=` on all seven weighting methods.** Scope, not domain: matching rows receive the adjustment, and the rest keep their previous weight, so the new column is complete and `design.wgt` can repoint to it. This is the same keyword and the same reading as estimation's `where=`, with a different consequence — estimation zero-weights for subpopulation variance.

### Changed

- **Requires `svy-rs >= 0.16.0`.** The GLM offset and the probit/cloglog links call into kernel entry points 0.15.0 does not have, so the pin moves to `>=0.16.0,<0.17.0`.

- **BREAKING: a family now admits only the links it has a model for.** `glm.fit()` validates the `family`/`link` pairing against the `okLinks` set of R's family constructors, so pairings that were never a model are rejected up front instead of failing deep in the kernel — or, in the case of `binomial` + `inverse_squared`, converging on a meaningless fit and reporting it as a result. Newly rejected: `logit`/`probit`/`cloglog` outside `binomial`, `inverse`/`inverse_squared` outside the families whose canonical link they are. Every previously working *model* still works; what stops working is the combinations that only appeared to.

- **BREAKING: `by=` is now `cells=` on `adjust`, `normalize` and `poststratify`.** `cells` names the groups that each receive one derived adjustment factor; `by` continues to mean "repeat independently per group" everywhere it survives (`calibrate`, `trim`, and `standardize`). Keeping one word for both would have compromised a term of art.

- **BREAKING: `factors=` is replaced by `shares=`.** In `poststratify` this is close to a rename — `factors` already computed `f × grand_total`, which is shares, unnormalized. What changes is that `shares` are normalized first, so a vector that does not sum to 1 now pins composition instead of silently rescaling the population. In `rake` it is a genuine removal: `factors` there multiplied each category by its *own* current weight sum, which has no share reading and which no workflow can supply in advance, since raking is iterative. `rake` gains `shares=` (marginal proportions) in its place.

- **BREAKING: a scalar `controls` now requires `cells=None`.** The rule across every level/share method is that a scalar names one cell and a dict names many; `controls` sets the total and `shares` preserves it. Previously `poststratify(300, cells="region")` silently ignored `cells` and rescaled to the grand total — verified bit-identical to `normalize(300)` with no groups. `poststratify(331_000_000)` with no cells is unaffected and remains the way to pin a known population size.

  Renamed and removed parameters raise an error naming the replacement rather than reporting an unknown keyword.

- **Multi-column `cells` bind by tuple key**, and key-mismatch errors now echo the keys as written — `('R2', 'D1')` rather than the internal `'R2_&_D1'` encoding.

- **`rake` now rejects margins that disagree on a population total.** Margins were validated only in isolation, so inconsistent totals — the classic reason IPF fails to converge — simply ran to `max_iter` and returned whatever they reached. With `shares=` the consistency is structural.

### Fixed

- **The missing-values error named a parameter that does not exist.** `assert_no_missing` told users to set `drop_missing=True`, which is the internal helper's argument, not a public one — following the advice raised `TypeError`. All four call sites gate on `drop_nulls`, which is what the message now says.

- **`print()` on an `EstimateList` of proportions.** `prop()` over a sequence of variables built one level column *per variable*, so a diagonal concat unioned them into a staircase of mostly-empty columns — eight conditions gave eight sparse columns, a ~118-character box, and every number truncated to an ellipsis. The members now stack under one shared `level` column beside `y`, which for the eight-condition case brings the table to 71 characters at full precision.

  Only the stacked case changes. A single `prop()` still heads its level column with the variable name, `mean()` over a list is untouched, `quantile()` keeps its `prob` column, and a `by=` column stays distinct from the level column — including when a variable is itself named `level`, where the shared column moves aside.



- **`categorical.ttest` ignored the finite population correction.** The t-test built its variance without ever asking for an FPC column, so on a design with `pop_size` it returned the answer for sampling with replacement — standard errors too wide, `t` too small. One- and two-sample tests were both affected; on apiclus1 the statistic was off by a factor of `1/sqrt(1 − 15/757)`. It now matches R `svyttest` to fourteen significant figures.

- **One target-resolution path.** `normalize` and `poststratify` derived their control arrays independently, with two different label-to-code conventions. Both now resolve every argument form to absolute per-cell targets in one place, which is also the single form crossing into Rust.


> **Note on variance after a calibrating adjustment.** `poststratify`, `rake`, `calibrate` and `standardize` pin quantities in the population, which removes sampling variability. Both variance paths now account for this: replication re-adjusts each replicate column, and Taylor centres the linearized scores within the pinned cells. Previously only replication did, so Taylor standard errors on a calibrated design answered a slightly different question — on the NHANES standardization example they differed from R by roughly −11% to +14%. Point estimates were never affected.
>
> The record is honoured only while it still describes the data. Estimating on a different weight, or dropping a column the adjustment referenced, falls back to treating weights as fixed — and says so, once per data/design rebind.


### Removed

- **BREAKING: `ModelType` and `FitMethod` are no longer exported.** Both arrived with the monorepo migration and were never wired up — no consumer in `svy`, its tests or its docs, and neither enum's values were matched anywhere. `ModelType` was also misleading: it named four family+link *combinations* where `glm.fit()` takes the two separately and now accepts eleven. Use `DistFamily` and `LinkFunction`. The definitions are commented out in `core/enumerations.py` rather than deleted, alongside the other parked enums there.

## [0.26.0] — 2026-08-28

A breaking change to the weighting API, and a substantial cut to import time.

### Changed

- **BREAKING: `Sample.weighting` no longer mutates the sample you call it on.** All eleven transforming methods — the four `create_*_wgts`, `adjust`, `normalize`, `poststratify`, `rake`, `calibrate`, `calibrate_matrix`, `trim` — now return a new `Sample` and take `inplace: bool = False` to ask for the old behaviour. Both branches return a `Sample`, so chaining is unchanged and `s = s.weighting.…()` keeps working exactly as before.

  This is not a new convention: all 19 `wrangling` methods already take `inplace: bool = False` and default to copying, and `singleton`'s five transforms always return a new `Sample`. `weighting` was the only namespace that mutated unconditionally, and the only one with no way to ask for a copy — `grep -rn inplace src/svy/` hit nothing outside `wrangling/`.

  The reassignment idiom hid it, so it surfaced only when two variants branched off one sample — which is what a method comparison, a sensitivity check, or a docs page does:

  ```python
  boot = base.weighting.create_bs_wgts(n_reps=10, rep_prefix="bs")
  jack = base.weighting.create_jk_wgts(rep_prefix="jk")
  # before: boot is jack is base. 33 jk* columns in the frame, and a design
  #         still reading method=Bootstrap prefix='bs' -- so an estimate off
  #         `jack` silently used the bootstrap columns and coefficients.
  ```

  **What breaks:** code that called a weighting method and then read the receiver without capturing the return. Add `inplace=True`, or capture the result. Code already written as `s = s.weighting.…()` needs no change.

  The isolation covers diagnostics as well as data: an operation that raises under the default leaves the caller's warning store untouched, because "this call had no effect on my sample" is only true if it covers everything. The error is still raised and still emitted to the log; `inplace=True` is how you ask for the warning to land on your sample.

- **`import svy` was paying for scipy before you asked it anything.** Importing the package cost ~0.80 s, and 383 ms of that was `scipy.stats`, pulled in along the chain `svy.serialize` → `svy.categorical` → `svy.estimation.base`. Nothing about that import was needed to *reach* svy — it was needed only by whichever call eventually wanted a quantile.

  Six modules imported scipy at module scope: `estimation/base.py`, `regression/base.py`, `regression/margins.py`, `engine/size_and_power/size.py`, `engine/size_and_power/power.py`, and `utils/hadamard.py`. What made this stubborn is that fixing any one of them alone changes nothing — scipy loads once and the other five ride `sys.modules`, so the cost simply moves. All six had to go together.

  The uses turned out to be narrow: estimation, regression and margins want the t and F quantiles, size and power the normal, hadamard a single `scipy.linalg` call. Each import now sits in the function that needs it, matching what `categorical/base.py` had already been doing in four places — this finishes a refactor that had stalled partway.

  `import svy` now costs ~0.27 s and `scipy.stats` is off the import path entirely; it loads on the first call that actually needs a distribution. Nothing about the numerical results changes.

- **`svy.datasets` now loads on first use rather than on import.** The root package imported it purely so it would be reachable as an attribute, which is what a module-level `__getattr__` handles. Worth ~30 ms — not the ~180 ms an import profiler credits to it, since most of that is polars and numpy, which `datasets` merely imported first and which the rest of svy needs anyway. `svy.datasets.load(...)`, `from svy import datasets` and `import svy.datasets` all behave exactly as before.

### Fixed

- **BRR validated its strata in two passes, and sent one of them to the wrong subsystem.** `create_brr_wgts` checked `< 2` PSUs first, raising `INSUFFICIENT_PSU`, and only then checked for odd counts. A frame carrying both therefore reported the lone-PSU stratum, and revealed the odd ones on the next run — one class of problem per attempt, on a validation that could have been answered in full the first time.

  The split also borrowed a question that is not BRR's. A stratum with one PSU is a **singleton**, which matters to Taylor linearization and has its own subsystem — `Sample.singleton`, with `collapse`, `combine`, `pool`, `certainty` — none of which the hint mentioned; it said "Combine small strata or check design specification." For BRR the count is not a singleton question at all: a stratum of 1 and a stratum of 3 fail for exactly the same reason, a PSU with no partner.

  BRR now asks one question — is the PSU count a multiple of 2 — and reports every stratum that fails it in a single error, naming each with its count:

  ```
  ❌ BRR needs 2 PSUs per variance stratum [ODD_PSU_COUNT]
  BRR pairs PSUs into variance strata of exactly 2. Found 3 strata whose PSU
  count is not a multiple of 2, leaving a PSU with no partner.
  - got: a=1, b=3, c=5
  ```

  "Multiple of 2" rather than "equal to 2" because `create_brr_wgts` pairs: a 4-PSU stratum becomes two variance strata of 2 and is valid. `INSUFFICIENT_PSU` is now the paired jackknife's alone, which is the one method that genuinely distinguishes the two — it absorbs an odd count into a triplet but still cannot pair a lone PSU.

- **The odd-PSU BRR error pointed at an API that no longer exists.** Its hint read `Use method='jk2' which allows 2-3 PSUs per stratum`. `method='jk2'` was `create_variance_strata`'s parameter — a function removed in 0.25.0 — and `method` is not a parameter of `create_brr_wgts` either, so the one line telling you what to do instead named a parameter of a gone function on a function that never had it. "2-3 PSUs per stratum" was equally stale: `create_jk_wgts(paired=True)` pairs any count ≥ 2 and absorbs an odd one into a triplet.

  The hint now names `create_jk_wgts(paired=True)`, says why BRR cannot do the same, and tells anyone who needs BRR specifically to fix *every* stratum listed rather than one. Its test asserted `pytest.raises(Exception)` and nothing more, which is how the text drifted unnoticed; it now pins the code, the `where`, and that the remedy names a real API.

- **Regenerating replicate weights left the previous method's design in place.** `create_brr_wgts` and `create_jk_wgts` recorded their result with `Design.fill_missing(rep_wgts=…)`, which by definition only fills a field that is currently `None` — so once any replicate design existed, the record of what had just been built was silently dropped. `create_bs_wgts` and `create_sdr_wgts` used `Design.update` and were unaffected, which is the whole of the difference: it was an inconsistency inherited from the monorepo migration, never a decision.

  Building a second set of replicates therefore wrote the new columns and kept the first method's metadata — and estimation reads the metadata, not the columns:

  ```python
  s = s.weighting.create_bs_wgts(n_reps=10, rep_prefix="bs")
  s = s.weighting.create_jk_wgts(rep_prefix="jk")
  # before: 33 jk* columns in the frame, design.rep_wgts reading
  #         method=Bootstrap prefix='bs' n_reps=10.
  #         mean(method="replication") -> Estimate: MEAN (BOOTSTRAP), off `bs*`.
  ```

  Unlike the mutation defect fixed alongside it, this one fired on the plain `s = s.weighting.…()` idiom, in both orders, and switching methods mid-analysis is exactly when someone does it — comparing a jackknife against a bootstrap, or moving to JK2 after seeing the replicate count. Both now use `update`: the design describes the columns that were just written, and a declaration that no longer matches them is replaced rather than preserved.

## [0.25.0] — 2026-08-26

### Added

- **Replicate weights carry the units they were built from.** `stratum` and `psu` on every variant name the columns the replicates were drawn over — a separate question from `Design.stratum`/`Design.psu`, which describe the analysis design and are what Taylor linearizes over. Producers collapse strata and suppress PSUs for disclosure, publishing a distinct pair (`VARSTRAT`/`VARUNIT` and its many spellings) alongside — or instead of — the design variables:

  ```python
  JackknifeWgts(prefix="rw", n_reps=8, kind="jkn", stratum="VARSTRAT", psu="VARUNIT")
  ```

  They appear in `repr` and `print(design)`, are validated as columns at `Sample` construction, and are rewritten by `wrangling.rename_columns` and protected by `remove_columns` exactly like design columns. Generators record whatever they used, so a generated design states its provenance rather than leaving a later reader to assume it matches the Design. The Poisson bootstrap records neither, drawing independent per-unit factors and having no units by construction.

  They take the same shapes `Design`'s do — `str` for the single collapsed identifier producers usually ship, or a tuple when the unit is several columns together — and the same spellings mean the same thing on both objects, including `("region",)` staying a one-tuple rather than being unwrapped. Multi-column units are grouped on directly rather than through the internal concatenated column `Design` builds, so nothing implementation-specific reaches anything reading provenance back.

- **`create_brr_wgts` and `create_jk_wgts(paired=True)` pair PSUs into variance strata themselves.** `stratum_name` names the created column (the house `wgt_name` convention), `order_by` pairs adjacent PSUs in that order — what a systematically-sampled frame wants — and `shuffle` pairs at random. `stratum`/`psu` on all four generators build from columns the Design does not name, without mutating it.

- **Poisson bootstrap replicate weights ([#131](https://github.com/samplics-org/svy/pull/131)).** `sample.weighting.create_bs_wgts(kind="poisson")` generates Beaumont–Patak generalized bootstrap weights, which need only a weight column. The default `kind="rao-wu"` is the stratified Rao–Wu–Yue rescaling bootstrap and still requires `psu` on the design — the guard is deliberately not shared, since the Poisson bootstrap exists precisely for files that have no PSU. Both kinds use the same `1/R` per-replicate coefficient; they differ in how the replicates are drawn, not in how the variance is scaled.

  Beaumont, J.-F. and Patak, Z. (2012). On the generalized bootstrap for sample surveys with special attention to Poisson sampling. *International Statistical Review*, 80(1), 127–148.

- **`scale`: the coefficients a producer publishes ([#7](https://github.com/samplics-org/svy/issues/7)).** Replicate weights often ship with a documented per-replicate variance coefficient that is not the method's default. CETIC publishes the ICT Households microdata with `0.0065365334145709` at R = 200, which bakes in a finite-population correction. Declaring it is now a parameter rather than an arithmetic exercise:

  ```python
  svy.RepWeights(method="bootstrap", prefix="REP", n_reps=200, scale=0.0065365334145709)
  ```

  A scalar is broadcast to every replicate; a sequence must match `n_reps` and is checked at construction. It replaces, rather than multiplies, the method default: `V = Σ_r scale_r · (θ_r − θ̄)²`. svy's `scale` is R `svrepdesign`'s `scale × rscales` folded into one field, so `svrepdesign(type = "bootstrap", scale = c, rscales = rep(1, R))` is `scale=c` here, with no conversion factor. `examples/ict_households.py` drops the `sqrt(scale * R)` workaround it used to demonstrate.

- **Jackknife designs say which family they are.** `JackknifeWgts.kind` takes R's `svrepdesign(type=)` names — `"jk1"` (unstratified delete-one-PSU, `(R−1)/R`), `"jkn"` (stratified, `(n_h−1)/n_h` per replicate), `"jk2"` (paired, one replicate per stratum, `1.0`). `"paired"` is accepted as an alias for `"jk2"`: it describes the design, not the replication scheme, since a JKn on a paired design is still JKn.

  The default is `None` — unspecified. `None` and `"jk1"` produce the same number but are different statements, and svy claims only what it knows or was told. A producer withholding design variables is not evidence that the weights are unstratified.

- **`Sample.rep_coefs` shows which coefficient was applied to which replicate**, keyed by the actual column name:

  ```python
  >>> sample.rep_coefs
  {'jk1': 0.6667, 'jk2': 0.6667, 'jk3': 0.6667, 'jk4': 0.5, ...}
  ```

  `coefficients()` on the variant remains the machine path — a list of `n_reps` floats in replicate order, the shape the kernel takes — but a bare list makes the assignment something a reader has to trust rather than check, and for an unbalanced JKn the assignment *is* the answer: the same coefficients against a different order give a different standard error.

  It lives on `Sample` rather than on `rep_wgts` because only the frame resolves the column names: a design declaring `prefix="REP"` against a file shipping `REP001..REP200` knows the replicate count but not the padding, so the struct alone would key this on `REP1` and be confidently wrong. Empty when the design carries no replicate weights, and it raises whatever `coefficients()` raises rather than reporting a number it does not have.

  `rep_wgts.coef_source` names the provenance alongside it — `"scale"` (the user asserted them), `"derived"` (svy computed them and cannot redo it) or `"default"` (the method's standard value). A varying vector also prints its distinct values with counts now, `0.667 x3, 0.5 x4`, rather than first-and-last — which two numbers land at the ends is an artefact of the producer's replicate order, while the counts are the design.

- **`kind` is optional once the units are named.** `jk1`/`jkn`/`jk2` is expert vocabulary; naming the columns the replicates were built from is not, and requiring both asks for the same fact twice in the harder of the two languages. With `stratum` and `psu` declared, svy reads the scheme off the counts — one replicate per PSU across several strata is JKn, per PSU in a single stratum is JK1, one per stratum is JK2 — and records it, at INFO level so the inference is auditable:

  ```python
  JackknifeWgts(prefix="jk", n_reps=8, stratum=("region", "urban"), psu="psu")
  # -> kind='jkn', rep_coefs=0.5 (derived)
  ```

  This used to refuse, on the grounds that deriving a kind would turn "the producer withheld the design" into "these weights are unstratified". That was right while the counts came from `Design.stratum`, which says nothing about how the replicates were drawn; the units declared on the weights are exactly that statement.

  A `kind` that the units *contradict* is now an error rather than a warning, but only when `n_reps` lands exactly on another scheme's count — then the label is simply wrong and svy can say which it should be, and warning would ship a coefficient wrong by a known factor. Declaring `jk2` against 8 replicates and 8 PSUs raises and names `jk1`/`jkn`. A count matching no scheme still only warns: a frame subset to fewer PSUs than the weights were built from is not a mislabelling.

- **JKn coefficients are derived when the declared units allow it.** `(n_h−1)/n_h` is the only standard coefficient that is not closed-form in `n_reps`, so it used to have to be supplied by hand. Given `kind="jkn"` plus the `stratum` and `psu` *the replicate weights name* (not the Design's — see above), svy now works it out at `Sample` construction. A `kind="jkn"` with no units named, or with nothing derivable from them, warns at construction and raises from `coefficients()`. Balanced designs — every stratum the same `n_h` — take a fast path where the coefficient is uniform and the replicate-to-stratum mapping never has to be found.

  Unbalanced strata are not a different method, just JKn with a coefficient that varies by stratum, so the only thing missing is that mapping — and a delete-one-PSU replicate states it by zeroing the PSU it drops. svy now reads it back: one aggregation to PSU level, and the recovered vector is identical to what `create_jk_wgts` would have assigned, to the last bit. Only replicate → *stratum* is needed, since the coefficient is constant within a stratum.

  It applies only where the delete-one signature holds — every replicate column zeroing exactly one otherwise-nonzero PSU, no PSU dropped twice. A bootstrap, a BRR or a Fay-style variant fails that and falls back to refusing, rather than being handed a confidently wrong vector. `scale` remains the answer for files that do not zero.

  A declared kind is also checked rather than merely trusted: `jk1` and `jkn` imply one replicate per PSU, `jk2` one per stratum. Mismatches warn rather than raise, since a legitimately subset frame has fewer PSUs than the weight columns were built from. An unspecified kind on a stratified design warns too — svy has evidence the JK1 global is probably wrong, but no claim to act on.

### Fixed

- **`kind="jk1"` against stratified units silently returned the unstratified coefficient.** `jk1` and `jkn` imply the same replicate count — one per PSU — and differ only in stratification, which the replicate-count check never looks at. So the one mismatch it structurally could not catch was the expensive one: `jk1` on units declaring several strata used `(R−1)/R` where `(n_h−1)/n_h` is correct, overstating standard errors by 32% on a 4-strata × 2-PSU design, with no warning. Naming a `stratum` unit says the replicates were drawn within those strata and `jk1` says they were not, so it now raises and names `jkn`. Replicates genuinely drawn without regard to strata are declared by naming only `psu`.

- **A declared JKn with a psu but no stratum silently produced the JK1 coefficient.** `(n_h−1)/n_h` is a per-stratum quantity; with no stratum named, the PSU count fell back to a single group holding every PSU and the derivation returned `(R−1)/R` — the JK1 global — under a JKn label. On 4 strata × 2 PSUs that is 0.875 where 0.5 is correct, an 8% error in the standard error, with no warning. It now refuses, the same way an unmet `kind="jkn"` claim already did.

- **Building BRR or JK2 weights no longer destroys the design strata.** `create_variance_strata` ended by overwriting `Design.stratum` with the collapsed variance strata — its only way of handing the result to the generator that ran next. Every later Taylor estimate then silently linearized over pseudo-strata: on a 6-strata × 4-PSU frame the SE moved from 0.858 to 0.641 and df from 18 to 12, with no warning and the original column still sitting in the frame. Pairing is now internal and its output is recorded on the replicate weights, so `Design.stratum` is Taylor's alone and is left exactly as declared.

- **`create_jk_wgts(paired=True)` no longer undercounts replicates.** Called on strata with more than two PSUs — i.e. without the old pairing pre-step — it produced one replicate per *original* stratum instead of one per variance stratum, in silence: 6 where 12 were correct, understating the variance. It pairs first now. **This changes published standard errors** for anyone who called it without the pre-step.

- **`create_brr_wgts` no longer requires a stratum.** It raised `BRR requires 2 PSUs per stratum` on any unpaired design, and `stratum=None` was rejected outright with a hint to go and build variance strata by hand. Both cases now pair and build.

- **A row-level `order_by` column paired PSUs more than once.** Uniquing on the whole row left the same PSU present several times, so it was assigned to several variance strata and some ended up holding a single PSU — which the BRR kernel then rejected. First occurrence in the frame now wins per PSU.

- **Renaming or dropping a unit column follows through to the replicate weights.** `_rep_wgts_with_renames` only remapped `prefix` and returned early when no replicate column matched the rename — the common case, since renaming a variance-stratum column touches no replicate column. The units were also absent from the protected set, so dropping one was neither blocked nor cleaned. They are now rewritten on rename, need `force=` to drop, and are cleared rather than left dangling when force-dropped.

- **`method=None` no longer auto-selects replication, and Taylor on a replication-only design says so.** The default resolved to replication whenever the design carried replicate weights and had no `stratum`/`psu`, and to Taylor otherwise. That made the *estimator* depend on inputs the estimator never reads — replication consumes the replicate columns and `coefficients()`, nothing else — so declaring a single design column silently moved the standard error:

  ```
  mean("y"), identical replicate weights throughout
    wgt only             -> Jackknife  se=1.252718
    wgt + stratum        -> Taylor     se=1.171192
    wgt + psu            -> Taylor     se=1.002973
    wgt + stratum + psu  -> Taylor     se=1.063071
  ```

  It was worst for JKn, where `stratum` and `psu` are exactly what svy needs to derive `(n_h−1)/n_h`: the one action that makes JKn usable was the action that switched JKn off. `None` is now the unstated Taylor default the signature `Literal["taylor", "replication"] | None` always implied, not a third mode. **Replication is opt-in: pass `method="replication"`.**

  Falling through to Taylor alone would have reinstated the worse half of the original bug, which is why the auto-detection existed. Without `stratum` or `psu` every row is its own PSU in one stratum, so linearization is SRS-like — on a 200-row file with 8 replicates, `df=199` against a true 7, silently. That case now emits `TAYLOR_WITHOUT_DESIGN` and proceeds, for the explicit `method="taylor"` spelling too: the hazard is in the number, not in who asked for it.

- **A JKn design that cannot be derived warns at construction.** `kind="jkn"` with no `psu` to count from, or with unbalanced strata, built a `Sample` in silence and failed only when an estimate was requested — at a call site far from the cause. Both dead ends now emit `JACKKNIFE_COEFS_UNAVAILABLE` naming which one it hit. The `MethodError` from `coefficients()` stays lazy on purpose: such a `Sample` is still perfectly usable for Taylor, for wrangling and for `where=`, so raising at construction would block work that never touches replication. What was missing was the early signal, not the error.

- **The JKn error names both remedies, not one.** It named only `scale=`, sending anyone whose file *does* carry `psu` off to hand-compute coefficients svy would have derived for them. It now offers declaring `stratum`/`psu` first, and `scale=` for the unbalanced case where that cannot help.

- **`create_bs_wgts(kind="poisson")` fails cleanly against an older `svy-rs`.** `rust_create_poisson_bs_wgts` was missing from the `ImportError` fallback, so the name was never bound and the guard raised `NameError` instead of the intended message.

- **`MethodError.not_applicable` no longer doubles the sentence-ending period.** The template appended `.` to a `reason` that ~24 call sites already ended with one, producing `…(got psu=None)..`.

- **`RepWeights.df` is annotated `float`, matching what it has always stored.** It was declared `int | None` while the kernels hand back an f64, so a repr read `df=499.0` against an `int` annotation. Widened rather than coerced: `df` feeds a t-quantile, which is defined for fractional df, and Satterthwaite-style effective df is fractional by construction. An `int` is still accepted and stored unchanged.

- **A user-supplied replicate coefficient was silently discarded for bootstrap, BRR and SDR ([#7](https://github.com/samplics-org/svy/issues/7)).** Before [#131](https://github.com/samplics-org/svy/pull/131) the override was applied at one site in the kernel — `rscales.unwrap_or_else(|| replicate_coefficients(method, n_reps, fay_coef))` — and was therefore method-agnostic by construction. #131 moved coefficient computation into Python and scattered it across four per-variant `coefficients()` methods, which gave every method its own chance to forget. Three of four forgot: the field was accepted, stored, length-checked, and then dropped, so a bootstrap declared with a producer's published scale silently returned the `1/R` answer.

  `coefficients()` is now a template method on the shared base. The override is resolved there, at the single point of use, and the variants implement only their own default — they never see it, so a new variant cannot regress this again. **No published standard error changes:** #131 landed after `svy-v0.24.1` and was never released.

- **Estimation and regression could scale the same design differently.** `GLM._rep_coefs` re-derived the coefficients by substring-matching a stringified method tag (`if "boot" in m`), and honoured the user's override for every method while the estimation path did not. One `Design` therefore produced differently scaled standard errors from `sample.regression.glm(...)` and `sample.estimation.mean(...)`. It is gone; both call `rep_wgts.coefficients()`.

- **A declared paired jackknife used the wrong coefficient.** JK2 has one delete-one replicate per stratum and a coefficient of `1.0`; the global `(R−1)/R` understates the variance by exactly that factor. Declaring `kind="jk2"` now gets `1.0`. Relatedly, `kind="jkn"` with nothing to compute the per-stratum coefficients from — no `scale`, no design variables — refuses rather than substituting the JK1 global, which on a 4-strata × 2-PSU design overstates standard errors by `sqrt(7/4)`, 32%. An unmet claim fails; an absent one (`kind=None`) still falls back to `(R−1)/R` exactly as before.

- **Labelled variables were never `is_categorical` ([#130](https://github.com/samplics-org/svy/issues/130)).** `Sample(data=df)` infers `mtype` from the polars dtype, and `import_labels_from_svyio_meta` brought across labels while leaving that untouched — so every labelled variable in a survey recode stayed `Numerical Continuous` and `is_categorical` was `False`. Deriving a codebook from it classified an entire DHS-style file as continuous. The importer now revises `mtype` on import: it honours a measurement level the file declares, and otherwise asks whether the value labels cover every observed value. On a Stata census file this takes 16 labelled variables from 0 categorical to 16.
- **Measurement type is inferred from label coverage, not label presence.** "Has labels" alone would misread a continuous variable that labels only a sentinel code — a "how many TVs?" count labelling just `0 = none` and `4 = 4 or more` is not a five-level factor. A variable becomes `NOMINAL` only when every observed non-null value carries a label; partial coverage, an all-null column, and a column absent from the frame all leave `mtype` alone, as does a type the user set by hand. `ORDINAL` is assigned only when the file says so, since coverage cannot distinguish it from `NOMINAL`.
- **The polars deprecation filter never worked.** `filterwarnings = ["error::DeprecationWarning:polars"]` looked like a guard against calling deprecated polars APIs and was inert: the module field is compared against the frame the warning is attributed to, and polars sets `stacklevel` to point at the calling code, so `:polars` never matches. Verified with a probe — a deprecated call passed cleanly under it. The filter is now unqualified, and the suite passes under it.

### Changed

- **Replicate-weight designs are a tagged union of four types, and `svy.RepWeights` is a function ([#131](https://github.com/samplics-org/svy/pull/131)).** They were a single struct carrying an estimation-method enum plus every method's parameters. They are now one type per method — `BootstrapWgts`, `JackknifeWgts`, `BrrWgts`, `SdrWgts` — each carrying exactly the parameters its algorithm has. A bootstrap cannot hold a Fay coefficient, because there is no field for one.

  `svy.RepWeights(method=..., ...)` keeps working and returns the variant for the name, so call sites are unaffected. **But it is a factory function now, not a class**, which breaks two things it used to support:

  ```python
  isinstance(x, svy.RepWeights)  # TypeError: isinstance() arg 2 must be a type
  x: svy.RepWeights  # no longer a valid annotation
  ```

  Use `svy.RepWgts`, the union of the four variants, for both. Code that knows the method at authoring time can construct the variant directly, which is the typed path: `BootstrapWgts(prefix="bsw", n_reps=1000, kind="poisson")`.

- **`rscales` is now `scale` (user-supplied) or `rep_coefs` (svy-derived).** The single field held both, which made "the user asserted this" indistinguishable from "svy computed this". They split on who supplied the values — the one axis that is verifiable, since a user declaring stratified JKn supplies the *standard* coefficient rather than a custom one. `scale` is what you pass; `rep_coefs` is filled by `create_jk_wgts` and by the JKn derivation, and is shown as `(derived)` in the design output.

  This renames a parameter on two released surfaces: `svy.RepWeights(rscales=...)` and `Design.update_rep_weights(rscales=...)`. Both now take `scale=` (or `rep_coefs=`), and `scale` additionally accepts a scalar.

- **A parameter that belongs to another method is refused, even at its neutral value.** `RepWeights(method="bootstrap", fay_coef=0.0)` was accepted as a stored no-op when every method shared one flat signature. It now raises, naming the variant that owns the parameter. Callers that know the method should not be sending it; nothing in `svy` does any more.

- **The `method` label is display-only, and now genuinely is.** Its docstring said nothing read it to choose a code path while eight sites did — seven in `weighting/` rebuilt a design by round-tripping the type through its own tag and hand-listing every field that had to survive, which is how `kind`, `scale` and `padding` could vanish across a poststratification. Copies now go through `msgspec.structs.replace`, which preserves the type and drops nothing.

- **Non-default variance coefficients are visible.** `scale` and `rep_coefs` did not appear in `repr` or `print(design)` at all. A non-standard coefficient is what a reviewer or replicator most needs to see and is set rarely, so rare-and-silent was the wrong combination. A uniform vector prints as the scalar it is.

- **`Design.update_rep_weights` is a third the size, with the same behaviour.** It resolved nine sentinel parameters by hand and rebuilt the variant from a method name, because seven internal callers needed exactly that. They now use `msgspec.structs.replace`, so it keeps only the two jobs `replace` cannot do — changing the method, and creating weights where there are none. Unchanged for callers: the same signature, the same first-time error, and a variant-specific field still carries only within the same method.

- **`import_labels_from_svyio_meta` now requires the frame** the metadata describes as its third argument. Resolving a measurement type depends on how well the value labels cover the observed values, which cannot be judged without the data. It is required rather than optional on purpose: an omitted frame would silently fall back to the very behavior this release fixes. The function is internal (`svy.engine.io`, not exported from the top-level `svy` namespace) and had a single production call site.

### Removed

- **BREAKING: `Sample.weighting.create_variance_strata`.** Undocumented — no mention in any changelog, README or guide — never called by svy itself, and reachable in practice only through a hint inside `create_brr_wgts`'s error telling you to call it. It was a mandatory pre-step svy made you perform by hand and then punished by clobbering `Design.stratum`. The pairing algorithm survives as a private helper with its edge cases intact (odd PSU counts, tuple strata, ordering, reproducible shuffling); its `order_by`, `shuffle` and `into` controls moved onto `create_brr_wgts` and `create_jk_wgts`, where they are discoverable. `into=` is now `stratum_name=`.

  ```python
  # before                                    # after
  s = s.weighting.create_variance_strata(     s = s.weighting.create_jk_wgts(
      method="jk2")                               paired=True)
  s = s.weighting.create_jk_wgts(paired=True)
  ```

- **`svy.core.design.make_rep_weights`.** A strictly weaker duplicate of `svy.RepWeights` — same job, but only four of the parameters, so it silently dropped `scale`, `rep_coefs` and `kind`. It was never exported from `svy` or `svy.core`, so it was reachable only as `from svy.core.design import make_rep_weights`, and had no callers in the package. Use `svy.RepWeights(method=..., prefix=..., n_reps=...)`, which takes the same three positionally.

## [0.24.1] — 2026-08-11

### Fixed

- **Value labels survive being written.** Reading back what `apply_labels` had just stored raised `AttributeError: 'int' object has no attribute 'code'` ([#127](https://github.com/samplics-org/svy/pull/127)):

  ```python
  s.wrangling.apply_labels(categories={"q1": {1: "Yes", 2: "No"}}).labels
  ```

  `VariableMeta.clone` copied through `msgspec.structs.replace`, which does not run `__post_init__` before msgspec 0.21 — and the floor was `>=0.19.0`. `__post_init__` is the one place that turns the authoring dict `{1: "Yes"}` into the `ValueLabel` pairs the field is declared to hold, so on a resolved 0.20 the dict was stored verbatim and the failure surfaced at the next read rather than at the write. Since `apply_labels` reaches `clone` through `set_value_labels`, the whole documented path for labelling a variable was affected on that msgspec.

  Cloning now goes through the constructor, which normalizes and re-checks the invariants by definition, on any msgspec. The floor moved to 0.21 as well (see below) — two fixes for one defect, deliberately: the pin closes it for `replace` everywhere in the codebase, and the constructor closes it here regardless of what the pin later becomes. Applied to `VariableMeta`, `Label` and `CategoryScheme` — the three structs that normalize in `__post_init__`.

### Changed

- **msgspec floor raised to 0.21.** `msgspec>=0.19.0` became `msgspec>=0.21.0` ([#127](https://github.com/samplics-org/svy/pull/127)).

  0.21 is the first release where `structs.replace` runs `__post_init__`; 0.19 and 0.20 skip it, verified directly against each. Any struct that normalizes or validates in `__post_init__` is therefore only as sound as the resolved msgspec, and svy has several — the value-label defect above is what that looks like in practice, and it reached users because a lockfile resolving 0.21 hid it from the test suite while a docs environment resolving 0.20 published the traceback.

  Nothing in svy needs a 0.20 or 0.19 runtime, and 0.21.1 was already what every lockfile here resolved, so this only rules out an installation that was never tested.

## [0.24.0] — 2026-08-10

### Added

- **`corr` and `cov`: design-based correlation and covariance** ([#124](https://github.com/samplics-org/svy/pull/124)). Both are available on `sample.estimation` with Taylor and replication variance, `by=`, `where=`, domains and `deff`.

  Neither statistic has a direction, so neither takes `y`/`x`. A call names a set of columns through one symmetric `cols` argument, and every requested pair is returned as its own row:

  ```python
  sample.estimation.corr(("income", "age"))  # one pair
  sample.estimation.corr(["income", "age", "educ"])  # every unique pair
  sample.estimation.corr([("income", "age"), ("income", "educ")])  # exactly these
  ```

  The three spellings are disambiguated by element type and agree wherever they overlap, so a two-element list and a two-element tuple mean the same thing. A flat list yields off-diagonal pairs only — for covariance as much as correlation — so a variance is requested explicitly as `cov(("a", "a"))`.

  `kind=` selects the coefficient (`"pearson"` today) while `method=` remains the variance estimator. Since pandas spells the coefficient `method=`, that mix-up is caught by name and redirected; a recognised but unimplemented coefficient reports that it is *not supported yet* rather than *invalid*.

  Correlation is bounded, so its interval is built on Fisher's z scale and transformed back — the same move `prop` makes with a logit, and for the same reason: a symmetric Wald interval can otherwise report bounds outside [-1, 1]. `ci_method="wald"` opts out. Covariance is unbounded and takes Wald.

  Validated against R survey 4.5: covariance and its SE against `svyvar`, correlation and its SE against `svycontrast`'s own delta method over the moment means — R has no correlation SE of its own, so that agreement is an independent check of the linearization rather than a restatement of it — plus stratified and JK1 replicate fixtures. Adds `PopParam.CORR` and `PopParam.COV`.

### Changed

- **BREAKING: `deff` now names the SRS reference instead of taking a boolean.** `deff=True` and `deff=False` are rejected with a structured `MethodError` that names the replacement; the argument takes `"wor"`, `"wr"` or `None`.

  | before | now |
  | --- | --- |
  | `deff=True` | `deff="wor"` — without replacement, Kish's design effect. Same numbers as before. |
  | `deff=False` | omit the argument, or `deff=None` |
  | — | `deff="wr"` — with replacement, the square of Kish's "deft" |

  A boolean never said *which* reference it meant. Accepting it silently would leave two spellings for one thing indefinitely, and ignoring it would be worse: `Literal` is not enforced at runtime, so a string-only implementation would read `deff=True` as "off" and quietly stop reporting a design effect the caller asked for. Rejecting it loudly is the only option that cannot mislead. `"replace"` is accepted as an alias for `"wr"`, since that is R's spelling.

  The reference describes the *denominator* — what the design variance is compared against — and says nothing about how the sample was drawn; `deff="wr"` is not a claim of with-replacement sampling. The two differ by exactly the finite-population correction `1 - n/N`, so they agree closely at small sampling fractions and diverge sharply otherwise: at f = 0.8, an evaluation-study shape, they differ five-fold (5.027 against 1.005, both matching R).

  `"wor"` infers `N` from the sum of the weights, so it is meaningful only while those weights remain reciprocals of selection probabilities. After `normalize`, or to a lesser degree raking or calibration, that sum is no longer a population count and the design effect is silently wrong — svy cannot detect this in general, since weights normalized to twice the sample size pass every check and yield a plausible wrong answer. `"wr"` has no `N` in it and is unaffected. The one provable case now raises rather than returning a column of NaN: when the weights sum to no more than the sample size, the correction is zero or negative, which means either rescaled weights or a census with no sampling variance to compare against.

  The reference is recorded on the result. It appears in the printed header beside the variance method — `Estimate: MEAN (TAYLOR, deff=wr)` — is available as `Estimate.deff_ref`, and round-trips through serialization as an optional `deff_ref` field. `to_polars()` is deliberately unchanged: that frame carries no method, param or design either, and a deff column there was already provenance-free.


- **Error codes default per class.** `SingletonError` and `SvyWarningsError` fell back to the base `SvyError` code when raised without an explicit one, so two distinct failures could surface under the same identifier. Each now carries its own default ([#123](https://github.com/samplics-org/svy/pull/123)).

- **`svy.serialize` raises svy's structured errors instead of bare built-ins.** The serialize module was the last public surface still raising `TypeError`/`ValueError` where the rest of the library uses the `SvyError` hierarchy — structured errors with a stable `code`, `expected`/`got` context, and a hint. The new `SerializationError` (exported as `svy.SerializationError`) covers the serialize-specific failures, and the unfitted-model case now reuses the same `ModelError` that `GLM.predict()` already raises:

  | call | before | now | code |
  | --- | --- | --- | --- |
  | `serialize(<unsupported type>)` | `TypeError` | `SerializationError` | `UNSUPPORTED_RESULT_TYPE` |
  | `serialize(<unfitted GLM>)` | `ValueError` | `ModelError` | `MODEL_NOT_FITTED` |
  | `from_json(<no "kind">)` | `ValueError` | `SerializationError` | `PAYLOAD_MISSING_KIND` |
  | `from_json(<unknown "kind">)` | `ValueError` | `SerializationError` | `PAYLOAD_UNKNOWN_KIND` |

  **Breaking** for callers that catch the old built-ins: `SvyError` subclasses `Exception`, not `TypeError`/`ValueError`. Catch `SerializationError`/`ModelError` (or `svy.SvyError` to cover every svy failure) instead, or match on the `code` field, which is the stable contract.

## [0.23.0] — 2026-08-05

### Added

- **`sample.estimation.quantile()` — design-based quantiles with standard errors** ([#112](https://github.com/samplics-org/svy/issues/112)). Previously only the median carried a standard error; every other quantile was available as a point estimate through `describe(percentiles=)`, with no variance. `quantile()` estimates any set of probabilities under Taylor linearization or replicate weights, with `by=` domains and `where=` filters:

  ```python
  sample.estimation.quantile("income")  # quartiles, the default
  sample.estimation.quantile("income", p=0.9)  # a single Estimate
  sample.estimation.quantile("income", p=(0.1, 0.5, 0.9), by="region")
  ```

  Standard errors follow Woodruff (1952), the construction behind R's `svyquantile`: the design-based variance of the estimated proportion `P(Y <= q)` is taken on the probability scale, and the interval comes from inverting the weighted CDF at `p ± t·se_p`. The reported `se` is the back-solved half-width.

  `p` follows the same rule as `y`: a scalar returns one `Estimate`, a sequence returns one per probability. `median()` is unchanged and remains the `p = 0.5` case reported as `PopParam.MEDIAN`.

- **`EstimateList`** — the `list` subclass now returned wherever a call estimates several things at once (`mean(["a", "b"])`, `quantile(y, p=(...))`). Printing a bare list previously showed object reprs (`[<svy.estimation.estimate.Estimate object at 0x…>, …]`); an `EstimateList` renders its members as one table and adds `to_polars()`. It *is* a `list`, so indexing, iteration, unpacking, and `isinstance(result, list)` are unaffected.

  Serializing a multi-estimate result also works for the first time — `serialize()` dispatches on exact type and previously raised `TypeError: No serializer registered for list`. The new `estimate_list` kind wraps the members, each serialized exactly as a standalone `Estimate`.

### Fixed

- **Quantile and median confidence limits now invert the CDF with the rule that located the point estimate.** The Woodruff interval endpoints were always interpolated linearly, regardless of `q_method`. R's `oldsvyquantile` hands one `method`/`f` pair to both its point `approxfun` and its endpoint `approx`; interpolating linearly while estimating with, say, `"higher"` pulls both endpoints inward and **understates** the standard error. The error grows where consecutive order statistics are far apart: on a 2000-row stratified design it was 2.0% at the median and **10.3% at `p = 0.99`**, always in the anti-conservative direction. Estimates, standard errors and both confidence limits now agree with R to machine precision at every probability tested from 0.01 to 0.99, including domains.

  This changes `median()` standard errors and confidence limits. Point estimates are unaffected.

- **The Woodruff linearization is centered on its own weighted mean**, matching how R computes the variance (`svymean(U, design)`). Only the `linear`, `middle` and `nearest` tie rules moved — up to 4e-4 relative on the confidence limits — because the `higher`/`lower` inversion snaps to an order statistic and absorbed the difference. `median()` and default-`q_method` results are unchanged by this one. See [`svy-rs`](../svy-rs/CHANGELOG.md).

## [0.22.1] — 2026-08-04

### Changed

- **Taylor estimation uses the cores it is given.** On a 10-core machine at 1M rows a single-variable mean used 1.15 cores and an 8-variable batched mean reached 1.8 of a possible 8. None of it was a rayon width problem — three pieces of redundant *serial* work sat around the fan-out, and removing them is what freed the parallelism:

  - `sample.estimation` returned a **new `Estimation` on every attribute access**, so the `_data_version`-keyed caches it carries — the factorized design arrays and prepared design info — were discarded before they could ever be reused, and every `sample.estimation.mean(...)` re-derived the whole design. The accessor is now retained per `Sample`. Derived samples are handled by an identity check: `_replace_data` forks with `copy.copy`, which carries the cached accessor over verbatim, and without the check a fork would answer with an `Estimation` still bound to its parent's data.
  - The reporting metadata on each `Estimate` (unique stratum labels, PSU count) was computed with `np.unique` over the **full-length** design arrays *per estimate*. A batched call produces one `Estimate` per variable, so an 8-variable mean did 16 full-length passes — **63% of that call's wall time** at 1M rows, all serial. These are properties of the design, not of the variable, so they are memoised on the design cache and invalidate with it.
  - The Rust kernels stopped indexing the design twice per estimate and now overlap their independent halves — see [`svy-rs`](../svy-rs/CHANGELOG.md).

  Measured on a 10-core M1 Max at 1M rows, 50 strata, 2000 PSUs:

  | case | before | after | speedup | cores used |
  | --- | ---: | ---: | ---: | --- |
  | mean, 1 variable | 70.9 ms | 22.4 ms | 3.2× | 1.15 → 1.60 |
  | total, 1 variable | 83.8 ms | 27.4 ms | 3.1× | 1.12 → 1.86 |
  | mean, 8 batched | 163.2 ms | 38.6 ms | 4.2× | 1.78 → 3.47 |
  | mean by group | 144.4 ms | 131.9 ms | 1.1× | 3.45 → 3.46 |

  Thread scaling from 1 to 10 threads went from 1.11× to 1.54× for a single variable and 1.58× to 3.03× for the batched call. A single estimate overlaps two halves rather than fanning out, so its ceiling is ~2× by construction.

  **Estimates, standard errors and degrees of freedom are unchanged** — bit-for-bit, and identical at 1, 2 and 10 threads.

  One trade-off worth knowing: retaining the accessor means its cached design arrays (~31 B/row) stay alive as long as the `Sample` rather than being freed between calls. **Peak memory is unchanged** — those arrays were rebuilt on every call before, so the high-water mark was always there (2433.8 MB before vs 2434.5 MB after, over six calls at 10M rows). What is new is that a long-lived process holding many large `Sample` objects idle now holds their design caches too.

### Fixed

- **Replication variance no longer costs O(B²) in the replicate count B.** The replicate kernels themselves were never at fault — they already do a single O(n·B) pass — but two sites in the Python prep layer tested column membership once per replicate weight column: `prepare_data` with `[c for c in rep_weight_cols if c in df.columns]`, and `Estimation._ensure_float64` with `c in data.columns and data[c].dtype != ...`. `df.columns` is a property that rebuilds the entire column-name list across the FFI boundary on every access, so B lookups cost O(B²) Python-string constructions; `_ensure_float64` also materialised a Series per column. A cProfile run at n=25,000 / B=800 put `PyDataFrame.columns` at 57% of total runtime, called ~2·B times per estimate.

  With total work n·B held constant at 20M cells — an identical 160 MB replicate weight matrix in every case — the sweep spanned 36× across cases doing identical arithmetic. Column names are now snapshotted into a set once, and dtypes read from a single `data.schema` snapshot that answers both existence and dtype:

  | n | B | before | after | speedup |
  | ---: | ---: | ---: | ---: | ---: |
  | 200,000 | 100 | 0.0067 s | 0.0059 s | 1.1× |
  | 50,000 | 400 | 0.0219 s | 0.0077 s | 2.8× |
  | 25,000 | 800 | 0.0704 s | 0.0116 s | 6.1× |
  | 12,500 | 1600 | 0.2442 s | 0.0201 s | 12.1× |

  Sweep spread drops from 36.2× to 3.4×. This matters most for bootstrap designs at B=1000+; it is negligible for BRR (32–64) and SDR/ACS (80). **Results are numerically inert** — mean, total, ratio, prop and mean-by-domain are bit-for-bit identical to the previous build.

## [0.22.0] — 2026-08-02

**svy labels values so results print nicely. That is the whole job.** Everything that made
a label list *shareable* — concepts across locales, hierarchies, the semantics of why an
answer is absent — moves to **svy-spec**, where a questionnaire gives it meaning. A
catalogue without one is machinery with no job.

If you set labels by hand, read them from a `.sav`/`.dta`, or print them on estimates,
nothing you do changes. If you used missing-value definitions, see **Removed**.

> **0.21.1 was never published.** It was numbered and its notes written on 2026-07-27,
> then further work landed before a tag was cut. Its changes ship here, and are kept
> below under their own headings so nothing is lost — but no `svy==0.21.1` exists to
> install, which is why there is no section for it.

### Added

- **`MetadataStore.update(other, *, overwrite=False)`** — merge one store into another, field by field.

  Metadata for a variable arrives from several places that each know a different part of it: measurement types inferred from the data, missing-value codes declared by the analyst, question wording carried by an instrument spec. The only way to combine two stores was `set`, which replaces a whole `VariableMeta` — so applying a spec silently cleared missing codes, because a questionnaire has no concept of them and its record carries `missing=None`. That loss is invisible until an export drops the declarations.

  `update` merges per field, which means a source can only ever *add* what it knows and can never clear what it has no opinion about. `overwrite=False` (the default) fills only gaps, keeping labels you have already chosen; `overwrite=True` lets `other` win where both are set — for a spec whose question wording should be definitive. A field `other` has not set is left alone in either mode, which is the property that makes the merge safe.

  ```python
  store.update(other)  # fill gaps only
  store.update(other, overwrite=True)  # `other` wins on conflicts
  ```

### Changed

- **`VariableMeta.value_labels`, `ResolvedLabels.value_labels` and `Label.categories` hold
  `(code, label)` pairs**, with a mapping accepted when constructing and a dict view for
  lookup — `.labels`, `.labels`, `.label_map`. JSON object keys are always strings, so a
  `dict[Category, str]` wrote `{101: "Banjul"}` and read it back with a *string* key,
  silently, after which every join against an integer-coded column missed.

  `Label.categories` also dropped `_MissingType` from its union: msgspec refuses to decode
  any union containing a custom type, so the struct raised regardless — and nothing ever
  set the field to the sentinel, since `None` already meant "no value labels".

- **`CategoryScheme` holds one entry per code**, `SchemeEntry(code, label)`, replacing the
  `mapping` / `missing` / `missing_kinds` collections keyed by code. Three of those were
  `Category`-keyed dicts or sets that survived only through a hand-written encoder; every
  field is JSON-native now, so **the bespoke encoder is gone** — `to_bytes` is a single
  `msgspec.json.encode` — and a scheme keeps its code types by any route.

### Removed

- **`MissingDef`, and every API keyed on it**: `VariableMeta.missing`, `.na_as_level`,
  `.has_missing`, `.with_missing`; `ResolvedLabels.missing_codes`, `.is_missing`,
  `.non_missing_labels`; `MetadataStore.set_missing`, `.set_na_as_level`; the same two on
  `Sample`; the `has_missing` columns in `summary()` and `coverage()`. `svy.metadata` no
  longer exports `MissingDef` or `MissingKind` (the enum stays in `svy.core.enumerations`).

  **A 99 labelled "Refusal" is the integer 99 with the label "Refusal".** svy reads it,
  prints it, and forms no opinion. Absence is a polars null, which needs no metadata.

  The evidence for removing rather than slimming: **import never populated it.** svy-io
  surfaces `MissingRule` and `TaggedNA`, and svy's importer reads variable labels and value
  labels only — so the field's only source was a hand-set value or svy-spec's bridge, and
  its only consumer was writing it back out. Nothing ever acted on it: a declared code did
  not change an estimate then, and does not now.

  ```python
  # before
  store.set_missing("age", dont_know=[98], refused=[99])
  # after — the code is a value, and a value needs a label
  store.set_value_labels("age", {98: "Don't know", 99: "Refused"})
  ```

  To declare user-missing in an exported `.sav`, pass it at the boundary that has the
  concept: `svy_io.write_sav(..., user_missing=[...])`.

- **`locale`, everywhere.** `CategoryScheme.locale`, `SchemeRef.locale`,
  `LabellingCatalog(locale=)`/`.locale`/`.set_locale`, the `locale=` argument on `pick`,
  `list`, `add_scheme`, `make_scheme`, `MetadataStore(default_locale=)`,
  `MetadataStore.set_scheme`, and `Sample.use_scheme`.

  svy does not translate. All `locale` did was choose between two schemes registered under
  one concept — and two concept names do that with no matching algorithm. **A label is a
  string:** write `"Femme"` and svy prints `"Femme"`. svy holds one set of strings;
  choosing which set is svy-spec's job.

  ```python
  catalog.add_scheme(concept="sex_en", mapping={1: "Male", 2: "Female"})
  catalog.add_scheme(concept="sex_fr", mapping={1: "Homme", 2: "Femme"})
  ```

- **`CategoryScheme.id`** — it only ever meant `concept:locale`. The catalogue is keyed by
  concept now, one concept holds one scheme, and `pick()` is a lookup. `get`, `remove` and
  `to_label` take a concept where they took a scheme id.

- **`SchemeEntry.parent`, `.missing`, `.is_missing`**, and the lookups over them:
  `parent_of`, `children_of`, `codes_of_kind`, `kind_of`, `substantive`, `missing_codes`.
  A scheme is a code→label map. svy has no cascading selects, and why an answer is absent
  is a questionnaire fact.

- **`CategoryScheme.ordered`.** Order lives in the codes; "is this ordinal" is
  `VariableMeta.mtype`.

- **`to_label_by_concept`**, folded into `to_label` now that concept is the key.

- **171 lines with no caller anywhere** in the monorepo, in svy-spec, or in any test:
  `is_missing_value`, `recode_for_analysis`, `display_text`, `polars_mask`,
  `polars_to_analysis`, `polars_to_display` (none exported), `SchemeCatalogView`, and the
  no-op seams `validate_scheme_missing`, `normalize_scheme_missing`,
  `missing_codes_by_kind`. `labels.py` no longer imports polars.

- **`svy.questionnaire`, `MetadataStore.import_from_questionnaire`, and the `Sample(questionnaire=)` parameter.** Describing an instrument is a different job from analysing the data it produced, and svy had come to own a small piece of it: a flat question model with no notion of rosters, ordered scales, or analysis units. That work now lives in **svy-spec**, which inverts the dependency — svy no longer needs to know what a questionnaire is.

  This is a removal without a deprecation cycle, which the version number alone does not convey. `Questionnaire` was exported from `svy.questionnaire`, but never from the top-level `svy` namespace, never documented, and never used anywhere in svy beyond the one `Sample(questionnaire=)` hook — which only forwarded to `import_from_questionnaire`. A patch bump reflects a path with no known consumer; if you were importing it, pin `svy==0.21.0` and migrate at your convenience.

  To attach instrument metadata, resolve a spec, project it, and merge it in:

  ```python
  from svy_spec.bridge import to_metadata_store
  from svy_spec.resolve import resolve

  sample = svy.Sample(data, design, catalog=catalog)
  sample.meta.update(to_metadata_store(resolve(spec), catalog=catalog), overwrite=True)
  ```

  Use `update` rather than a loop over `set`: it merges per field, so a field the spec does not model — missing codes you declared, notes you added — is never cleared by applying it.

  Pass `overwrite=True` when the spec is the authority, which it is here. `Sample.__init__` runs `infer_from_dataframe`, which sets `mtype` by guessing from each column's storage type; under the default fill-only merge that guess wins and the spec's declared level never lands, so an ordered single-select stays *Numerical Discrete* instead of becoming *Categorical Ordinal*. Apply the spec first, then any adjustments of your own.

  `MetadataSource.QUESTIONNAIRE` stays — it is what the bridge sets, and it remains the right provenance for a field-collected variable.

### Fixed

- **The SPSS and SAS writers could not run at all.** `_write_spss` called
  `svy_io.write_spss` and `_write_sas` called `svy_io.write_sas`; neither name has ever
  existed. Both calls carried `# type: ignore[attr-defined]` — the type checker had said
  so and been silenced.

  The real API is `write_sav(df, path, *, var_labels, value_labels, user_missing, ...)`,
  taking labels as separate arguments rather than one `metadata` dict.

  SAS is more than a rename: ReadStat writes **SAS Transport (XPT) only** — there is no
  `sas7bdat` writer — and XPT carries no variable or value labels. `_write_sas` now writes
  XPT and **warns** that the labels did not travel, pointing at `write_spss` or
  `write_stata`. `format=` and `encoding=` are reported as ignored, and `_write_spss` loses
  its `encoding` parameter, which `write_sav` does not take.

  It survived because the only test used a stub that **defined `write_spss` and
  `write_sas` itself**. A stub that invents the interface it stands in for cannot catch a
  call to a function that is not there.

- **A labelled `Table.crosstab()` returned `None` for every estimate.** The frame's rows
  were replaced with labels while the skeleton they are joined against stayed as codes.

- **A value label did not apply when the code and the value disagreed in type.** SPSS
  stores value-label keys as strings, so a `.sav` read back gives `{"1": "Yes"}` against a
  `Float64` column, and `ResolvedLabels.display` returned the bare number. `display` now
  bridges both directions. `display_series` was never affected.

- **`ttest_to_markdown()` raised `NameError`** on any call — it referenced a
  `_stats_summary_line` that does not exist. The docstring promised a summary line the code
  never had; both are gone.

- **`SingletonResult.config` named a class that does not exist**
  (`_SingletonHandlingConfig` for `SingletonHandlingConfig`). Latent only because
  `from __future__ import annotations` left it unresolved; it would have broken on
  `get_type_hints` or a typed decode.

- **Two tests shared a name**, so the second replaced the first and one never ran. Three
  further tests had no assertions at all.

- **`ruff check` passes on `packages/svy/{src,tests}`** for the first time.

## [0.21.0] — 2026-07-24

Requires [`svy-rs`](../svy-rs/CHANGELOG.md) 0.12.0, which carries the two variance-estimation fixes below; [`svy-io`](../svy-io/CHANGELOG.md) 0.2.0 is unchanged. Grouped confidence intervals and domain design effects change in this release — point estimates and standard errors do not.

### Fixed

- **`by=` groups now use their own degrees of freedom.** A by-group is a domain, so its df must be counted on the PSUs and strata that group covers. It was instead given the df of the surrounding analysis — the full design with no filter, or the `where=` mask with one — so the same subpopulation got a different interval depending on whether it was reached through `by=` or `where=`. Confidence intervals for grouped means, totals, ratios, proportions and medians were consistently **too narrow**; the effect is negligible for groups spanning most of the sample and large for small ones (22% on a 10-record domain with 6 df rather than 56). `est`, `se`, `cv` are unaffected. Verified against R `survey` 4.5 `degf(subset(design, ...))`.
- **Design effects no longer count zero-weight rows.** Under `drop_nulls`, rows with a missing response are kept and zero-weighted rather than dropped; they were still counted in the domain SRS variance's `n`, inflating `deff` for any group containing them (~1–2% on the synthetic fixtures). Only `deff` is affected.

### Removed

- **`Estimate.degrees_freedom`.** Degrees of freedom are a per-row property — a domain or by-group is counted on its own active PSUs and strata, so grouped results legitimately carry a different df per cell. The scalar could not represent that: it was `min()` across rows, so a grouped estimate reported its *smallest* group, and for a by-group inside a domain that meant a headline df of 0. Use `ParamEst.df` (also a `df` column in `to_polars()`) for the per-row value, and `n_psus - n_strata` for the full-design df, which stays at design level under a domain filter.
- **`EstimateData.degrees_freedom`** leaves the serialized payload; `SCHEMA_VERSION` moves to `svy-result/0.2`. Strictly a field removal warrants a major bump under the policy in `serialize/DESIGN.md`; 0.2 was chosen deliberately because no known consumer binds to the field, and the reasoning is recorded there.

### Added

- **`ParamEst.df`** — the design df backing each row's t-quantile, carried through `to_polars()` and the serialized payload. It is deliberately not shown in the printed table: it is constant for most results, so a column would repeat one number down the page and widen every table.

## [0.20.1] — 2026-07-23

Patch release on top of 0.20.0; [`svy-rs`](../svy-rs/CHANGELOG.md) (0.11.0) and [`svy-io`](../svy-io/CHANGELOG.md) (0.2.0) are unchanged.

### Fixed

- **`tabulate` percent and `count_total` cells used an un-centered variance.** A cell percentage is a ratio of two estimated totals, so its variance needs the centered (Hájek) linearization. Because the internal totals flag was inferred from `sum(weights) != 1`, scaling weights to sum to 100 (`units="percent"`) or to a caller-supplied `count_total` routed the standard error through the un-centered total path, dropping the numerator/denominator covariance term. Cell SEs were inflated by a `p`-dependent amount (up to ~12% on high-proportion cells) and the confidence interval fell back to Wald, which could dip below zero. `units="proportion"`, `units="percent"`, and `count_total=N` are now the same estimator scaled by a constant and agree exactly; they match `estimation.prop` and R `survey`'s `svymean(~interaction(...))`. Bare `units="count"` is unchanged and still matches R's `svytotal`, and the Rao-Scott chi-square/F test was never affected.

## [0.20.0] — 2026-07-23

Builds on [`svy-rs`](../svy-rs/CHANGELOG.md) 0.11.0 and [`svy-io`](../svy-io/CHANGELOG.md) 0.2.0. This release lands the round 7–8 review: correctness fixes across estimation, regression, weighting, size/power, categorical, and the dataset downloader, several of which shift standard errors closer to R `survey` 4.5.

### Added

- **`RepWeights.rscales` — exact stratified-JKn variance.** `RepWeights` gains an optional `rscales` tuple (per-replicate variance coefficients, R's `scale`×`rscales` combined); `create_jk_wgts` fills it from the design's strata and estimation threads it to the Rust kernels. svy-generated JKn weights now reproduce R's `as.svrepdesign(type="JKn")` mean/total SEs and `mse=TRUE` centering to 13+ digits (df = degf). Absent `rscales`, each method keeps its global default, so user-supplied replicate weights behave exactly as before unless the file's documented `rscales` are provided.

### Fixed

- **`drop_nulls` zeroes weights instead of dropping rows** (R `na.rm=TRUE` / `subset()` semantics). `prepare_data` physically removed any row with a missing analysis value before the domain machinery ran; under standard skip patterns (`y` null outside the domain) this deleted whole PSUs and strata, understating domain SEs — 15% on the reference dataset — and corrupting df. Missing analysis values now keep their rows with main and replicate weights zeroed. Verified against R `survey` 4.5 to 13+ digits; **the R-calibrated ttest and ratio fixtures were regenerated with these semantics** (the old expectations matched R only on physically-filtered complete-case data).
- **Float-typed stratum/PSU columns are accepted.** Numeric design codes from CSVs (e.g. MEPS `VARSTR`/`VARPSU`) frequently arrive as `Float64`; the factorized-design cache cast them straight to `Categorical`, which polars forbids for floats, crashing estimation with "conversion from f64 to cat failed". Non-string, non-integer dtypes now route through `Utf8` first (float- and int-coded designs produce identical results).
- **SSU-level FPC is grouped by `(stratum, PSU)`, not PSU alone.** PSU labels are commonly reused across strata, so `build_fpc_ssu_column` merged distinct PSUs — valid designs raised `FPC_NOT_CONSTANT`, and matching `M_hi` values pooled SSU counts across strata, understating the two-stage SSU FPC.
- **`method=None` auto-detects** as documented — replication when the only variance information is replicate weights (no strata/PSU), Taylor otherwise. Previously `None` always meant Taylor, silently giving replication-only designs an SRS-like variance.
- **Core polish and API consistency (review round 7).** Replicate-weight prefix matching is strict `^prefix\d+$` (a loose `startswith` absorbed columns like `repwt_flag`; a count/`n_reps` mismatch is a typed `DimensionError`); `set_data`/`update_data`/`set_design`/`update_design` rebuild internal concat columns and re-run singleton detection + design validation instead of leaving stale state; `describe()` reports weighted std/var/quantiles (aweight convention) and computes categorical proportions over all levels; `SingletonHandling` enum values are accepted by `singleton.handle()`; `PopSize(psu=..., ssu=None)` is accepted for PSU-only FPC; `polars_mask()` is null-safe; the design-fields cache is bounded (512 entries); importing `svy` no longer replaces the host's `sys.excepthook` (Rich tracebacks install only on `SVY_RICH=1`). Deleted the unused content-based `Sample.__hash__` and the dead `_calculate_fpc`.
- **GLM design gaps (round 8).** Family-specific unit deviance (matching R `family$dev.resids`) and null deviance at the intercept-only fit; deviance/AIC follow R `survey` exactly (Lumley–Scott dAIC; `bic` is `None`); replicate-weight designs get true replicate variance instead of silently falling back to Taylor SEs; `design.pop_size` feeds per-stratum FPC into the sandwich; `Cat(ref=...)` with an absent reference level raises a typed error listing observed levels; Cat levels, the response, and the invalid-weight filter are evaluated on in-domain rows under `where=`, eliminating phantom all-zero dummies; covariate/`where`-column nulls keep-and-zero-weight (preserving PSUs in stratum centering). Validated against R `survey` 4.5 to ~1e-6 or better.
- **GLM margins rewritten on the fitted frame with delta-method SEs (round 8).** `margins` recomputed from raw sample data with ad-hoc SE formulas; it now averages over exactly the fitted rows (post null-drop, post weight filter, with the domain column), rebuilds interaction columns from counterfactual data, differentiates the full linear predictor for AME, and uses full delta-method SEs `g'V(β)g` over the design-based covariance (Stata `vce(delta)` convention). Validated against R `survey` + `marginaleffects`: points to ~1e-8, SEs to ~1e-4.
- **Weighting adjustment/calibration/trimming marshalling (round 8).** `adjust` raises a typed error on unmatched response statuses (was silently encoding them as respondents and inflating weights) and derives `respondents_only` from the encoded codes (case-insensitive); `adjust(trimming=..., update_design_wgts=False)` trims the freshly created adjusted weight instead of the caller's original; `calibrate(bounded=True)` raises `NotImplementedError` instead of being silently ignored; calibration targets are assembled as ordered per-term lists (fixing a "Design matrix label alignment mismatch" on shared numeric codes); the trim-calibrate cycle runs on arrays before writing (a strict non-convergence failure leaves data/design/replicates untouched) and honors `TrimConfig.by`/`min_cell_size`; `build_aux_matrix` raises on nulls in a continuous auxiliary instead of filling `0.0`.
- **Weighting typed errors and sorted control order** for the svy-rs 0.11.0 changes: `create_brr_wgts` pre-validates `n_reps` against the Hadamard order (`MethodError.invalid_range`); raking-bounds violations surface as `MethodError` at all four kernel call sites; `normalize()` orders control values by sorted group id, matching the kernel and `poststratify`.
- **Wrangling edge cases (round 8).** `categorize()` closes the outer bin edge (R `cut(include.lowest=TRUE)`) so boundary values no longer vanish from tabulations; `remove_columns(force=True)` cleans `design.pop_size`; a partial replicate-weight `rename_columns` raises instead of corrupting the `RepWeights` prefix; `mutate()` specs see same-call redefinitions (dependents no longer read stale values); `clean_names()` preserves internal concat columns; `filter_records()` counts and reports Kleene-null-dropped rows; `fill_null(strategy="mean")` casts integer columns to `Float64` for an exact mean; `cast(strict=True)` raises on lossy float-to-integer casts.
- **Size and power formulas (round 8).** `compare_means` is implemented (was a no-op stub returning `None`); non-inferiority sizing keeps `epsilon` signed (the old `|eps|` collapse under-sized NI designs ~5×); the one-mean two-sided clamp that produced astronomically wrong `n` is removed; one-sided power follows `sign(delta)`; pooled two-proportion variance and the optimal allocation ratio are un-inverted; the adjustment pipeline is reordered to `n0 → DEFF → FPC → nonresponse` so the FPC caps the deff-inflated size toward `pop_size`; parameter validation (p/moe/sigma/power/deff/resp_rate) raises typed `MethodError` instead of silently clipping.
- **`tabulate` count CIs use the design-df t** instead of the normal critical value; with few PSUs (df = 6) count CIs were ~20% too narrow, now matching Stata `svy: tabulate` and svy's own `estimation.total`.
- **`ranktest` with a custom `score_fn` honors `by=`** (each by-level is its own domain, returning one result per level) and **group labels reflect the levels actually tested** under `where=`/`by=` (estimates were always correct; only the reported labels were wrong).

### Security

- **Dataset downloader hardened against a hostile catalog.** Slugs from registry JSON flowed unvalidated into cache paths, glob patterns, and tempfile prefixes (a slug like `../../foo` wrote outside `~/.svy/datasets`); slugs are now allowlisted at the registry boundary and defensively in `path_for`/`clear`. Downloads without a catalog hash pin the first-seen sha256 (trust-on-first-use) and enforce it thereafter. Plain-http URLs and https→http redirect downgrades are rejected (localhost exempt for development). New error codes `DATASET_INVALID_SLUG` and `DATASET_INSECURE_URL`.

## [0.19.1] — 2026-07-21

### Added

- **Bundled offline example datasets.** `svy.datasets.load` / `catalog` / `describe` now take a `source=` argument — `"bundled"`, `"remote"`, or `"auto"` (default: remote if reachable, else bundled). A small, self-consistent synthetic survey — a sampling frame, its household census, and a two-stage sample drawn from that census (design weights sum to the census) — ships inside the wheel, so the docs and your own experiments run fully offline and reproducibly. `SVYLAB_OFFLINE=1` forces the bundled path.
- **`DatasetCatalog` type and richer `Dataset` metadata.** `catalog()` returns a `DatasetCatalog` that prints as a compact table and drills into any entry's full metadata with `.get(slug)` (also `.slugs`, `.to_polars()`). `Dataset` prints as a branded panel and gained a `notes` field documenting how a bundled subset was derived from its remote counterpart.

### Changed

- **All dataset failures route through the `DatasetError` taxonomy** with actionable messages and codes: `DATASET_NOT_BUNDLED` (lists the available bundled slugs), `DATASET_DOWNLOAD_FAILED`, and `BUNDLED_UNAVAILABLE`, alongside the existing not-found, catalog, and integrity errors.

### Fixed

- **`SvyError` panels render again.** The Rich panel path imported its renderers from a module that had since been renamed, so every error silently fell back to plain text; it now renders the branded panel. The panel also stays aligned in HTML/notebook output — the status marker is a width-1 glyph instead of a two-cell emoji — and the title, body, and metadata are spaced for readability.

## [0.19.0] — 2026-07-12

### Added

- **Batched multi-variable estimation.** `estimation.mean`, `total`, `ratio`, `prop`, and `median` now accept a list of columns and return a `list[Estimate]` (one per variable; `ratio` pairs numerator/denominator element-wise and broadcasts a scalar side). A single string still returns a single `Estimate`. For ungrouped Taylor estimation the list form shares one design build across variables and runs them in parallel — 4–13× faster than a manual loop at 1M rows depending on the estimator. `by=`, replication, `drop_nulls`, and the singleton scale double-pass transparently fall back to independent per-variable calls (identical results).
- **A variable may now appear in both `by=` and `where=`.** `where` is domain estimation (out-of-domain weights zeroed) and `by` groups on the original values — the two are orthogonal, so the previous guard forbidding overlap is removed. When a `where` predicate excludes an entire `by` level (e.g. a "don't know" code), that level is correctly absent from the results — matching R's `filter(...) %>% group_by(...)` — while every row still contributes to the shared design and degrees of freedom, so surviving groups' estimates, standard errors, and df are byte-identical. Covers Taylor and replication, all estimands, and multi-`by`.
- **Serialization for result objects.** New `svy.serialize` module provides stable, versioned serialization of every result type (estimates, t-tests, chi-square, tables, GLM fits/predictions, describe): `serialize(result)` returns a kind-tagged struct, `to_json` / `to_dict` export, and `from_json` round-trips. Payloads carry a `SCHEMA_VERSION` for forward compatibility.
- **Single-stage designs and explicit population sizes.** The design's `ssu` (second-stage unit) is now optional, so single-stage designs no longer need a placeholder. A `PopSize` type is exported for specifying finite-population sizes (FPC).

### Changed

- **Estimation now fails fast on unhandled singleton PSUs** instead of silently under-reporting the variance. Taylor estimation (`mean`, `total`, `prop`, `ratio`, `median`) raises `SingletonError` when a design has single-PSU strata and no handling strategy was chosen — matching R's `options(survey.lonely.psu = "fail")`. Pick a strategy explicitly with `sample.singleton.skip()` / `.certainty()` / `.center()` / `.scale()` / `.collapse()` / `.pool()`. Previously such strata were dropped from the variance with no error or warning.

### Fixed

- **Taylor standard errors are now bit-reproducible.** The stratified variance summed each stratum's PSUs in the iteration order of a randomized hash set, so a repeated estimate on identical data could differ in its last digits run-to-run (far below reporting precision, but not reproducible). PSUs are now summed in a canonical order, so `mean`/`total`/`ratio`/`prop`/`median` return identical standard errors across runs.
- **Stale design cache could return silently wrong results.** Estimation design caches were keyed on the identity of the data frame without holding a reference to it; after an in-place mutation freed and reallocated the frame, identity reuse could make a stale entry look current and serve design arrays for the old data. Caches are now keyed on a monotonic per-`Sample` data version bumped on every rebind, so every mutation, weighting, selection, and fork path invalidates correctly.
- **Replication-design crashes and related correctness fixes.** Clone, column keep/remove/rename, and singleton handling now work on replication designs (previously hit stale replicate-weight API usage and could crash). `Expr` now raises `TypeError` on boolean use (`and`/`or`/`not`/chained comparisons) so a malformed `where=` predicate fails loudly instead of silently filtering wrong, and derived samples deep-copy metadata/warnings/design so they no longer share mutable state with the original.

## [0.18.2] — 2026-05-20

First release tracked in this changelog. For the history prior to 0.18.2, see the [Git tags](https://github.com/samplics-org/svy/tags) and [GitHub Releases](https://github.com/samplics-org/svy/releases).

[Unreleased]: https://github.com/samplics-org/svy/compare/svy-v2026.3...HEAD
[2026.3]: https://github.com/samplics-org/svy/releases/tag/svy-v2026.3
[2026.2]: https://github.com/samplics-org/svy/releases/tag/svy-v2026.2
[2026.1.1]: https://github.com/samplics-org/svy/releases/tag/svy-v2026.1.1
[2026.1]: https://github.com/samplics-org/svy/releases/tag/svy-v2026.1
[2026.0]: https://github.com/samplics-org/svy/releases/tag/svy-v2026.0
[0.37.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.37.0
[0.36.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.36.0
[0.35.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.35.0
[0.34.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.34.0
[0.33.1]: https://github.com/samplics-org/svy/releases/tag/svy-v0.33.1
[0.33.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.33.0
[0.32.2]: https://github.com/samplics-org/svy/releases/tag/svy-v0.32.2
[0.32.1]: https://github.com/samplics-org/svy/releases/tag/svy-v0.32.1
[0.32.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.32.0
[0.31.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.31.0
[0.30.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.30.0
[0.29.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.29.0
[0.28.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.28.0
[0.27.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.27.0
[0.26.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.26.0
[0.25.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.25.0
[0.24.1]: https://github.com/samplics-org/svy/releases/tag/svy-v0.24.1
[0.24.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.24.0
[0.23.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.23.0
[0.22.1]: https://github.com/samplics-org/svy/releases/tag/svy-v0.22.1
[0.22.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.22.0
[0.21.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.21.0
[0.20.1]: https://github.com/samplics-org/svy/releases/tag/svy-v0.20.1
[0.20.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.20.0
[0.19.1]: https://github.com/samplics-org/svy/releases/tag/svy-v0.19.1
[0.19.0]: https://github.com/samplics-org/svy/releases/tag/svy-v0.19.0
[0.18.2]: https://github.com/samplics-org/svy/releases/tag/svy-v0.18.2
