# `sample.glm`: survey regression

If you have not read [SKILL.md](SKILL.md), read it first: it maps the namespaces
to files, shows how to get numbers out of results and states the rules.

The examples assume a polars DataFrame `data` with columns `region`,
`stratum`, `cluster`, `weight`, `sex`, `age`, `income`, `educ` and
`employed` (0/1). Replace them with the survey's own names.

```python
import polars as pl
import svy

sample = svy.Sample(data, svy.Design(stratum="stratum", psu="cluster", wgt="weight"))
```

## Methods

| Method | Purpose |
| ------ | ------- |
| `continuous(y, x=, family=, link=)` | continuous outcome: gaussian (default), gamma, inverse_gaussian |
| `binary(y, x=, link=)` | 0/1 outcome: binomial, logit link by default |
| `count(y, x=, family=, link=, theta=)` | count outcome: poisson (default), negative_binomial |
| `ordinal(y, x=, link=)` | ordered outcome, 3+ levels: cumulative logit (default), probit, cloglog, loglog, cauchit; experimental |
| `multinomial(y, x=, intercept=)` | unordered outcome, 3+ levels: baseline-category logit, base via `svy.Cat(y, ref=)`; experimental |
| `to_polars()` | coefficient table |
| `term_test(term)` | design-based F test of one (multi-level) term |
| `contrast(...)` | linear combinations of coefficients, with `svy.estd` |
| `margins(variables=)`, `margins(at=)` | average marginal effects, predictive margins |
| `predict(new_data)` | predictions with intervals |
| `keys()` | coefficient names for `contrast` |

## Fitting

```python
model = sample.glm.binary(
    y="employed",
    x=["age", svy.Cat("sex", ref="Male"), svy.Cat("educ", ref="None")],
)
print(model)
print(model.style(exponentiate=True))  # odds ratios
model.to_polars()  # term, estimate, std_err, conf_low, conf_high, statistic, p_value, df

linear = sample.glm.continuous(y="income", x=["age", svy.Cat("region")])
```

- Plain names are numeric predictors. Wrap categorical ones in
  `svy.Cat(column, ref=level)`; without `ref`, the first level is the
  reference.
- Pick the method by the outcome: `continuous()`, `binary()` or `count()`.
  `family=` picks within it; `link=` overrides the canonical link
  (`"logit"`, `"probit"`, `"log"`, ...). `glm.fit()` is deprecated.
- A binomial `y` is a 0/1 column; build it with `wrangling.mutate` first.
- `offset=` names an offset column (log exposure for Poisson rates).
- `where=` fits on a subpopulation with the full design. Rows with nulls in
  the model's columns are dropped (`drop_nulls=True` by default).
- Coefficients of a binomial or Poisson model are on the link scale;
  odds ratios are `exp(estimate)`.

## Ordered outcomes

`sample.glm.ordinal(svy.Ord("educ", levels=["None", "Primary", "Secondary",
"Tertiary"]), x=["age"])` fits `P(Y <= j) = F(cut_j - x'b)` and returns an
`OrdinalFit`: slopes in `coefs`, cut points (`"None|Primary"`, ...) in `cuts`,
`to_polars(component="coefs" | "cuts" | "stats")`. A numeric outcome needs no
`Ord`; a text one needs `levels=` for its order. svy's `loglog` is R
`svyolr(method="cloglog")`. `predict(new_data)` gives each level's probability (a
`level` column); `margins(..., outcome=)` works per level (an `outcome` column).
`parallel_test()` tests whether each slope is the same at every cut: one row per
term plus `_all_`, with the F and the design-adjusted `f_adj` (read that one).

## Unordered outcomes

`sample.glm.multinomial(svy.Cat("mode", ref="car"), x=["age"])` fits
`log P(Y = j) / P(Y = car) = x'b_j` and returns a `MultinomialFit`: `coefs`
maps each non-base level to its equation, `keys()` are `(level, term)`,
`term_test("age")` tests every equation, `style(exponentiate=True)` shows
relative-risk ratios. Inference uses the design df, as Stata `svy: mlogit`.
`predict(new_data)` and `margins(..., outcome=)` work per level, the base included,
as on an ordinal fit.

## After fitting

```python
model.term_test(svy.Cat("educ")).p_value
model.keys()
model.contrast(svy.estd("age") * 10)
model.margins(variables=["age"])
model.margins(at={"age": [25, 45, 65]})
new = pl.DataFrame({"age": [30, 50], "sex": ["Female", "Male"], "educ": ["Primary", "Tertiary"]})
model.predict(new)
```

If a coefficient shows separation, svy keeps the estimate, reports NaN
statistics and records a finding. Report it; do not drop the variable
silently.
