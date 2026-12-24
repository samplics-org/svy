# scripts/gen_r_imputed_reference.R
#
# Regenerate the R reference of tests/svy/imputation/test_imputed_estimates.py:
#   tests/svy/imputation/imputed_r_reference.json
#
# Each estimate runs on every imputation with survey and is combined by mitools::MIcombine, which
# gives the estimates and total variances. Its degrees of freedom are Rubin's (1987), not Barnard
# and Rubin's (1999), so they are not recorded.
#
# Run from packages/svy:  Rscript scripts/gen_r_imputed_reference.R
# Needs R with survey (4.5 when recorded), mitools and jsonlite.

suppressMessages({
  library(survey)
  library(mitools)
  library(jsonlite)
})
d <- read.csv("tests/test_data/plausible_values_24122026.csv")
taylor <- svydesign(ids = ~psu, strata = ~st, weights = ~w, data = d, nest = TRUE)
jackknife <- as.svrepdesign(taylor, type = "JKn")

runs <- function(design, f) {
  lapply(1:5, function(i) {
    design$variables$pv <- d[[paste0("pv", i)]]
    design$variables$hi <- d[[paste0("hi", i)]]
    f(design)
  })
}
combine <- function(fits) {
  r <- MIcombine(fits)
  list(est = unname(coef(r)), se = unname(sqrt(diag(as.matrix(vcov(r))))))
}
by_g <- MIcombine(runs(taylor, function(x) svyby(~pv, ~g, x, svymean, covmat = TRUE)))
v <- vcov(by_g)
m <- unname(coef(by_g))
ratio_gradient <- c(-m[2] / m[1]^2, 1 / m[1])

# svyquantile has no vcov method: its estimates and variances are handed over as they are.
coef.quantiles <- function(object, ...) object$est
vcov.quantiles <- function(object, ...) diag(object$se^2)
quantiles <- function(x) {
  q <- svyquantile(~pv, x, c(0.25, 0.5), qrule = "math", ci = TRUE)
  structure(list(est = coef(q), se = SE(q)), class = "quantiles")
}

reference <- list(
  mean = combine(runs(taylor, function(x) svymean(~pv, x))),
  mean_by_g = list(est = m, se = unname(sqrt(diag(v)))),
  mean_jackknife = combine(runs(jackknife, function(x) svymean(~pv, x))),
  total = combine(runs(taylor, function(x) svytotal(~pv, x))),
  prop = combine(runs(taylor, function(x) svymean(~factor(hi), x))),
  ratio = combine(runs(taylor, function(x) svyratio(~pv, ~x, x))),
  quantiles = combine(runs(taylor, quantiles)),
  mean_x_by_hi = combine(runs(taylor, function(x) svyby(~x, ~hi, x, svymean, covmat = TRUE))),
  mean_x_where_pv = combine(runs(taylor, function(x) svymean(~x, subset(x, pv > 520)))),
  difference = list(est = m[2] - m[1], se = sqrt(v[1, 1] + v[2, 2] - 2 * v[1, 2])),
  ratio_of_means = list(
    est = m[2] / m[1],
    se = sqrt(drop(t(ratio_gradient) %*% v %*% ratio_gradient))
  )
)
write_json(reference, "tests/svy/imputation/imputed_r_reference.json",
  digits = NA, auto_unbox = FALSE, pretty = TRUE
)
