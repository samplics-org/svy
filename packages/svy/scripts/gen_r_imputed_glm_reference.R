# scripts/gen_r_imputed_glm_reference.R
#
# Regenerate the R reference of tests/svy/imputation/test_imputed_models.py:
#   tests/svy/imputation/imputed_glm_r_reference.json
#
# Each model is fitted to every imputation with survey and combined by mitools::MIcombine, for
# the estimates and total variances. The degrees of freedom and the joint F (Li, Raghunathan and
# Rubin 1991) are written out here, on complete-data df of degf(design) less the slopes.
#
# Run from packages/svy:  Rscript scripts/gen_r_imputed_glm_reference.R
# Needs R with survey (4.5 when recorded), mitools and jsonlite.

suppressMessages({
  library(survey)
  library(mitools)
  library(jsonlite)
})
d <- read.csv("tests/test_data/plausible_values_24122026.csv")
names(d)[names(d) == "g"] <- "grp"  # svyglm on replicate weights fails when a column is named g
taylor <- svydesign(ids = ~psu, strata = ~st, weights = ~w, data = d, nest = TRUE)
jackknife <- as.svrepdesign(taylor, type = "JKn", mse = FALSE)
control <- glm.control(epsilon = 1e-12, maxit = 100)
tight <- list(reltol = 0, maxit = 10000, ndeps = rep(1e-5, 4))

reference <- function(f, slopes, design = taylor, less = length(slopes)) {
  fits <- lapply(1:5, function(i) {
    design$variables$pv <- d[[paste0("pv", i)]]
    design$variables$hi <- d[[paste0("hi", i)]]
    design$variables$band <- factor(1 + (design$variables$pv > 480) + (design$variables$pv > 540))
    f(design)
  })
  r <- MIcombine(fits)
  q <- sapply(fits, coef)
  v <- lapply(fits, function(x) as.matrix(vcov(x)))
  within <- Reduce(`+`, v) / 5
  between <- cov(t(q))
  lambda <- 1.2 * diag(between) / (diag(within) + 1.2 * diag(between))
  complete <- degf(design) - less
  df <- 1 / (lambda^2 / 4 + (complete + 3) / ((complete + 1) * complete * (1 - lambda)))
  inverse <- solve(within[slopes, slopes, drop = FALSE])
  increase <- 1.2 * sum(diag(between[slopes, slopes, drop = FALSE] %*% inverse)) / length(slopes)
  b <- rowMeans(q)[slopes]
  list(
    est = unname(coef(r)), se = unname(sqrt(diag(as.matrix(vcov(r))))), df = unname(df),
    f = drop(t(b) %*% inverse %*% b) / length(slopes) / (1 + increase), increase = increase
  )
}
model <- function(formula, family = gaussian()) {
  function(design) svyglm(formula, design, family = family, control = control)
}

out <- list(
  outcome = reference(model(pv ~ x + factor(grp)), 2:3),
  predictor = reference(model(x ~ pv + factor(grp)), 2:3),
  categorical_predictor = reference(model(x ~ factor(hi) + factor(grp)), 2:3),
  binary = reference(model(hi ~ x + factor(grp), quasibinomial()), 2:3),
  count = reference(model(psu ~ pv + x, quasipoisson()), 2:3),
  jackknife = reference(model(pv ~ x + factor(grp)), 2:3, jackknife),
  domain = reference(function(x) model(x ~ factor(grp))(subset(x, pv > 500)), 2),
  ordinal = reference(function(x) svyolr(band ~ x + grp, x, control = tight), 1:2)
)
write_json(out, "tests/svy/imputation/imputed_glm_r_reference.json",
  digits = NA, auto_unbox = FALSE, pretty = TRUE
)
