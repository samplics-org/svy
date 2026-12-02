# Reference values for test_smoothing.py.
# Run from the repo root: Rscript tests/svy_sae/data/smoothing_reference.R
#
# Domains with a zero variance are left out of the fit and predicted.
dir <- "tests/svy_sae/data"
d <- read.csv(file.path(dir, "eusilcA_smpAgg.csv"))
d$n2 <- d$n^2
d$pn <- d$MTMED * d$n
d$sp <- sqrt(d$MTMED)
d$sn <- sqrt(d$n)
d$spn <- sqrt(d$MTMED * d$n)
d$dfw <- d$n - 1
f <- ~ MTMED + n + n2 + pn + sp + sn + spn
fit_rows <- d[d$Var_MTMED > 0, ]

gamma <- glm(update(f, Var_MTMED ~ .), family = Gamma(link = "log"),
             weights = dfw, data = fit_rows, control = glm.control(epsilon = 1e-14, maxit = 200))

ols <- lm(update(f, log(Var_MTMED) ~ .), data = fit_rows)
delta <- sum(fit_rows$Var_MTMED) / sum(exp(predict(ols, fit_rows)))

out <- data.frame(
  Domain = d$Domain,
  gamma = predict(gamma, d, type = "response"),
  loglinear = exp(predict(ols, d)),
  loglinear_ratio = exp(predict(ols, d)) * delta
)
write.csv(out, file.path(dir, "eusilcA_smoothing_reference.csv"), row.names = FALSE)

# Diagnostics: hat values, and each fitted domain's prediction refitted without it.
loo <- function(i) {
  rest <- fit_rows[-i, ]
  g <- glm(update(f, Var_MTMED ~ .), family = Gamma(link = "log"), weights = dfw,
           data = rest, control = glm.control(epsilon = 1e-14, maxit = 200))
  o <- lm(update(f, log(Var_MTMED) ~ .), data = rest)
  d_i <- sum(rest$Var_MTMED) / sum(exp(predict(o, rest)))
  p <- exp(predict(o, fit_rows[i, ]))
  c(gamma = unname(predict(g, fit_rows[i, ], type = "response")), loglinear = unname(p),
    loglinear_ratio = unname(p * d_i))
}
refits <- t(vapply(seq_len(nrow(fit_rows)), loo, numeric(3)))
diag_out <- data.frame(
  Domain = fit_rows$Domain,
  leverage_gamma = hatvalues(gamma),
  leverage_ols = hatvalues(ols),
  loo_gamma = refits[, "gamma"],
  loo_loglinear = refits[, "loglinear"],
  loo_loglinear_ratio = refits[, "loglinear_ratio"]
)
write.csv(diag_out, file.path(dir, "eusilcA_smoothing_diagnostics_reference.csv"),
          row.names = FALSE)
