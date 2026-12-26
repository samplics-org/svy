# Reference for test_unit_ebp_ml.py: the nested-error model by ML, from nlme::lme, on the
# outcome as it is, its log, and its Box-Cox transform at the lambda of the largest likelihood.
# Run from packages/svy-sae: Rscript tests/svy_sae/data/ebp_ml_reference.R
library(nlme)
dir <- "tests/svy_sae/data"

d <- read.csv(file.path(dir, "sae_sample_20251230.csv"))
control <- lmeControl(opt = "optim", maxIter = 1000, msMaxIter = 1000, reltol = 1e-14)

fit <- function(y, x) {
  d$t <- y
  lme(reformulate(x, "t"), random = ~ 1 | county_id, data = d, method = "ML", control = control)
}

boxcox <- function(y, lambda) if (abs(lambda) < 1e-9) log(y) else (y^lambda - 1) / lambda

# Dividing y by its geometric mean makes the Jacobian of the transform 1.
scaled <- d$income / exp(mean(log(d$income)))
profile <- function(lambda) as.numeric(logLik(fit(boxcox(scaled, lambda), c("age", "education"))))
lambda <- optimize(profile, c(-2, 2), maximum = TRUE, tol = 1e-9)$maximum

row <- function(transformation, y, x, lambda = NA) {
  m <- fit(y, x)
  sd <- as.numeric(VarCorr(m)[, "StdDev"])
  b <- fixef(m)
  data.frame(
    transformation, x = paste(x, collapse = "+"), lambda,
    intercept = b[["(Intercept)"]], age = b[["age"]],
    education = if ("education" %in% x) b[["education"]] else NA,
    sigma_u2 = sd[1]^2, sigma_e2 = sd[2]^2,
    loglik = as.numeric(logLik(m)), aic = AIC(m), bic = BIC(m)
  )
}

both <- c("age", "education")
out <- rbind(
  row("none", d$income, both),
  row("log", log(d$income), both),
  row("log", log(d$income), "age"),
  row("boxcox", boxcox(d$income, lambda), both, lambda)
)
write.csv(out, file.path(dir, "ebp_ml_reference.csv"), row.names = FALSE)
