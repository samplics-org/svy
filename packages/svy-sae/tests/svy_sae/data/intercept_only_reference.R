# Reference values for test_intercept_only.py: models with no covariates (y ~ 1).
# Run from the repo root: Rscript tests/svy_sae/data/intercept_only_reference.R
suppressMessages({
  library(sae)
})
dir <- "tests/svy_sae/data"
rows <- list()
add <- function(model, method, quantity, value, area = NA) {
  rows[[length(rows) + 1]] <<- data.frame(model = model, method = method, quantity = quantity,
                                          area = area, value = value)
}

# PRECISION is tightened from sae's 1e-4 so the references sit at the optimum.
grapes <- read.csv(file.path(dir, "grapes.csv"))
for (m in c("ML", "REML")) {
  fit <- mseFH(grapehect ~ 1, var, method = m, MAXITER = 1000, PRECISION = 1e-12,
               data = grapes)
  e <- fit$est
  add("fh", m, "sigma_u2", e$fit$refvar)
  add("fh", m, "beta", e$fit$estcoef[1, "beta"])
  add("fh", m, "beta_se", e$fit$estcoef[1, "std.error"])
  add("fh", m, "loglike", e$fit$goodness[["loglike"]])
  add("fh", m, "aic", e$fit$goodness[["AIC"]])
  add("fh", m, "bic", e$fit$goodness[["BIC"]])
  add("fh", m, "pred", as.numeric(e$eblup), grapes$area_id)
  add("fh", m, "mse", fit$mse, grapes$area_id)
}

corn <- read.csv(file.path(dir, "cornsoybean.csv"))
means <- read.csv(file.path(dir, "cornsoybeanmeans.csv"))
# REML only: the ML estimate of sigma_u2 is on the boundary (0) for this model.
fit <- eblupBHF(CornHec ~ 1, dom = County, meanxpop = data.frame(means$County),
                popnsize = data.frame(means$County, means$PopnSegments), method = "REML",
                data = corn)
add("eblup", "REML", "sigma_u2", fit$fit$refvar)
add("eblup", "REML", "sigma_e2", fit$fit$errorvar)
add("eblup", "REML", "beta", fit$fit$fixed[[1]])

# emdi::ebp rejects income ~ 1 (it subsets pop_data to the formula's variables, dropping the
# domain); its transformation = "no" fit is this nlme::lme call.
smp <- read.csv(file.path(dir, "sae_sample_20251230.csv"))
fit <- nlme::lme(income ~ 1, random = ~ 1 | county_id, method = "REML", data = smp)
add("ebp", "REML", "sigma_u2", as.numeric(nlme::VarCorr(fit)[1, 1]))
add("ebp", "REML", "sigma_e2", fit$sigma^2)
add("ebp", "REML", "beta", nlme::fixef(fit)[[1]])

write.csv(do.call(rbind, rows), file.path(dir, "intercept_only_reference.csv"), row.names = FALSE)
