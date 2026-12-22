# Reference values for test_unit_boxcox_lambda.py: the Box-Cox lambda maximizing the REML
# likelihood of the geometric-mean-scaled transform, found with nlme to tight tolerance, and
# emdi 2.2.3's own estimate from its default search.
# Run from the repo root: Rscript tests/svy_sae/data/boxcox_lambda_reference.R
suppressMessages({library(emdi); library(nlme)})
dir <- "tests/svy_sae/data"

smp <- read.csv(file.path(dir, "sae_sample_20251230.csv"))
inc <- read.csv(file.path(dir, "incomedata.csv"))
inc$y <- inc$income + 3500
cases <- list(
  sample = list(data = smp, f = income ~ age + education, area = "county_id"),
  incomedata = list(data = inc, area = "prov",
                    f = y ~ age2 + age3 + age4 + age5 + nat1 + educ1 + educ3 + labor1 + labor2)
)

exact_lambda <- function(case) {
  y <- case$data[[all.vars(case$f)[1]]]
  gm <- exp(mean(log(y)))
  reml <- function(l) {
    d <- case$data
    d[[all.vars(case$f)[1]]] <- if (abs(l) > 1e-12) (y^l - 1) / (l * gm^(l - 1)) else gm * log(y)
    fit <- lme(case$f, random = reformulate(paste("1 |", case$area)), data = d, method = "REML",
               control = lmeControl(tolerance = 1e-12, msTol = 1e-12, maxIter = 500,
                                    msMaxIter = 500))
    as.numeric(logLik(fit))
  }
  optimize(reml, c(-1, 2), maximum = TRUE, tol = 1e-10)$maximum
}

emdi_lambda <- function(case) {
  set.seed(1)
  fit <- ebp(fixed = case$f, pop_data = case$data, pop_domains = case$area,
             smp_data = case$data, smp_domains = case$area, transformation = "box.cox",
             L = 2, MSE = FALSE)
  fit$transform_param$optimal_lambda
}

out <- data.frame(dataset = names(cases), exact = sapply(cases, exact_lambda),
                  emdi = sapply(cases, emdi_lambda))
write.csv(out, file.path(dir, "boxcox_lambda_reference.csv"), row.names = FALSE)
