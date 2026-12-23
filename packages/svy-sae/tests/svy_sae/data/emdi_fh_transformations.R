# Reference values for test_fh_transformations.py, from emdi 2.2.3.
# Run from the repo root: Rscript tests/svy_sae/data/emdi_fh_transformations.R
#
# sigma_u^2: emdi's REML/ML call optimize() with its default absolute tolerance
# (~1e-4). On a transformed scale sigma_u^2 is ~1e-2, so that is ~1% error. Each
# case first maximises the same likelihood to 1e-14 and hands emdi an interval of
# +-1e-10 around the optimum, so emdi's formulas run at the exact sigma_u^2.
#
# Where emdi has no usable equivalent, the bias-corrected back-transform
# E[g^-1(T)], T ~ N(theta, s2), is integrated here from emdi's fit:
#   - log bc under REML (emdi's bc_sm requires ML and is NA out of sample),
#   - arcsin bc (emdi integrates over [0, pi/2] without renormalising),
#   - logit bc (emdi's integrand overflows on this data).
# theta = gamma * g(y) + (1 - gamma) * x'beta in sample, x'beta out of sample;
# s2 = gamma * D_t in sample, sigma_u^2 out of sample.
#
# The log bc MSE is not emdi's either: slud_maiti_mse() derives it from the model,
# because emdi follows the paper's final formula, which doubles the ML bias of
# sigma_u^2 given earlier in the same paper.
suppressMessages(library(emdi))
dir <- "tests/svy_sae/data"
smp <- read.csv(file.path(dir, "eusilcA_smpAgg.csv"))
pop <- read.csv(file.path(dir, "eusilcA_popAgg.csv"))
ref_oos <- read.csv(file.path(dir, "eusilcA_fh_oos_emdi.csv"))
oos <- unique(ref_oos$Domain[ref_oos$out_of_sample])
# MTMED is exactly 0 or 1 here; logit cannot take them, so they are left unsampled.
boundary <- smp$Domain[smp$MTMED <= 0 | smp$MTMED >= 1]

combine <- function(unsampled) {
  combine_data(pop, "Domain", smp[!smp$Domain %in% unsampled, ], "Domain")
}
full <- combine(character(0))
part <- combine(oos)
part_logit <- combine(c(oos, boundary))

mean_f <- Mean ~ cash + self_empl
# Interior sigma_u^2 with gamma ~0.7; adding cash pushes it to the boundary at 0.
rate_f <- MTMED ~ age_ben + self_empl

# Transformed direct estimate and sampling variance, per row.
scales <- list(
  log = list(g = log, d = function(d) d$Var_Mean / d$Mean^2),
  arcsin = list(g = function(p) asin(sqrt(p)), d = function(d) 1 / (4 * d$n)),
  logit = list(g = qlogis, d = function(d) d$Var_MTMED / (d$MTMED * (1 - d$MTMED))^2)
)

exact_sigmau2 <- function(data, fixed, scale, method) {
  ins <- data[!is.na(data[[all.vars(fixed)[1]]]), ]
  y <- scale$g(ins[[all.vars(fixed)[1]]])
  X <- model.matrix(delete.response(terms(fixed)), ins)
  D <- scale$d(ins)
  loglik <- function(s2) {
    Vi <- 1 / (s2 + D)
    XtViX <- t(X * Vi) %*% X
    r <- y - X %*% solve(XtViX, t(X * Vi) %*% y)
    ll <- -0.5 * sum(log(s2 + D)) - 0.5 * sum(r^2 * Vi)
    if (method == "reml") ll <- ll - 0.5 * as.numeric(determinant(XtViX)$modulus)
    ll
  }
  optimize(loglik, c(0, var(y)), maximum = TRUE, tol = 1e-14)$maximum
}

fit_fh <- function(data, fixed, vardir, transformation, bt, mse, method, ...) {
  s2 <- exact_sigmau2(data, fixed, scales[[transformation]], method)
  fh(fixed = fixed, vardir = vardir, combined_data = data, domains = "Domain",
     method = method, transformation = transformation, backtransformation = bt,
     MSE = mse, interval = c(max(0, s2 - 1e-10), s2 + 1e-10), ...)
}

frame <- function(case, method, fit, pred, mse = NA) {
  data.frame(case = case, method = method, Domain = fit$ind$Domain,
             out_of_sample = is.na(fit$model$gamma$Gamma), pred = pred, mse = mse,
             sigmau2 = fit$model$variance)
}

from_emdi <- function(case, data, fixed, vardir, transformation, bt, mse,
                      method = "reml", ...) {
  fit <- fit_fh(data, fixed, vardir, transformation, bt, mse, method, ...)
  frame(case, method, fit, fit$ind$FH, if (mse) fit$MSE$FH else NA)
}

# theta and s2 per area, in emdi's domain order.
posterior <- function(fit, data, fixed, scale) {
  X <- model.matrix(delete.response(terms(fixed)), data)
  xb <- drop(X %*% fit$model$coefficients$coefficients)
  gam <- fit$model$gamma$Gamma
  ins <- !is.na(gam)
  y_t <- scale$g(data[[all.vars(fixed)[1]]])
  theta <- xb
  theta[ins] <- gam[ins] * y_t[ins] + (1 - gam[ins]) * xb[ins]
  s2 <- rep(fit$model$variance, length(xb))
  s2[ins] <- gam[ins] * scale$d(data)[ins]
  list(theta = theta, s2 = s2)
}

# E[g^-1(T)], T ~ N(theta, s2). Bounded at theta +- 40 sd: over (-Inf, Inf),
# integrate() misses the peak when s2 is small and returns ~0.
expect_inv <- function(g_inv, post) {
  mapply(function(m, v) {
    sd <- sqrt(v)
    integrate(function(x) g_inv(x) * dnorm(x, m, sd), m - 40 * sd, m + 40 * sd,
              rel.tol = 1e-12, subdivisions = 1000L)$value
  }, post$theta, post$s2)
}

# MSE of exp(theta + s2 / 2) under ML to second order, with derivatives by D():
# M1 + E[(d pred)^2] - bias of the plug-in M1. `v` is the sampling variance.
slud_maiti_mse <- function(fit, data, fixed, scale) {
  X <- model.matrix(delete.response(terms(fixed)), data)
  nu <- drop(X %*% fit$model$coefficients$coefficients)
  A <- fit$model$variance
  v <- scale$d(data)
  V <- A + v
  h <- rowSums((X %*% solve(t(X / V) %*% X)) * X)
  var_A <- 2 / sum(1 / V^2)
  bias_A <- -sum(h / V^2) / sum(1 / V^2)

  m1 <- quote(exp(2 * nu + 2 * A) * (1 - exp(-A * v / (A + v))))
  pred <- quote(exp(nu + A / (A + v) * (y - nu) + A * v / (2 * (A + v))))
  m2 <- mapply(function(nu, v, h) {
    sd <- sqrt(A + v)
    f <- function(y) {
      (eval(D(pred, "nu"))^2 * h + eval(D(pred, "A"))^2 * var_A) * dnorm(y, nu, sd)
    }
    integrate(f, nu - 12 * sd, nu + 12 * sd, rel.tol = 1e-10)$value
  }, nu, v, h)
  bias <- eval(D(D(m1, "nu"), "nu")) * h / 2 + eval(D(m1, "A")) * bias_A +
    eval(D(D(m1, "A"), "A")) * var_A / 2
  eval(m1) + m2 - bias
}

same <- function(a, b) {
  stopifnot(isTRUE(all.equal(a, b, tolerance = 1e-10, check.attributes = FALSE)))
}

# log bc under REML: emdi's bc_crude fit has the same coefficients and gammas;
# only the back-transform differs.
fit_log <- fit_fh(part, mean_f, "Var_Mean", "log", "bc_crude", FALSE, "reml")
log_bc <- expect_inv(exp, posterior(fit_log, part, mean_f, scales$log))

fit_asin <- fit_fh(part, rate_f, "Var_MTMED", "arcsin", "naive", FALSE, "reml",
                   eff_smpsize = "n")
post_asin <- posterior(fit_asin, part, rate_f, scales$arcsin)
# The reconstruction must reproduce emdi's own naive back-transform.
same(sin(pmin(pmax(post_asin$theta, 0), pi / 2))^2, fit_asin$ind$FH)

fit_logit <- fit_fh(part_logit, rate_f, "Var_MTMED", "logit", "naive", FALSE, "reml")
post_logit <- posterior(fit_logit, part_logit, rate_f, scales$logit)
same(plogis(post_logit$theta), fit_logit$ind$FH)

# The MSE is derived under ML; emdi allows bc_sm only with method = "ml".
fit_sm <- fit_fh(full, mean_f, "Var_Mean", "log", "bc_sm", TRUE, "ml")

out <- rbind(
  frame("log_bc_ml", "ml", fit_sm, fit_sm$ind$FH,
        slud_maiti_mse(fit_sm, full, mean_f, scales$log)),
  frame("log_bc", "reml", fit_log, log_bc),
  from_emdi("log_crude", part, mean_f, "Var_Mean", "log", "bc_crude", TRUE),
  frame("arcsin_naive", "reml", fit_asin, fit_asin$ind$FH),
  frame("arcsin_bc", "reml", fit_asin, expect_inv(function(t) sin(t)^2, post_asin)),
  from_emdi("arcsin_bc_emdi", part, rate_f, "Var_MTMED", "arcsin", "bc", FALSE,
            eff_smpsize = "n"),
  frame("logit_naive", "reml", fit_logit, fit_logit$ind$FH),
  frame("logit_bc", "reml", fit_logit, expect_inv(plogis, post_logit))
)
write.csv(out, file.path(dir, "eusilcA_fh_transformations_emdi.csv"), row.names = FALSE)
