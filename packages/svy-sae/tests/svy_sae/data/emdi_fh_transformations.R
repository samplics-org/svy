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
# The bc MSEs are not emdi's either: second_order_mse() derives them from the model.
# emdi has none for arcsin and logit, and for the log it follows the paper's final
# formula, which doubles the ML bias of sigma_u^2 given earlier in the same paper.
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

# Second-order MSE of E[g^-1(theta) | y]: M1 + E[(d pred)^2] - bias of the plug-in M1,
# with every derivative by Richardson differences and every mean by a trapezoid rule.
second_order_mse <- function(fit, data, fixed, scale, g_inv, method) {
  X <- model.matrix(delete.response(terms(fixed)), data)
  nu <- drop(X %*% fit$model$coefficients$coefficients)
  A <- fit$model$variance
  ins <- !is.na(data[[all.vars(fixed)[1]]])
  v <- ifelse(ins, scale$d(data), Inf)
  V <- (A + v)[ins]
  Q <- solve(t(X[ins, ] / V) %*% X[ins, ])
  h <- rowSums((X %*% Q) * X)
  var_A <- 2 / sum(1 / V^2)
  bias_A <- if (method == "ml") -sum(h[ins] / V^2) / sum(1 / V^2) else 0

  z <- seq(-9, 9, by = 0.1)
  w <- dnorm(z) / sum(dnorm(z))
  # Mean and variance of theta given y, for y at nu0 + sqrt(A0 + v) z.
  given_y <- function(nu, A, v, e) {
    if (is.infinite(v)) return(list(m = rep(nu, length(z)), s = A))
    list(m = nu + A / (A + v) * (e - nu), s = A * v / (A + v))
  }
  draws <- function(p) g_inv(outer(p$m, sqrt(p$s) * z, "+"))
  m1 <- function(nu, A, v) {
    g <- draws(given_y(nu, A, v, nu + sqrt(A + v) * z))
    sum(((g - drop(g %*% w))^2 %*% w) * w)
  }
  d1 <- function(f, x, step) {
    cd <- function(k) (f(x + k) - f(x - k)) / (2 * k)
    (4 * cd(step / 2) - cd(step)) / 3
  }
  d2 <- function(f, x, step) {
    cd <- function(k) (f(x + k) - 2 * f(x) + f(x - k)) / k^2
    (4 * cd(step / 2) - cd(step)) / 3
  }
  mapply(function(nu, v, h) {
    y <- nu + sqrt(A + v) * z
    pred <- function(nu, A) drop(draws(given_y(nu, A, v, y)) %*% w)
    first <- m1(nu, A, v)
    second <- sum(w * (h * d1(function(x) pred(x, A), nu, 0.01)^2 +
                         var_A * d1(function(x) pred(nu, x), A, 0.01 * A)^2))
    bias <- h / 2 * d2(function(x) m1(x, A, v), nu, 0.01) +
      bias_A * d1(function(x) m1(nu, x, v), A, 0.01 * A) +
      var_A / 2 * d2(function(x) m1(nu, x, v), A, 0.01 * A)
    total <- first + second - bias
    if (total > 0) total else first + second
  }, nu, v, h)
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

# emdi allows bc_sm only with method = "ml".
fit_sm <- fit_fh(full, mean_f, "Var_Mean", "log", "bc_sm", FALSE, "ml")

square_sine <- function(t) sin(t)^2
bc_ml <- function(case, data, transformation, g_inv, ...) {
  fit <- fit_fh(data, rate_f, "Var_MTMED", transformation, "naive", FALSE, "ml", ...)
  scale <- scales[[transformation]]
  frame(case, "ml", fit, expect_inv(g_inv, posterior(fit, data, rate_f, scale)),
        second_order_mse(fit, data, rate_f, scale, g_inv, "ml"))
}

out <- rbind(
  frame("log_bc_ml", "ml", fit_sm, fit_sm$ind$FH,
        second_order_mse(fit_sm, full, mean_f, scales$log, exp, "ml")),
  frame("log_bc", "reml", fit_log, log_bc,
        second_order_mse(fit_log, part, mean_f, scales$log, exp, "reml")),
  from_emdi("log_crude", part, mean_f, "Var_Mean", "log", "bc_crude", TRUE),
  frame("arcsin_naive", "reml", fit_asin, fit_asin$ind$FH),
  frame("arcsin_bc", "reml", fit_asin, expect_inv(square_sine, post_asin),
        second_order_mse(fit_asin, part, rate_f, scales$arcsin, square_sine, "reml")),
  bc_ml("arcsin_bc_ml", part, "arcsin", square_sine, eff_smpsize = "n"),
  from_emdi("arcsin_bc_emdi", part, rate_f, "Var_MTMED", "arcsin", "bc", FALSE,
            eff_smpsize = "n"),
  frame("logit_naive", "reml", fit_logit, fit_logit$ind$FH),
  frame("logit_bc", "reml", fit_logit, expect_inv(plogis, post_logit),
        second_order_mse(fit_logit, part_logit, rate_f, scales$logit, plogis, "reml")),
  bc_ml("logit_bc_ml", part_logit, "logit", plogis)
)
write.csv(out, file.path(dir, "eusilcA_fh_transformations_emdi.csv"), row.names = FALSE)
