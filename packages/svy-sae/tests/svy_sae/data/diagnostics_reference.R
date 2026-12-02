# Reference values for test_fh_diagnostics.py, from emdi 2.2.3 (summary, compare).
# Run from the repo root: Rscript tests/svy_sae/data/diagnostics_reference.R
#
# The log fit runs at the exact sigma_u^2 (see emdi_fh_transformations.R: emdi's
# optimize() tolerance is too loose on a transformed scale).
suppressMessages(library(emdi))
dir <- "tests/svy_sae/data"
smp <- read.csv(file.path(dir, "eusilcA_smpAgg.csv"))
pop <- read.csv(file.path(dir, "eusilcA_popAgg.csv"))
comb <- combine_data(pop, "Domain", smp, "Domain")
f <- Mean ~ cash + self_empl

exact_log_sigmau2 <- function() {
  y <- log(smp$Mean); D <- smp$Var_Mean / smp$Mean^2
  X <- model.matrix(~ cash + self_empl, merge(smp, pop, by = "Domain", sort = FALSE))
  ll <- function(s2) {
    Vi <- 1 / (s2 + D); A <- t(X * Vi) %*% X
    r <- y - X %*% solve(A, t(X * Vi) %*% y)
    -0.5 * sum(log(s2 + D)) - 0.5 * as.numeric(determinant(A)$modulus) - 0.5 * sum(r^2 * Vi)
  }
  optimize(ll, c(0, var(y)), maximum = TRUE, tol = 1e-14)$maximum
}

fits <- list(
  none = fh(fixed = f, vardir = "Var_Mean", combined_data = comb, domains = "Domain",
            method = "reml", MSE = TRUE),
  log = {
    s2 <- exact_log_sigmau2()
    fh(fixed = f, vardir = "Var_Mean", combined_data = comb, domains = "Domain",
       method = "reml", MSE = TRUE, transformation = "log", backtransformation = "bc_crude",
       interval = c(s2 - 1e-10, s2 + 1e-10))
  }
)

areas <- do.call(rbind, lapply(names(fits), function(k) {
  m <- fits[[k]]$model
  data.frame(case = k, Domain = m$gamma$Domain, gamma = m$gamma$Gamma,
             u_hat = as.numeric(m$random_effects),
             resid_std = as.numeric(m$std_real_residuals))
}))
tests <- do.call(rbind, lapply(names(fits), function(k) {
  s <- summary(fits[[k]]); c <- compare(fits[[k]])
  data.frame(case = k,
             skew_resid = s$normality$Skewness[1], kurt_resid = s$normality$Kurtosis[1],
             sw_w_resid = s$normality$Shapiro_W[1], sw_p_resid = s$normality$Shapiro_p[1],
             skew_area = s$normality$Skewness[2], kurt_area = s$normality$Kurtosis[2],
             sw_w_area = s$normality$Shapiro_W[2], sw_p_area = s$normality$Shapiro_p[2],
             adj_r2 = fits[[k]]$model$model_select$AdjR2, fh_r2 = fits[[k]]$model$model_select$FH_R2,
             brown_w = c$Brown$W.value, brown_df = c$Brown$Df, brown_p = c$Brown$p.value,
             syn_dir_cor = c$syndir, sigmau2 = fits[[k]]$model$variance)
}))
write.csv(areas, file.path(dir, "eusilcA_diagnostics_areas.csv"), row.names = FALSE)
write.csv(tests, file.path(dir, "eusilcA_diagnostics_tests.csv"), row.names = FALSE)
