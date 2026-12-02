# Reference values for test_unit_diagnostics.py, from emdi 2.2.3 (summary of ebp). The
# residual checks use nlme's conditional (level 1) residuals instead, as sae 1.3 does.
# Run from the repo root: Rscript tests/svy_sae/data/unit_diagnostics_reference.R
#
# The sample is sorted by area first, so emdi's internal order is the file's order.
suppressMessages(library(emdi))
dir <- "tests/svy_sae/data"
smp <- read.csv(file.path(dir, "sae_sample_20251230.csv"))
pop <- read.csv(file.path(dir, "sae_census_20251230.csv"))
smp <- smp[order(smp$county_id), ]
smp$row <- seq_len(nrow(smp)) - 1

stats <- list()
units <- list()
areas <- list()
for (tr in c("no", "box.cox")) {
  set.seed(1)
  fit <- ebp(fixed = income ~ age + education, pop_data = pop, pop_domains = "county_id",
             smp_data = smp, smp_domains = "county_id", transformation = tr,
             threshold = 30000, L = 2, MSE = FALSE)
  s <- summary(fit)
  m <- fit$model
  resid_std <- as.numeric(residuals(m, level = 1, type = "pearson"))
  if (tr == "no") {
    means <- aggregate(cbind(age, education) ~ county_id, data = pop, FUN = mean)
    sizes <- aggregate(income ~ county_id, data = pop, FUN = length)
    bhf <- sae::eblupBHF(income ~ age + education, dom = county_id, meanxpop = means,
                         popnsize = sizes, data = smp)
    stopifnot(isTRUE(all.equal(bhf$fit$residuals / sqrt(bhf$fit$errorvar), resid_std,
                               tolerance = 1e-6)))
  }
  sw <- shapiro.test(resid_std)
  stats[[tr]] <- data.frame(
    transformation = tr,
    lambda = if (tr == "box.cox") fit$transform_param$optimal_lambda else NA,
    shift = if (tr == "box.cox") fit$transform_param$shift_par else NA,
    sigma_e2 = m$sigma^2, sigma_u2 = as.numeric(nlme::VarCorr(m)[1, 1]),
    skew_res = s$normality["Error", "Skewness"], kurt_res = s$normality["Error", "Kurtosis"],
    sw_res = s$normality["Error", "Shapiro_W"], swp_res = s$normality["Error", "Shapiro_p"],
    skew_cond = moments::skewness(resid_std), kurt_cond = moments::kurtosis(resid_std),
    sw_cond = unname(sw$statistic), swp_cond = sw$p.value,
    skew_ran = s$normality["Random_effect", "Skewness"],
    kurt_ran = s$normality["Random_effect", "Kurtosis"],
    sw_ran = s$normality["Random_effect", "Shapiro_W"],
    swp_ran = s$normality["Random_effect", "Shapiro_p"],
    r2m = s$coeff_determ$Marginal_R2, r2c = s$coeff_determ$Conditional_R2, icc = s$icc
  )
  units[[tr]] <- data.frame(
    transformation = tr, row = smp$row, county_id = smp$county_id,
    resid_pearson = as.numeric(residuals(m, level = 0, type = "pearson")),
    resid_std = resid_std,
    fitted_marginal = as.numeric(fitted(m, level = 0)),
    fitted_conditional = as.numeric(fitted(m, level = 1))
  )
  re <- nlme::ranef(m)
  areas[[tr]] <- data.frame(transformation = tr, county_id = as.integer(rownames(re)),
                            u_hat = re[["(Intercept)"]])
}
write.csv(do.call(rbind, stats), file.path(dir, "unit_diagnostics_stats.csv"), row.names = FALSE)
write.csv(do.call(rbind, units), file.path(dir, "unit_diagnostics_units.csv"), row.names = FALSE)
write.csv(do.call(rbind, areas), file.path(dir, "unit_diagnostics_areas.csv"), row.names = FALSE)
