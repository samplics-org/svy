# Reference values for test_unit_eb.py: the EBP that keeps the observed sample
# and simulates only the out-of-sample units, as in sae 1.3 (ebBHF, pbmseebBHF).
# Run from the repo root: Rscript tests/svy_sae/data/eb_reference.R
suppressMessages({
  library(lme4)
  library(sae)
})
dir <- "tests/svy_sae/data"
smp <- read.csv(file.path(dir, "sae_sample_20251230.csv"))
pop <- read.csv(file.path(dir, "sae_census_20251230.csv"))
smp <- smp[order(smp$county_id), ]

# The sample rows are census rows; the unit characteristics identify them uniquely.
key <- c("county_id", "psu_id", "age", "sex", "education", "income")
linked <- do.call(paste, pop[key]) %in% do.call(paste, smp[key])
stopifnot(sum(linked) == nrow(smp))
nonsample <- pop[!linked, ]

params <- list()
areas <- list()
for (tr in c("none", "log")) {
  smp$y <- if (tr == "log") log(smp$income) else smp$income
  fit <- lmer(y ~ age + education + (1 | county_id), data = smp, REML = TRUE)
  vc <- as.data.frame(VarCorr(fit))
  params[[tr]] <- data.frame(transformation = tr, term = names(fixef(fit)),
                             beta = as.numeric(fixef(fit)),
                             sigma_u2 = vc$vcov[vc$grp == "county_id"],
                             sigma_e2 = vc$vcov[vc$grp == "Residual"])
  re <- ranef(fit)$county_id
  areas[[tr]] <- data.frame(transformation = tr, county_id = as.integer(rownames(re)),
                            u_hat = re[, 1])
}
write.csv(do.call(rbind, params), file.path(dir, "eb_params.csv"), row.names = FALSE)
write.csv(do.call(rbind, areas), file.path(dir, "eb_areas.csv"), row.names = FALSE)

# lambda = 1 is the identity up to a shift of 1, which the inverse undoes.
set.seed(20261110)
boot <- pbmseebBHF(income ~ age + education, dom = county_id,
                   selectdom = sort(unique(pop$county_id)),
                   Xnonsample = as.matrix(nonsample[, c("county_id", "age", "education")]),
                   B = 200, MC = 50, data = smp, transform = "BoxCox", lambda = 1,
                   indicator = mean)
write.csv(data.frame(county_id = boot$mse$domain, mean = boot$mse$mse),
          file.path(dir, "eb_mse.csv"), row.names = FALSE)
