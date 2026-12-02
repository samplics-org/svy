# Bootstrap MSE references for test_fh_transformations.py, from emdi 2.2.3.
# Run from the repo root: Rscript tests/svy_sae/data/emdi_fh_transformations_boot.R
#
# Only the naive back-transforms: emdi's arcsin bc is wrong near the boundaries and
# its logit bc overflows on this data. Default interval: a narrow one would also
# pin sigma_u^2 in every bootstrap refit.
suppressMessages(library(emdi))
dir <- "tests/svy_sae/data"
smp <- read.csv(file.path(dir, "eusilcA_smpAgg.csv"))
pop <- read.csv(file.path(dir, "eusilcA_popAgg.csv"))
ref_oos <- read.csv(file.path(dir, "eusilcA_fh_oos_emdi.csv"))
oos <- unique(ref_oos$Domain[ref_oos$out_of_sample])
boundary <- smp$Domain[smp$MTMED <= 0 | smp$MTMED >= 1]

combine <- function(unsampled) {
  combine_data(pop, "Domain", smp[!smp$Domain %in% unsampled, ], "Domain")
}
rate_f <- MTMED ~ age_ben + self_empl
B <- 4000

boot <- function(case, data, transformation, ...) {
  set.seed(20261029)
  fit <- suppressMessages(fh(
    fixed = rate_f, vardir = "Var_MTMED", combined_data = data, domains = "Domain",
    method = "reml", transformation = transformation, backtransformation = "naive",
    MSE = TRUE, mse_type = "boot", B = c(B, 0), ...
  ))
  data.frame(case = case, Domain = fit$ind$Domain,
             out_of_sample = is.na(fit$model$gamma$Gamma), mse = fit$MSE$FH, B = B)
}

out <- rbind(
  boot("arcsin_naive", combine(oos), "arcsin", eff_smpsize = "n"),
  boot("logit_naive", combine(c(oos, boundary)), "logit")
)
write.csv(out, file.path(dir, "eusilcA_fh_transformations_boot_emdi.csv"), row.names = FALSE)
