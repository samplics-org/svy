# Reference values for test_fh_benchmark.py, from emdi 2.2.3.
# Run from the repo root: Rscript tests/svy_sae/data/benchmark_reference.R
#
# National: emdi's benchmark() itself. Grouped: emdi's formula applied within
# each group, since emdi benchmarks to a single value only.
suppressMessages(library(emdi))
dir <- "tests/svy_sae/data"
smp <- read.csv(file.path(dir, "eusilcA_smpAgg.csv"))
pop <- read.csv(file.path(dir, "eusilcA_popAgg.csv"))
comb <- combine_data(pop, "Domain", smp, "Domain")
fit <- fh(fixed = Mean ~ cash + self_empl, vardir = "Var_Mean", combined_data = comb,
          domains = "Domain", method = "reml", MSE = TRUE)
fh_est <- fit$ind$FH
share <- pop$ratio_n[match(fit$ind$Domain, pop$Domain)]
national <- 1.05 * sum(share * fh_est)

# Groups: the first letter of the district name, so groups differ in size.
group <- substr(fit$ind$Domain, 1, 1)
targets <- tapply(share * fh_est, group, sum) / tapply(share, group, sum) * 1.05
targets[names(targets) == "B"] <- targets[names(targets) == "B"] * 0.9

grouped <- function(type) {
  out <- numeric(length(fh_est))
  for (g in unique(group)) {
    i <- group == g
    w <- share[i] / sum(share[i])
    b <- targets[[g]]
    out[i] <- if (type == "ratio") fh_est[i] * b / sum(w * fh_est[i])
              else fh_est[i] + b - sum(w * fh_est[i])
  }
  out
}

out <- data.frame(
  Domain = fit$ind$Domain, group = group, share = share, fh = fh_est,
  national_ratio = benchmark(fit, national, share, type = "ratio")$FH_Bench,
  national_raking = benchmark(fit, national, share, type = "raking")$FH_Bench,
  grouped_ratio = grouped("ratio"), grouped_raking = grouped("raking"),
  national_target = national
)
write.csv(out, file.path(dir, "eusilcA_benchmark_reference.csv"), row.names = FALSE)
write.csv(data.frame(group = names(targets), target = as.numeric(targets)),
          file.path(dir, "eusilcA_benchmark_targets.csv"), row.names = FALSE)
