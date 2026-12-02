# Reference values for test_fh_spatial.py, from sae 1.3 (grapes, grapesprox).
# Run from the repo root: Rscript tests/svy_sae/data/spatial_reference.R
#
# PRECISION is tightened from sae's 1e-4 so the references sit at the optimum
# rather than at Fisher scoring's stopping point.
suppressMessages(library(sae))
dir <- "tests/svy_sae/data"
data(grapes)
data(grapesprox)
W <- as.matrix(grapesprox)

grapes$area_id <- seq_len(nrow(grapes))
write.csv(grapes, file.path(dir, "grapes.csv"), row.names = FALSE)
nz <- which(W != 0, arr.ind = TRUE)
write.csv(data.frame(from = nz[, 1], to = nz[, 2], weight = W[nz]),
          file.path(dir, "grapes_W.csv"), row.names = FALSE)

rows <- list()
for (method in c("REML", "ML")) {
  fit <- mseSFH(grapehect ~ area + workdays, var, W, method = method,
                MAXITER = 1000, PRECISION = 1e-12, data = grapes)
  f <- fit$est$fit
  rows[[method]] <- data.frame(
    method = method, area_id = grapes$area_id, eblup = as.numeric(fit$est$eblup),
    mse = fit$mse, sigma2u = f$refvar, rho = f$spatialcorr,
    b0 = f$estcoef$beta[1], b1 = f$estcoef$beta[2], b2 = f$estcoef$beta[3],
    se0 = f$estcoef$std.error[1], se1 = f$estcoef$std.error[2], se2 = f$estcoef$std.error[3],
    loglike = f$goodness[["loglike"]]
  )
}
write.csv(do.call(rbind, rows), file.path(dir, "grapes_sfh_reference.csv"), row.names = FALSE)

set.seed(20261031)
boot <- pbmseSFH(grapehect ~ area + workdays, var, W, B = 2000, method = "REML",
                 MAXITER = 1000, PRECISION = 1e-8, data = grapes)
write.csv(data.frame(area_id = grapes$area_id, mse = boot$mse$mse),
          file.path(dir, "grapes_sfh_pbmse_reference.csv"), row.names = FALSE)
