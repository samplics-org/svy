# Reference values for test_fh_rao_yu.py, from sae2 1.2-2 (eblupRY).
# Run from the repo root: Rscript tests/svy_sae/data/rao_yu_reference.R
#
# Two panels: sae's spacetime (11 areas x 3 periods) and one simulated from the
# Rao-Yu model (60 x 5). PRECISION is tightened so the references sit at the optimum.
# Under ML, sae2's MSE lacks the term for the bias of the variance estimates, added here.
suppressMessages({library(sae2); library(sae)})
dir <- "tests/svy_sae/data"
source(file.path(dir, "temporal_ml_bias.R"))

data(spacetime)
spacetime <- spacetime[order(spacetime$Area, spacetime$Time), ]
write.csv(spacetime, file.path(dir, "spacetime.csv"), row.names = FALSE)

set.seed(20261031)
D <- 60; nt <- 5
area <- rep(seq_len(D), each = nt); time <- rep(seq_len(nt), times = D)
x1 <- rnorm(D * nt, 10, 2); x2 <- runif(D * nt)
v <- rep(rnorm(D, 0, 1.5), each = nt)
u <- as.vector(sapply(seq_len(D), function(d) {
  e <- rnorm(nt, 0, 1); out <- numeric(nt); out[1] <- e[1] / sqrt(1 - 0.6^2)
  for (t in 2:nt) out[t] <- 0.6 * out[t - 1] + e[t]
  out
}))
vardir <- runif(D * nt, 0.5, 3)
y <- 5 + 0.8 * x1 - 2 * x2 + v + u + rnorm(D * nt, 0, sqrt(vardir))
panel <- data.frame(area, time, y, x1, x2, vardir)
write.csv(panel, file.path(dir, "rao_yu_panel.csv"), row.names = FALSE)

fits <- list()
add <- function(name, df, f, var, n_area, n_time) {
  for (method in c("REML", "ML")) {
    r <- eblupRY(f, D = n_area, TI = n_time, vardir = diag(df[[var]]), method = method,
                 MAXITER = 1000, PRECISION = 1e-10, data = df)
    vc <- r$fit$estvarcomp
    co <- r$fit$estcoef
    mse <- r$eblup.mse
    if (method == "ML") {
      G <- function(d) {
        lag <- abs(outer(seq_len(n_time), seq_len(n_time), "-"))
        d[1] * d[3]^lag / (1 - d[3]^2) + d[2]
      }
      delta <- vc[c("sig2_u", "sig2_v", "rho"), "estimate"]
      mse <- mse + ml_bias_term(model.matrix(f, df), df[[var]], n_time, G, delta)
    }
    fits[[paste(name, method)]] <<- data.frame(
      dataset = name, method = method, row = seq_len(nrow(df)),
      eblup = r$eblup, mse = mse,
      sig_u = vc["sig2_u", "estimate"], sig_v = vc["sig2_v", "estimate"], rho = vc["rho", "estimate"],
      se_sig_u = vc["sig2_u", "std.error"], se_sig_v = vc["sig2_v", "std.error"],
      se_rho = vc["rho", "std.error"],
      b0 = co$beta[1], b1 = co$beta[2], b2 = co$beta[3],
      se0 = co$std.error[1], se1 = co$std.error[2], se2 = co$std.error[3],
      loglike = r$fit$goodness[["loglike"]]
    )
  }
}
add("spacetime", spacetime, Y ~ X1 + X2, "Var", 11, 3)
add("panel", panel, y ~ x1 + x2, "vardir", D, nt)
write.csv(do.call(rbind, fits), file.path(dir, "rao_yu_reference.csv"), row.names = FALSE)
