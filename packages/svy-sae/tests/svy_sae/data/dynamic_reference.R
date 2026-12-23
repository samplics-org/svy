# Reference values for test_fh_dynamic.py, from sae2 1.2-2 (eblupDyn).
# Run from the repo root, after rao_yu_reference.R:
#   Rscript tests/svy_sae/data/dynamic_reference.R
#
# Two panels: the stationary one of rao_yu_reference.R (60 x 5) and a random walk (40 x 6).
# rho is estimated, or fixed at 1. PRECISION is tightened so the references sit at the optimum.
# With rho fixed, sae2's MSE and standard errors still count it as estimated, so those come
# from the full covariance matrix of all areas and periods below.
# Under ML, sae2's MSE lacks the term for the bias of the variance estimates, added here.
suppressMessages(library(sae2))
dir <- "tests/svy_sae/data"
source(file.path(dir, "temporal_ml_bias.R"))

set.seed(20261223)
D <- 40; nt <- 6
v <- rnorm(D, 0, 1.2)
walk <- apply(cbind(0, matrix(rnorm(D * (nt - 1), 0, 0.7), D)), 1, cumsum)
walk_panel <- data.frame(area = rep(seq_len(D), each = nt), time = rep(seq_len(nt), D),
                         x1 = rnorm(D * nt, 10, 2), x2 = runif(D * nt),
                         vardir = runif(D * nt, 0.3, 1.5))
walk_panel$y <- with(walk_panel, 5 + 0.8 * x1 - 2 * x2 + rep(v, each = nt) + as.vector(walk) +
                       rnorm(D * nt, 0, sqrt(vardir)))
write.csv(walk_panel, file.path(dir, "random_walk_panel.csv"), row.names = FALSE)

panels <- list(rao_yu_panel = read.csv(file.path(dir, "rao_yu_panel.csv")),
               random_walk_panel = walk_panel)

known_rho <- function(df, s2u, s2v, method) {
  T <- length(unique(df$time)); m <- nrow(df) / T
  X <- cbind(1, df$x1, df$x2)
  steps <- outer(seq_len(T), seq_len(T), pmin) - 1
  Z <- list(kronecker(diag(m), steps), kronecker(diag(m), matrix(1, T, T)))
  G <- s2u * Z[[1]] + s2v * Z[[2]]
  V <- G + diag(df$vardir)
  Vi <- solve(V)
  Q <- solve(t(X) %*% Vi %*% X)
  P <- if (method == "REML") Vi - Vi %*% X %*% Q %*% t(X) %*% Vi else Vi
  info_inv <- solve(outer(1:2, 1:2, Vectorize(function(i, j) {
    sum(diag(P %*% Z[[i]] %*% P %*% Z[[j]])) / 2
  })))
  B <- G %*% Vi
  dB <- lapply(Z, function(Zi) Zi %*% Vi - B %*% Zi %*% Vi)
  R <- X - B %*% X
  mse <- diag(G - B %*% G) + diag(R %*% Q %*% t(R))
  for (i in 1:2) for (j in 1:2) {
    mse <- mse + 2 * info_inv[i, j] * diag(dB[[i]] %*% V %*% t(dB[[j]]))
  }
  list(mse = mse, se = sqrt(diag(info_inv)))
}

rows <- list()
for (name in names(panels)) for (method in c("REML", "ML")) for (fixed in c(FALSE, TRUE)) {
  df <- panels[[name]]
  more <- if (fixed) list(rho = 1, rho.fixed = TRUE) else list()
  f <- do.call(eblupDyn, c(list(
    y ~ x1 + x2, D = length(unique(df$area)), TI = length(unique(df$time)),
    vardir = diag(df$vardir), method = method, MAXITER = 1000, PRECISION = 1e-10, data = df
  ), more))
  stopifnot(f$fit$convergence)
  vc <- f$fit$estvarcomp
  co <- f$fit$estcoef
  mse <- f$eblup.mse
  se <- vc[c("sig2_u", "sig2_v", "rho"), "std.error"]
  if (fixed) {
    known <- known_rho(df, vc["sig2_u", "estimate"], vc["sig2_v", "estimate"], method)
    mse <- known$mse
    se <- c(known$se, NA)
  }
  if (method == "ML") {
    T <- length(unique(df$time))
    G <- function(d) {
      rho <- if (fixed) 1 else d[3]
      L <- outer(seq_len(T), seq_len(T), function(s, t) (t > 1 & s >= t) * rho^pmax(s - t, 0))
      d[1] * L %*% t(L) + d[2] * outer(rho^(seq_len(T) - 1), rho^(seq_len(T) - 1))
    }
    delta <- vc[c("sig2_u", "sig2_v", if (!fixed) "rho"), "estimate"]
    mse <- mse + ml_bias_term(cbind(1, df$x1, df$x2), df$vardir, T, G, delta)
  }
  rows[[length(rows) + 1]] <- data.frame(
    dataset = name, method = method, rho_fixed = fixed, row = seq_len(nrow(df)),
    eblup = f$eblup, mse = mse,
    sig_u = vc["sig2_u", "estimate"], sig_v = vc["sig2_v", "estimate"], rho = vc["rho", "estimate"],
    se_sig_u = se[1], se_sig_v = se[2], se_rho = se[3],
    b0 = co$beta[1], b1 = co$beta[2], b2 = co$beta[3],
    se0 = co$std.error[1], se1 = co$std.error[2], se2 = co$std.error[3],
    loglike = f$fit$goodness[["loglike"]]
  )
}
write.csv(do.call(rbind, rows), file.path(dir, "dynamic_reference.csv"), row.names = FALSE, na = "")
