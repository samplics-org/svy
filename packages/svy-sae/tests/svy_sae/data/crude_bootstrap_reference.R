# Bootstrap MSE of the crude log back-transform, exp(eblup + mse / 2), from R refits.
# Run from the repo root: Rscript tests/svy_sae/data/crude_bootstrap_reference.R
#
# Few areas with large sampling variances: with many, crude and bias-corrected estimates
# are nearly equal and the reference could not tell them apart. Each replicate is refitted
# by emdi::fh with bc_crude at the exact sigma_u^2 (see emdi_fh_transformations.R), and its
# crude estimate uses that refit's analytical MSE. Areas 13-15 are out of sample; they are
# left out under ML, where emdi's MSE for them has the bias term with the other sign.
# excess is the crude MSE minus the bias-corrected one, from the same replicates.
suppressMessages({
  library(emdi)
  library(parallel)
})
dir <- "tests/svy_sae/data"
cores <- 4
reps <- 10000

set.seed(20261223)
sim <- data.frame(area = 1:15, x = rnorm(15))
D <- runif(15, 0.1, 0.3)
sim$y <- exp(1 + 0.5 * sim$x + rnorm(15, sd = sqrt(0.3)) + rnorm(15, sd = sqrt(D)))
sim$v <- D * sim$y^2
sim[13:15, c("y", "v")] <- NA
write.csv(sim, file.path(dir, "crude_sim.csv"), row.names = FALSE, na = "")
ins <- !is.na(sim$y)
X <- cbind(1, sim$x)
D <- D[ins]
y <- log(sim$y[ins])

exact_sigmau2 <- function(y, method) {
  Xs <- X[ins, ]
  loglik <- function(s2) {
    Vi <- 1 / (s2 + D)
    XtViX <- t(Xs * Vi) %*% Xs
    r <- y - Xs %*% solve(XtViX, t(Xs * Vi) %*% y)
    ll <- -0.5 * (sum(log(s2 + D)) + sum(r^2 * Vi))
    if (method == "reml") ll <- ll - 0.5 * as.numeric(determinant(XtViX)$modulus)
    ll
  }
  optimize(loglik, c(0, 5 * var(y)), maximum = TRUE, tol = 1e-14)$maximum
}

refit <- function(yt, method) {
  s2 <- exact_sigmau2(yt, method)
  d <- sim
  d$y[ins] <- exp(yt)
  d$v[ins] <- D * exp(yt)^2
  # emdi warns that sigma_u^2 is at the limit of the interval, which is the point here.
  fit <- suppressWarnings(suppressMessages(emdi::fh(
    fixed = y ~ x, vardir = "v", combined_data = d, domains = "area", method = method,
    transformation = "log", backtransformation = "bc_crude", MSE = TRUE,
    interval = c(max(0, s2 - 1e-10), s2 + 1e-10)
  )))
  list(beta = fit$model$coefficients$coefficients, s2 = s2,
       crude = fit$ind$FH[match(sim$area, fit$ind$Domain)])
}

bootstrap <- function(method) {
  rows <- if (method == "reml") rep(TRUE, 15) else ins
  fit <- refit(y, method)
  mu <- as.numeric(X %*% fit$beta)
  one <- function(b) {
    set.seed(b)  # per replicate, so the result does not depend on the number of cores
    theta <- mu + rnorm(15, sd = sqrt(fit$s2))
    yt <- theta[ins] + rnorm(sum(ins), sd = sqrt(D))
    f <- refit(yt, method)
    gamma <- f$s2 / (f$s2 + D)
    eblup <- as.numeric(X %*% f$beta)
    eblup[ins] <- gamma * yt + (1 - gamma) * eblup[ins]
    s2 <- rep(f$s2, 15)
    s2[ins] <- gamma * D
    c(f$crude[rows] - exp(theta[rows]), exp(eblup + s2 / 2)[rows] - exp(theta[rows]))^2
  }
  sq <- do.call(rbind, mclapply(seq_len(reps), one, mc.cores = cores))
  k <- sum(rows)
  crude <- sq[, 1:k]
  excess <- crude - sq[, k + 1:k]
  se <- function(d) apply(d, 2, sd) / sqrt(reps)
  data.frame(method = method, area = sim$area[rows], out_of_sample = !ins[rows], sigmau2 = fit$s2,
             mse = colMeans(crude), mse_se = se(crude),
             excess = colMeans(excess), excess_se = se(excess), reps = reps)
}

out <- rbind(bootstrap("reml"), bootstrap("ml"))
write.csv(out, file.path(dir, "crude_bootstrap_reference.csv"), row.names = FALSE)
