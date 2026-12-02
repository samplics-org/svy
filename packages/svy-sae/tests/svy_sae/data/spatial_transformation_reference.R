# Reference values for the transformed spatial Fay-Herriot in test_fh_spatial.py.
# Run from the repo root: Rscript tests/svy_sae/data/spatial_transformation_reference.R
#
# Proportions are simulated on sae's grapes proximity. sae::eblupSFH fits each
# transformed model; the bias-corrected back-transform E[g^-1(theta) | y] uses
# theta | y ~ N(eblup, diag(M^-1)), M = (I - rho W)'(I - rho W) / sigma_u^2 + D^-1.
# The bootstrap draws SAR area effects, refits with eblupSFH and back-transforms
# each replicate; the benchmarked MSE re-estimates the direct targets each time.
suppressMessages(library(sae))
dir <- "tests/svy_sae/data"
data(grapesprox)
W <- as.matrix(grapesprox)
m <- nrow(W)

set.seed(20261101)
x1 <- rnorm(m)
x2 <- rnorm(m)
u <- solve(diag(m) - 0.6 * W, rnorm(m, sd = 0.4))
n <- sample(30:200, m, replace = TRUE)
y <- rbinom(m, n, plogis(-1 + 0.5 * x1 - 0.3 * x2 + u)) / n
# No 0 or 1, so the logit and log apply to every area.
y <- pmin(pmax(y, 0.5 / n), 1 - 0.5 / n)
sim <- data.frame(
  area_id = seq_len(m), y = y, v = y * (1 - y) / n, x1 = x1, x2 = x2,
  N = n * sample(50:150, m, replace = TRUE), group = ceiling(seq_len(m) / 28)
)
# Each area's weight in its group's direct estimate.
sim$a <- ave(sim$N, sim$group, FUN = function(s) s / sum(s))
write.csv(sim, file.path(dir, "spatial_sim.csv"), row.names = FALSE)
targets <- aggregate(cbind(target = a * y) ~ group, sim, sum)

scales <- list(
  arcsin = list(f = function(p) asin(sqrt(p)), D = sim$v / (4 * y * (1 - y))),
  logit = list(f = qlogis, D = sim$v / (y * (1 - y))^2),
  log = list(f = log, D = sim$v / y^2)
)
bc <- function(kind, mu, s2) {
  switch(kind,
    arcsin = 0.5 * (1 - cos(2 * mu) * exp(-2 * s2)),
    log = exp(mu + s2 / 2),
    logit = mapply(function(a, b) {
      integrate(function(t) plogis(t) * dnorm(t, a, sqrt(b)), -Inf, Inf, rel.tol = 1e-12)$value
    }, mu, s2)
  )
}
post_var <- function(s2u, rho, D) {
  B <- diag(m) - rho * W
  diag(solve(crossprod(B) / s2u + diag(1 / D)))
}
fit_sfh <- function(yt, D) {
  eblupSFH(yt ~ x1 + x2, D, W, method = "REML", MAXITER = 1000, PRECISION = 1e-12,
           data = data.frame(yt = yt, x1 = x1, x2 = x2, D = D))
}
ratio <- function(pred, t) {
  mean_g <- tapply(sim$a * pred, sim$group, sum)
  pred * (t / mean_g)[sim$group]
}

rows <- list()
for (kind in names(scales)) {
  s <- scales[[kind]]
  fit <- fit_sfh(s$f(y), s$D)
  mu <- as.numeric(fit$eblup)
  s2 <- post_var(fit$fit$refvar, fit$fit$spatialcorr, s$D)
  pred <- bc(kind, mu, s2)
  rows[[kind]] <- data.frame(
    transformation = kind, area_id = sim$area_id, eblup_t = mu, s2 = s2, pred = pred,
    pred_bm = ratio(pred, targets$target), sigma2u = fit$fit$refvar,
    rho = fit$fit$spatialcorr
  )
}
write.csv(do.call(rbind, rows), file.path(dir, "spatial_transformation_reference.csv"),
          row.names = FALSE)

# Bootstrap on the arcsine scale from the REML fit.
s <- scales$arcsin
fit <- fit_sfh(s$f(y), s$D)
beta <- fit$fit$estcoef$beta
s2u <- fit$fit$refvar
B_inv <- solve(diag(m) - fit$fit$spatialcorr * W)
mu <- cbind(1, x1, x2) %*% beta
reps <- 2000
sq <- sq_bm <- matrix(NA_real_, reps, m)
for (b in seq_len(reps)) {
  theta <- as.numeric(mu + B_inv %*% rnorm(m, sd = sqrt(s2u)))
  yt <- theta + rnorm(m, sd = sqrt(s$D))
  f <- fit_sfh(yt, s$D)
  pred <- bc("arcsin", as.numeric(f$eblup), post_var(f$fit$refvar, f$fit$spatialcorr, s$D))
  truth <- sin(theta)^2
  direct <- sin(pmin(pmax(yt, 0), pi / 2))^2
  sq[b, ] <- (pred - truth)^2
  sq_bm[b, ] <- (ratio(pred, tapply(sim$a * direct, sim$group, sum)) - truth)^2
}
write.csv(
  data.frame(
    area_id = sim$area_id, mse = colMeans(sq), mse_se = apply(sq, 2, sd) / sqrt(reps),
    mse_bm = colMeans(sq_bm), mse_bm_se = apply(sq_bm, 2, sd) / sqrt(reps), reps = reps
  ),
  file.path(dir, "spatial_transformation_pbmse_reference.csv"), row.names = FALSE
)
