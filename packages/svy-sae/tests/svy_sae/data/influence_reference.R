# Reference for AreaLevel.influence in test_fh_influence.py.
# Run from the repo root: Rscript tests/svy_sae/data/influence_reference.R
#
# Each area is deleted in turn and the model refitted by sae::eblupFH, which
# re-estimates sigma_u^2; changes are against the fit on all areas.
suppressMessages(library(sae))
dir <- "tests/svy_sae/data"
smp <- read.csv(file.path(dir, "eusilcA_smpAgg.csv"))
pop <- read.csv(file.path(dir, "eusilcA_popAgg.csv"))
eusilc <- merge(smp, pop, by = "Domain", sort = FALSE)
sim <- read.csv(file.path(dir, "spatial_sim.csv"))

cases <- list(
  none_reml = list(d = eusilc, area = eusilc$Domain, y = eusilc$Mean, D = eusilc$Var_Mean,
                   f = ~ cash + self_empl, method = "REML", kind = "none"),
  none_ml = list(d = eusilc, area = eusilc$Domain, y = eusilc$Mean, D = eusilc$Var_Mean,
                 f = ~ cash + self_empl, method = "ML", kind = "none"),
  log_reml = list(d = eusilc, area = eusilc$Domain, y = log(eusilc$Mean),
                  D = eusilc$Var_Mean / eusilc$Mean^2, f = ~ cash + self_empl,
                  method = "REML", kind = "log"),
  arcsin_reml = list(d = sim, area = sim$area_id, y = asin(sqrt(sim$y)),
                     D = sim$v / (4 * sim$y * (1 - sim$y)), f = ~ x1 + x2,
                     method = "REML", kind = "arcsin")
)

fit <- function(cs, keep) {
  d <- cbind(cs$d[keep, ], yt = cs$y[keep], Dt = cs$D[keep])
  f <- eblupFH(update(cs$f, yt ~ .), Dt, method = cs$method, MAXITER = 1000,
               PRECISION = 1e-12, data = d)
  s2 <- f$fit$refvar
  gamma <- s2 / (s2 + cs$D[keep])
  est <- as.numeric(f$eblup)
  # Bias-corrected back-transforms: E[g^-1(T)] with T ~ N(est, gamma * D).
  pred <- switch(cs$kind,
    none = est,
    log = exp(est + gamma * cs$D[keep] / 2),
    arcsin = 0.5 * (1 - cos(2 * est) * exp(-2 * gamma * cs$D[keep]))
  )
  list(beta = f$fit$estcoef$beta, se = f$fit$estcoef$std.error, s2 = s2, pred = pred)
}

rows <- list()
for (name in names(cases)) {
  cs <- cases[[name]]
  m <- length(cs$y)
  X <- model.matrix(cs$f, cs$d)
  p <- ncol(X)
  full <- fit(cs, rep(TRUE, m))
  Vi <- 1 / (full$s2 + cs$D)
  cov <- solve(t(X * Vi) %*% X)
  h <- Vi * rowSums((X %*% cov) * X)
  r <- cs$y - X %*% full$beta
  cooks <- as.numeric(r^2 * Vi * h / (p * (1 - h)^2))
  for (i in seq_len(m)) {
    keep <- seq_len(m) != i
    del <- fit(cs, keep)
    delta <- del$beta - full$beta
    change <- del$pred - full$pred[keep]
    j <- which.max(abs(change))
    dfbetas <- delta / full$se
    rows[[length(rows) + 1]] <- data.frame(
      case = name, area = as.character(cs$area[i]), cooks_d = cooks[i],
      cooks_d_refit = as.numeric(t(delta) %*% solve(cov, delta)) / p,
      sigma_u2_change = del$s2 - full$s2,
      dfbetas_0 = dfbetas[1], dfbetas_1 = dfbetas[2], dfbetas_2 = dfbetas[3],
      max_pred_change = change[j], max_pred_change_area = as.character(cs$area[keep][j])
    )
  }
}
write.csv(do.call(rbind, rows), file.path(dir, "influence_reference.csv"), row.names = FALSE)
