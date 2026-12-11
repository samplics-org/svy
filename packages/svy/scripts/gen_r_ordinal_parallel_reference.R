# scripts/gen_r_ordinal_parallel_reference.R
#
# Regenerate tests/svy/glm/ordinal_parallel_r_reference.json, the R references of
# tests/svy/glm/test_glm_ordinal_parallel_parity.py (OrdinalFit.parallel_test()).
#
# Model: mealcat ~ avg.ed + mobility + stype, mealcat = meals cut at 25, 50, 75 (0 in the lowest).
# Route 2 (the one svy implements): one binary fit per cut, their influence functions side by
# side through svyrecvar, the Wald F on adjacent slope differences by hand. The influence uses
# the observed information, as svy's kernel and svyolr do; svyglm's uses the expected one, the
# same only for logit, where the script checks the two agree. A domain zeroes the weights outside
# it on the full design (subset() would drop the rows). Replication refits every cut under each
# replicate weight.
# Route 1 cross-checks the logit F of the cluster design: the cuts stacked (a school's copies in
# one cluster), svyglm(yb ~ split * (x)), regTermTest(~split:x); its denominator df is 0, so F
# only. svyglm runs at epsilon = 1e-16: its covariance uses the last IRLS pass's working weights,
# ~1e-6 off at the default.
# jk1_logit is a replicate-separation case: dropping one cluster leaves stype H on one side of a
# cut, where R's refit stops at a huge finite slope; only avg.ed and mobility are comparable.
#
# The BRR design is the one scripts/gen_r_ordinal_reference.R writes to
# tests/test_data/ordinal_api_rep_10122026.csv; run that script first if it changes.
#
# Run from packages/svy:  Rscript scripts/gen_r_ordinal_parallel_reference.R
# Needs R with survey (4.5 when recorded) and jsonlite.

suppressMessages({
  library(survey)
  library(jsonlite)
})
data(api)

prep <- function(d) {
  d$mealcat <- cut(d$meals, c(-1, 25, 50, 75, 100), labels = FALSE)
  d$rid <- seq_len(nrow(d))
  d
}
apistrat <- prep(apistrat)
apiclus1 <- prep(apiclus1)

rhs <- "avg.ed + mobility + stype"
cols <- list(avg.ed = 1, mobility = 2, stype = 3:4)  # slope positions, in model order
k <- 4
n_cuts <- 3
ctl <- glm.control(epsilon = 1e-16, maxit = 200)

# P(Y <= j) = F(kappa_j - x'beta). loglog's complement is a cloglog model in x'beta - kappa_j,
# so it is fitted on Y > j; the other links on Y <= j, whose slopes are -beta. Signs cancel in
# the slope differences. F, its density f and f' of the binary model's link:
links <- list(
  logit = list(F = plogis, f = dlogis, df = function(t) dlogis(t) * (1 - 2 * plogis(t))),
  probit = list(F = pnorm, f = dnorm, df = function(t) -t * dnorm(t)),
  cloglog = list(F = function(t) -expm1(-exp(t)), f = function(t) exp(t - exp(t)),
                 df = function(t) exp(t - exp(t)) * (1 - exp(t)))
)
glm_link <- function(link) if (link == "loglog") "cloglog" else link
cut_formula <- function(link, j) {
  lhs <- if (link == "loglog") sprintf("I(mealcat > %d)", j) else sprintf("I(mealcat <= %d)", j)
  as.formula(paste(lhs, "~", rhs))
}

# Per row: the weighted log-likelihood's first and second derivatives in the linear predictor.
derivs <- function(fit, link) {
  L <- links[[glm_link(link)]]
  t <- drop(fit$X %*% fit$coef)
  F <- L$F(t); S <- 1 - F; d <- L$f(t); g <- L$df(t)
  y <- fit$y
  # rows without weight are 0, even where F is 0 or 1
  weigh <- function(v) ifelse(fit$w > 0, fit$w * v, 0)
  list(d1 = weigh(ifelse(y == 1, d / F, -d / S)),
       d2 = weigh(ifelse(y == 1, (g * F - d^2) / F^2, -(g * S + d^2) / S^2)))
}

# glm stops where its deviance stops moving, ~1e-8 short in the score on these weights:
# Newton on the observed information finishes the fit.
# Started, as svy's kernel is, at the null model's MLE: glm's own start sends cloglog to 1e15.
fit_cut <- function(link, j, data, w, start = NULL, separated = FALSE) {
  form <- cut_formula(link, j)
  environment(form) <- environment()
  family <- quasibinomial(link = glm_link(link))
  if (is.null(start)) {
    g0 <- suppressWarnings(glm(form, data = data, weights = w, family = quasibinomial()))
    share <- sum(g0$prior.weights * g0$y) / sum(g0$prior.weights)
    start <- c(family$linkfun(share), rep(0, k))
  }
  g <- suppressWarnings(glm(form, data = data, weights = w, start = start, family = family,
                            control = ctl))
  fit <- list(coef = coef(g), X = model.matrix(g), y = g$y, w = g$prior.weights)
  for (i in 1:50) {
    r <- derivs(fit, link)
    H <- crossprod(fit$X * r$d2, fit$X)
    # A separated refit has no maximum: keep where glm stopped, as R's svyglm would.
    if (separated && rcond(H) < 1e-14) return(fit)
    step <- solve(-H, colSums(fit$X * r$d1))
    fit$coef <- fit$coef + step
    if (max(abs(step)) < 1e-14 * (1 + max(abs(fit$coef)))) return(fit)
  }
  stop("no convergence: ", link, " cut ", j)
}

# Per-row influence of one cut's fit, observed information; zero on rows outside the fit.
influence_of <- function(fit, link, n) {
  r <- derivs(fit, link)
  infl <- matrix(0, n, ncol(fit$X))
  infl[as.integer(rownames(fit$X)), ] <- (fit$X * r$d1) %*%
    solve(-crossprod(fit$X * r$d2, fit$X))
  infl
}

wald <- function(params, cov, d, idx) {
  m <- k + 1
  L <- matrix(0, (n_cuts - 1) * length(idx), n_cuts * m)
  r <- 0
  for (j in 1:(n_cuts - 1)) for (c in idx) {
    r <- r + 1
    L[r, j * m + 1 + c] <- 1
    L[r, (j - 1) * m + 1 + c] <- -1
  }
  dd <- L %*% params
  q <- nrow(L)
  f <- drop(t(dd) %*% solve(L %*% cov %*% t(L), dd)) / q
  list(df_num = q, f = f, df_den = d, p = pf(f, q, d, lower.tail = FALSE),
       f_adj = f * (d - q + 1) / d, df_den_adj = d - q + 1,
       p_adj = pf(f * (d - q + 1) / d, q, d - q + 1, lower.tail = FALSE))
}

tests <- function(params, cov, d) {
  rows <- c(list(`_all_` = 1:k), cols)
  out <- lapply(rows, function(idx) wald(params, cov, d, idx))
  c(list(term = names(rows)), lapply(setNames(nm = names(out[[1]])), function(f) {
    unname(sapply(out, `[[`, f))
  }))
}

taylor <- function(link, design, keep = TRUE) {
  data <- design$variables
  rownames(data) <- data$rid
  w <- weights(design) * keep
  fits <- lapply(1:n_cuts, function(j) fit_cut(link, j, data, w))
  infl <- do.call(cbind, lapply(fits, influence_of, link = link, n = nrow(data)))
  if (link == "logit") {
    sub <- subset(design, keep)
    for (j in 1:n_cuts) {
      s <- svyglm(cut_formula(link, j), sub, family = quasibinomial(), influence = TRUE,
                  control = ctl)
      ours <- infl[sub$variables$rid, (j - 1) * (k + 1) + 1:(k + 1)]
      stopifnot(isTRUE(all.equal(attr(s, "influence"), ours, check.attributes = FALSE,
                                 tolerance = 1e-6)))
    }
  }
  params <- unlist(lapply(fits, `[[`, "coef"))
  cov <- svyrecvar(infl, design$cluster, design$strata, design$fpc, postStrata = design$postStrata)
  tests(params, cov, degf(design))
}

replicate <- function(link, design, separated = FALSE) {
  data <- design$variables
  full <- lapply(1:n_cuts, function(j) fit_cut(link, j, data, weights(design, "sampling"))$coef)
  reps <- apply(weights(design, "analysis"), 2, function(w) {
    unlist(lapply(1:n_cuts, function(j) {
      fit_cut(link, j, data, w, start = full[[j]], separated = separated)$coef
    }))
  })
  full <- unlist(full)
  cov <- svrVar(t(reps), design$scale, design$rscales, mse = design$mse, coef = full)
  c(tests(full, cov, degf(design)), list(degf = degf(design), n_reps = ncol(reps)))
}

stacked <- function(design_data) {
  st <- do.call(rbind, lapply(1:n_cuts, function(j) {
    transform(design_data, split = factor(j), yb = as.numeric(mealcat > j))
  }))
  sdes <- svydesign(id = ~dnum, weights = ~pw, fpc = ~fpc, data = st)
  f <- svyglm(as.formula(paste("yb ~ split * (", rhs, ")")), sdes, family = quasibinomial(),
              control = ctl)
  ft <- function(terms) regTermTest(f, as.formula(paste("~", terms)), method = "Wald")$Ftest
  unname(c(ft("split:avg.ed + split:mobility + split:stype"), ft("split:avg.ed"),
           ft("split:mobility"), ft("split:stype")))
}

strat <- svydesign(id = ~1, strata = ~stype, weights = ~pw, fpc = ~fpc, data = apistrat)
clus1 <- svydesign(id = ~dnum, weights = ~pw, fpc = ~fpc, data = apiclus1)
jk1 <- as.svrepdesign(svydesign(id = ~dnum, weights = ~pw, data = apiclus1), type = "JK1")
pop_types <- data.frame(stype = c("E", "H", "M"), Freq = c(4421, 755, 1018))
pop_schwide <- data.frame(sch.wide = c("No", "Yes"), Freq = c(1000, 5194))
raked <- rake(clus1, list(~stype, ~sch.wide), list(pop_types, pop_schwide),
              control = list(epsilon = 1e-12, maxit = 200))

# As scripts/gen_r_ordinal_reference.R: within each school type, up to 4 schools in snum order
# make a pseudo-stratum, its schools alternating between two PSUs.
b <- apistrat[order(apistrat$stype, apistrat$snum), ]
b$pos <- ave(seq_len(nrow(b)), b$stype, FUN = seq_along)
b$pstr <- paste(b$stype, (b$pos - 1) %/% 4)
b$ppsu <- (b$pos - 1) %% 2
brr <- as.svrepdesign(svydesign(id = ~ppsu, strata = ~pstr, weights = ~pw, data = b, nest = TRUE),
                      type = "BRR")

out <- list(
  clus1_logit = taylor("logit", clus1),
  clus1_probit = taylor("probit", clus1),
  clus1_loglog = taylor("loglog", clus1),
  strat_cloglog = taylor("cloglog", strat),
  where_logit = taylor("logit", clus1, apiclus1$sch.wide == "Yes"),
  where_probit = taylor("probit", clus1, apiclus1$sch.wide == "Yes"),
  raked_logit = taylor("logit", raked),
  brr_logit = replicate("logit", brr),
  brr_probit = replicate("probit", brr),
  jk1_logit = replicate("logit", jk1, separated = TRUE)
)
out$clus1_logit$stacked_f <- stacked(apiclus1)
stopifnot(isTRUE(all.equal(out$clus1_logit$f, out$clus1_logit$stacked_f, tolerance = 1e-6)))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "tests/svy/glm/ordinal_parallel_r_reference.json")
