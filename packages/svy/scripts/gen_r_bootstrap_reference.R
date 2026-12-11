# scripts/gen_r_bootstrap_reference.R
#
# Regenerate the R references of tests/svy/glm/test_glm_bootstrap_parity.py:
#   tests/svy/glm/bootstrap_r_reference.json
#   tests/test_data/glm_api_bootstrap_11122026.csv (the rows and their bootstrap replicate weights)
#
# One model per glm method on apiclus1, x = avg.ed + mobility, under Rao-Wu bootstrap weights
# drawn once here (seed below) and exported, so svy fits on the very same columns. No factor
# among the predictors: resampling 15 districts empties school type by outcome cells, and a
# separated replicate has no finite refit to compare.
# The design is rebuilt from those columns at svy's defaults: scale 1 / B, spread around the
# replicate mean, B - 1 degrees of freedom.
# continuous, binary, count: svyglm, replicates refit by svyglm.svyrep.design.
# ordinal: svyolr, replicates refit at the full fit's control (svyolr.svyrep.design refits at
# polr's default tolerance), as scripts/gen_r_ordinal_reference.R.
# multinomial: Newton on the analytic score and Hessian for the full fit and each replicate,
# as scripts/gen_r_multinomial_reference.R; survey has no design-based multinomial logit.
#
# Run from packages/svy:  Rscript scripts/gen_r_bootstrap_reference.R
# Needs R with survey (4.5 when recorded) and jsonlite.

suppressMessages({
  library(survey)
  library(jsonlite)
})
data(api)

B <- 50
set.seed(20261211)
drawn <- as.svrepdesign(svydesign(id = ~dnum, weights = ~pw, data = apiclus1),
                        type = "subbootstrap", replicates = B)
bw <- weights(drawn, "analysis")
colnames(bw) <- paste0("bs", seq_len(B))

keep <- c("snum", "dnum", "pw", "meals", "avg.ed", "mobility", "api00", "awards", "enroll")
rows <- cbind(apiclus1[, keep], bw)
write.csv(rows, "tests/test_data/glm_api_bootstrap_11122026.csv", row.names = FALSE, na = "")

d <- rows[!is.na(rows$avg.ed), ]
d$award <- as.numeric(d$awards == "Yes")
d$mealcat <- factor(cut(d$meals, c(-1, 25, 50, 75, 100), labels = FALSE))
d$mealcat3 <- cut(d$meals, c(-1, 33, 66, 100), labels = FALSE)
des <- svrepdesign(data = d, repweights = d[, colnames(bw)], weights = ~pw, type = "bootstrap",
                   scale = 1 / B, rscales = rep(1, B), mse = FALSE, combined.weights = TRUE,
                   degf = B - 1)

ref <- function(terms, est, V, df, alpha = 0.05) {
  se <- sqrt(diag(V))
  q <- qt(1 - alpha / 2, df)
  list(terms = terms, est = unname(est), se = unname(se), lci = unname(est - q * se),
       uci = unname(est + q * se), p = unname(2 * pt(-abs(est / se), df)), df = df)
}

glm_ref <- function(formula, family) {
  f <- svyglm(formula, des, family = family, control = glm.control(epsilon = 1e-14, maxit = 200))
  ref(names(coef(f)), coef(f), vcov(f), f$df.residual)
}

olr_ref <- function() {
  form <- mealcat ~ avg.ed + mobility
  ctl <- list(reltol = 0, maxit = 10000, ndeps = rep(1e-5, 5))
  f <- svyolr(form, des, method = "logistic", control = ctl)
  start <- c(f$coefficients, f$zeta)
  betas <- apply(weights(des, "analysis"), 2, function(w) {
    environment(form) <- environment()
    m <- suppressWarnings(MASS::polr(form, data = d, weights = w, method = "logistic",
                                     start = start, control = ctl, Hess = FALSE, model = FALSE))
    c(m$coefficients, m$zeta)
  })
  V <- svrVar(t(betas), des$scale, des$rscales, mse = des$mse, coef = start)
  ref(names(start), start, unclass(V), f$df.residual)
}

# Params stacked by non-base level, each block the columns of X; level 1 is the base.
mlogit <- function(X, y, w) {
  k <- ncol(X)
  lev <- sort(unique(y))[-1]
  q <- length(lev)
  Y <- sapply(lev, function(l) as.numeric(y == l))
  th <- rep(0, k * q)
  for (it in 1:200) {
    E <- cbind(0, X %*% matrix(th, k, q))
    P <- exp(E - apply(E, 1, max))
    P <- (P / rowSums(P))[, -1, drop = FALSE]
    H <- matrix(0, k * q, k * q)
    for (e in 1:q) for (f in 1:q) {
      cc <- w * (P[, e] * (e == f) - P[, e] * P[, f])
      H[(e - 1) * k + 1:k, (f - 1) * k + 1:k] <- crossprod(X * cc, X)
    }
    g <- as.vector(crossprod(X, w * (Y - P)))
    step <- solve(H, g)
    th <- th + step
    if (max(abs(step)) < 1e-15 * (1 + max(abs(th)))) break
  }
  names(th) <- as.vector(outer(colnames(X), lev, function(x, l) paste0(l, ":", x)))
  th
}

mlogit_ref <- function() {
  X <- cbind(`_intercept_` = 1, avg.ed = d$avg.ed, mobility = d$mobility)
  est <- mlogit(X, d$mealcat3, d$pw)
  reps <- apply(weights(des, "analysis"), 2, function(w) mlogit(X, d$mealcat3, w))
  V <- svrVar(t(reps), des$scale, des$rscales, mse = des$mse, coef = est)
  # The design df with no coefficient subtracted, as Stata's svy: mlogit.
  ref(names(est), est, unclass(V), degf(des))
}

out <- list(
  n_reps = B,
  continuous = glm_ref(api00 ~ avg.ed + mobility, gaussian()),
  binary = glm_ref(award ~ avg.ed + mobility, quasibinomial()),
  count = glm_ref(enroll ~ avg.ed + mobility, quasipoisson()),
  ordinal = olr_ref(),
  multinomial = mlogit_ref()
)
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "tests/svy/glm/bootstrap_r_reference.json")
