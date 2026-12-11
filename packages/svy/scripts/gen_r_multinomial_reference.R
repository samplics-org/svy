# scripts/gen_r_multinomial_reference.R
#
# Regenerate the R references of tests/svy/glm/test_glm_multinomial_parity.py:
#   tests/svy/glm/multinomial_r_reference.json
#   tests/test_data/multinomial_api_stata_10122026.csv (the rows scripts/gen_stata_multinomial_reference.do fits)
#
# survey has no design-based multinomial logit. Point estimates: Newton on the analytic score and
# Hessian (as packages/svy-rs/tests/golden/multinomial_r.R), checked against nnet::multinom.
# Covariance: the analytic influence functions through svyrecvar on the design, or the replicate
# refits through svrVar. Rows missing avg.ed get weight zero on the full design, as subset() keeps
# the strata's PSU counts. t tests use the design df with no coefficient subtracted, as Stata's
# svy: mlogit, counted over the domain as svy and R's subset() count it.
# The replicate designs come from tests/test_data/ordinal_api_rep_10122026.csv.
#
# Run from packages/svy:  Rscript scripts/gen_r_multinomial_reference.R
# Needs R with survey (4.5 when recorded), nnet and jsonlite.

suppressMessages({
  library(survey)
  library(nnet)
  library(jsonlite)
})
data(api)

prep <- function(d) {
  d$mealcat3 <- cut(d$meals, c(-1, 33, 66, 100), labels = FALSE)
  d$mealcat4 <- cut(d$meals, c(-1, 25, 50, 75, 100), labels = FALSE)
  d
}
apisrs <- prep(apisrs)
apistrat <- prep(apistrat)
apiclus1 <- prep(apiclus1)
apiclus2 <- prep(apiclus2)

# Params stacked by non-base level in code order, each block the columns of X.
# `cut` (n x J, base first, TRUE = level held at probability 0) gives a separated fit's limit,
# its `drop` params fixed at 0.
mlogit <- function(X, y, levels, base, w, cut = NULL, drop = integer(0)) {
  k <- ncol(X); lev <- setdiff(levels, base); q <- length(lev)
  Y <- sapply(lev, function(l) as.numeric(y == l))
  th <- rep(0, k * q)
  keep <- setdiff(seq_len(k * q), drop)
  probs <- function(th) {
    E <- X %*% matrix(th, k, q)
    E <- cbind(0, E)
    if (!is.null(cut)) E[cut] <- -Inf
    E <- E - apply(E, 1, max)
    P <- exp(E)
    P / rowSums(P)
  }
  deriv <- function(th) {
    P <- probs(th)[, -1, drop = FALSE]
    R <- Y - P
    H <- matrix(0, k * q, k * q)
    for (e in 1:q) for (f in 1:q) {
      cc <- w * (P[, e] * (e == f) - P[, e] * P[, f])
      H[(e - 1) * k + 1:k, (f - 1) * k + 1:k] <- -crossprod(X * cc, X)
    }
    U <- do.call(cbind, lapply(1:q, function(e) X * (w * R[, e])))
    list(g = colSums(U)[keep], H = H[keep, keep], U = U[, keep, drop = FALSE])
  }
  for (it in 1:200) {
    dd <- deriv(th)
    step <- solve(-dd$H, dd$g)
    th[keep] <- th[keep] + step
    if (max(abs(step)) < 1e-15 * (1 + max(abs(th)))) break
  }
  dd <- deriv(th)
  P <- probs(th)
  obs <- match(y, c(base, lev))
  lp <- log(P[cbind(seq_along(y), obs)])
  names(th) <- as.vector(outer(colnames(X), lev, function(x, l) paste0(l, ":", x)))
  list(th = th[keep], infl = dd$U %*% solve(-dd$H),
       dev = -2 * sum(ifelse(w > 0, w * lp, 0)) * sum(w > 0) / sum(w), k = k, q = q,
       keep = keep)
}

nnet_coef <- function(X, y, levels, base, w) {
  yf <- relevel(factor(y, levels = levels), ref = as.character(base))
  m <- multinom(yf ~ X - 1, weights = w, reltol = 1e-16, abstol = 1e-300, maxit = 100000,
                trace = FALSE)
  as.vector(t(coef(m)))
}

# The model matrix of `x` on d (avg.ed missing -> 0 at weight zero), with or without the intercept.
design_matrix <- function(d, x, intercept = TRUE) {
  cols <- list()
  if (intercept) cols[["_intercept_"]] <- rep(1, nrow(d))
  for (v in x) {
    if (v == "stype") {
      cols[["stype_H"]] <- as.numeric(d$stype == "H")
      cols[["stype_M"]] <- as.numeric(d$stype == "M")
    } else {
      cols[[v]] <- ifelse(is.na(d[[v]]), 0, d[[v]])
    }
  }
  do.call(cbind, cols)
}

# Wald F on the slopes (every coefficient but the intercepts), unadjusted and adjusted.
wald <- function(b, V, idx, df) {
  q <- length(idx)
  f <- drop(b[idx] %*% solve(V[idx, idx], b[idx])) / q
  list(f = f, df_num = q, df_den = df, p = pf(f, q, df, lower.tail = FALSE),
       f_adj = f * (df - q + 1) / df, df_den_adj = df - q + 1,
       p_adj = pf(f * (df - q + 1) / df, q, df - q + 1, lower.tail = FALSE))
}

ref <- function(fit, V, df, X, term_tests, alpha = 0.05) {
  est <- fit$th
  se <- sqrt(diag(V))
  qt_ <- qt(1 - alpha / 2, df)
  cols <- rep(colnames(X), fit$q)[fit$keep]
  slopes <- which(cols != "_intercept_")
  tt <- lapply(term_tests, function(cs) {
    idx <- which(cols %in% cs)
    w <- wald(est, V, idx, df)
    list(f = w$f, df_num = w$df_num, df_den = w$df_den, p = w$p)
  })
  list(
    terms = names(est), est = unname(est), se = unname(se),
    lci = unname(est - qt_ * se), uci = unname(est + qt_ * se),
    p = unname(2 * pt(-abs(est / se), df)), df = df, deviance = fit$dev,
    wald = wald(est, V, slopes, df), term_tests = tt
  )
}

# Taylor: influence functions through svyrecvar on the full design; w zero outside the fit.
taylor <- function(design, d, y, x, levels, base, keep, intercept = TRUE, tests = list()) {
  X <- design_matrix(d, x, intercept)
  w <- weights(design) * keep
  fit <- mlogit(X, d[[y]], levels, base, w)
  # nnet's BFGS stops ~3e-6 short on the unscaled meals; Stata confirms the Newton fit.
  stopifnot(max(abs(fit$th - nnet_coef(X, d[[y]], levels, base, w))) < 1e-5)
  V <- svyrecvar(fit$infl, design$cluster, design$strata, design$fpc,
                 postStrata = design$postStrata)
  # The domain's df, as svy and R's subset() count it; Stata's subpop() keeps the full design's.
  ref(fit, V, degf(subset(design, keep > 0)), X, tests)
}

# Replication: refits under each replicate weight, spread by svrVar.
replicate <- function(design, d, y, x, levels, base, keep, tests = list(), df = degf(design)) {
  X <- design_matrix(d, x)
  w <- weights(design, "sampling") * keep
  fit <- mlogit(X, d[[y]], levels, base, w)
  reps <- apply(weights(design, "analysis") * keep, 2,
                function(rw) mlogit(X, d[[y]], levels, base, rw)$th)
  V <- svrVar(t(reps), design$scale, design$rscales, mse = design$mse, coef = fit$th)
  ref(fit, unclass(V), df, X, tests)
}

X3 <- c("avg.ed", "mobility", "stype")
TESTS <- list(avg.ed = "avg.ed", stype = c("stype_H", "stype_M"))

srs <- svydesign(id = ~1, weights = ~pw, fpc = ~fpc, data = apisrs)
strat <- svydesign(id = ~1, strata = ~stype, weights = ~pw, fpc = ~fpc, data = apistrat)
clus1 <- svydesign(id = ~dnum, weights = ~pw, fpc = ~fpc, data = apiclus1)
clus2 <- svydesign(id = ~dnum + snum, weights = ~pw, data = apiclus2)
pop_types <- data.frame(stype = c("E", "H", "M"), Freq = c(4421, 755, 1018))
pop_schwide <- data.frame(sch.wide = c("No", "Yes"), Freq = c(1000, 5194))
ps <- postStratify(clus1, ~stype, pop_types)
raked <- rake(clus1, list(~stype, ~sch.wide), list(pop_types, pop_schwide),
              control = list(epsilon = 1e-12, maxit = 200))

rep_rows <- read.csv("tests/test_data/ordinal_api_rep_10122026.csv")
rep_rows$mealcat3 <- cut(rep_rows$meals, c(-1, 33, 66, 100), labels = FALSE)
jk_rows <- rep_rows[rep_rows$design == "jk1", ]
brr_rows <- rep_rows[rep_rows$design == "brr", ]
jk1 <- svrepdesign(data = jk_rows, repweights = jk_rows[, paste0("jk", 1:15)], weights = ~pw,
                   type = "JK1", scale = 14 / 15)
brr_cols <- grep("^brr", names(brr_rows), value = TRUE)
brr <- svrepdesign(data = brr_rows, repweights = brr_rows[, brr_cols], weights = ~pw,
                   type = "BRR")

has <- function(d) as.numeric(!is.na(d$avg.ed))
m3 <- function(design, d, keep = has(d), ...) taylor(design, d, "mealcat3", X3, 1:3, 1, keep,
                                                     tests = TESTS, ...)

out <- list(
  srs = m3(srs, apisrs),
  strat = m3(strat, apistrat),
  clus1 = m3(clus1, apiclus1),
  clus2 = m3(clus2, apiclus2),
  where = m3(clus1, apiclus1, keep = has(apiclus1) * (apiclus1$sch.wide == "Yes")),
  ps = m3(ps, apiclus1),
  raked = m3(raked, apiclus1),
  base3 = taylor(clus1, apiclus1, "mealcat3", X3, 1:3, 3, has(apiclus1), tests = TESTS),
  noint = taylor(clus1, apiclus1, "mealcat3", X3, 1:3, 1, has(apiclus1), intercept = FALSE,
                 tests = TESTS),
  j4 = taylor(clus1, apiclus1, "mealcat4", c("avg.ed", "mobility"), 1:4, 1, has(apiclus1),
              tests = list(avg.ed = "avg.ed")),
  stype = taylor(clus1, apiclus1, "stype", c("avg.ed", "mobility", "meals"), c("E", "H", "M"),
                 "E", has(apiclus1), tests = list(meals = "meals")),
  jk1 = replicate(jk1, jk_rows, "mealcat3", X3, 1:3, 1, has(jk_rows), TESTS),
  # Stata and svy take a BRR design's df as n_reps - 1 when none is given; R's degf is 51.
  brr = replicate(brr, brr_rows, "mealcat3", X3, 1:3, 1, has(brr_rows), TESTS,
                  df = length(brr_cols) - 1)
)
out$brr$n_reps <- length(brr_cols)

# Separation, as the limit of the fit: no H school at level 3 leaves 3:stype_H at -infinity; none at the base level 1 sends both
# stype_H coefficients to +infinity, their difference identified (kept as 3:stype_H here).
separated <- function(cut_level, drop) {
  d <- apiclus1
  d$ys <- ifelse(d$stype == "H" & d$mealcat3 == cut_level, 2, d$mealcat3)
  X <- design_matrix(d, X3)
  cut <- cbind(FALSE, FALSE, FALSE)[rep(1, nrow(d)), ]
  cut[, cut_level] <- d$stype == "H"
  fit <- mlogit(X, d$ys, 1:3, 1, weights(clus1) * has(d), cut = cut, drop = drop)
  V <- svyrecvar(fit$infl, clus1$cluster, clus1$strata, clus1$fpc)
  r <- ref(fit, V, degf(subset(clus1, has(d) > 0)), X, list())
  r[c("terms", "est", "se", "lci", "uci", "p", "df")]
}
out$sep_nonbase <- separated(3, drop = 9)
out$sep_base <- separated(1, drop = 4)
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "tests/svy/glm/multinomial_r_reference.json")

stata <- function(d, design) {
  data.frame(design = design, snum = d$snum, stype = d$stype, dnum = d$dnum, pw = d$pw,
             fpc = if (is.null(d$fpc)) NA else d$fpc, sch_wide = d$sch.wide,
             mealcat3 = d$mealcat3, mealcat4 = d$mealcat4, avg_ed = d$avg.ed,
             mobility = d$mobility, meals = d$meals)
}
write.csv(rbind(stata(apisrs, "srs"), stata(apistrat, "strat"), stata(apiclus1, "clus1"),
                stata(apiclus2, "clus2")),
          "tests/test_data/multinomial_api_stata_10122026.csv", row.names = FALSE, na = "")
