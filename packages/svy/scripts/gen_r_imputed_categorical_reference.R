# scripts/gen_r_imputed_categorical_reference.R
#
# Regenerate the R reference of tests/svy/imputation/test_imputed_categorical.py:
#   tests/svy/imputation/imputed_categorical_r_reference.json
#
# Each test or table is run on every imputation with survey and combined by mitools::MIcombine
# (estimates and total covariance). The degrees of freedom of Barnard and Rubin (1999) are written
# out here, as MIcombine's leave a factor 1 + 1/M out of the observed-data ones. So are the two
# tests MIcombine does not give: the joint F of Li, Raghunathan and Rubin (1991), and the
# Rao-Scott test of the averaged proportions, whose generalized design effects come from the
# log odds ratios of the table and MIcombine's covariance. Both are first checked on one
# imputation against svyranktest() and svychisq().
#
# Run from packages/svy:  Rscript scripts/gen_r_imputed_categorical_reference.R
# Needs R with survey (4.5 when recorded), mitools and jsonlite.

suppressMessages({
  library(survey)
  library(mitools)
  library(jsonlite)
})
d <- read.csv("tests/test_data/plausible_values_24122026.csv")
names(d)[names(d) == "g"] <- "grp"  # survey fails on replicate weights when a column is named g
d$third <- 1 + floor(10 * d$x) %% 4 %% 3
taylor <- svydesign(ids = ~psu, strata = ~st, weights = ~w, data = d, nest = TRUE)
jackknife <- as.svrepdesign(taylor, type = "JKn", mse = FALSE)
M <- 5

imputation <- function(design, i) {
  pv <- d[[paste0("pv", i)]]
  update(design, pv = pv, hi = d[[paste0("hi", i)]], band = 1 + (pv > 480) + (pv > 540))
}
each <- function(f, design = taylor) lapply(1:M, function(i) f(imputation(design, i)))
barnard_rubin <- function(lambda, complete) {
  1 / (lambda^2 / (M - 1) + (complete + 3) / ((complete + 1) * complete * (1 - lambda)))
}
combine <- function(est, var, complete) {
  r <- MIcombine(est, var)
  total <- diag(as.matrix(vcov(r)))
  within <- Reduce(`+`, lapply(var, function(v) diag(as.matrix(v)))) / M
  lambda <- 1 - within / total
  df <- barnard_rubin(lambda, complete)
  list(
    est = unname(coef(r)), se = unname(sqrt(total)), df = unname(df),
    fmi = unname(lambda + (1 - lambda) * 2 / (df + 3))
  )
}

# A t-test or two-group rank test: the difference, and its SE from the t statistic.
two_groups <- function(test, design = taylor) {
  runs <- each(test, design)
  est <- lapply(runs, function(r) unname(r$estimate[length(r$estimate)]))
  var <- Map(function(r, e) matrix((e / unname(r$statistic))^2), runs, est)
  combine(est, var, min(sapply(runs, function(r) r$parameter)))
}
means <- function(formula, by, complete, design = taylor) {
  runs <- each(function(x) svyby(formula, by, x, svymean), design)
  combine(lapply(runs, coef), lapply(runs, function(r) diag(SE(r)^2)), complete)
}

# The rank test of several groups: mean rank scores by regression, against svyranktest's own F.
rank_effects <- function(x) {
  v <- x$variables
  w <- weights(x, "sampling")
  at <- order(v$pv)
  score <- numeric(length(at))
  score[at] <- ave(cumsum(w[at]) - w[at] / 2, v$pv[at]) / sum(w)
  fit <- svyglm(score ~ factor(third), update(x, score = score))
  b <- coef(fit)[-1]
  cov <- vcov(fit)[-1, -1]
  # survey returns the chi-square as `parameter` and its df as `statistic`.
  own <- svyranktest(pv ~ factor(third), x, test = "KruskalWallis")
  stopifnot(all.equal(drop(b %*% solve(cov, b)), own$parameter[[1]], tolerance = 1e-8))
  list(b = b, v = cov)
}
joint <- function(runs) {
  q <- sapply(runs, `[[`, "b")
  within <- Reduce(`+`, lapply(runs, `[[`, "v")) / M
  k <- nrow(q)
  increase <- (1 + 1 / M) * sum(diag(cov(t(q)) %*% solve(within))) / k
  b <- rowMeans(q)
  list(f = drop(b %*% solve(within, b)) / k / (1 + increase), increase = increase)
}

# The generalized design effects of a table: the covariance of its log odds ratios against that
# of a simple random sample. p is by column, as interaction() orders the cells.
design_effects <- function(p, v, nr, nc, n) {
  cell <- function(r, c) (c - 1) * nr + r
  k <- sapply(seq_len((nr - 1) * (nc - 1)), function(j) {
    r <- (j - 1) %% (nr - 1) + 1
    c <- (j - 1) %/% (nr - 1) + 1
    x <- numeric(nr * nc)
    x[c(cell(r, c), cell(nr, nc))] <- 1
    x[c(cell(r, nc), cell(nr, c))] <- -1
    x / p
  })
  srs <- (diag(p) - outer(p, p)) / n
  Re(eigen(solve(t(k) %*% srs %*% k, t(k) %*% v %*% k))$values)
}
rao_scott <- function(p, v, nr, nc, n) {
  m <- matrix(p, nr)
  e <- outer(rowSums(m), colSums(m))
  x2 <- n * sum((m - e)^2 / e)
  d <- design_effects(p, v, nr, nc, n)
  list(chisq = x2, p_chisq = pchisq(x2 / mean(d), length(d), lower.tail = FALSE),
    f = x2 / sum(d), df_num = sum(d)^2 / sum(d^2), sum = sum(d))
}
table_of <- function(rows, cols, design = taylor) {
  f <- as.formula(sprintf("~interaction(factor(%s), factor(%s))", rows, cols))
  complete <- degf(design)
  shares <- each(function(x) svymean(f, x), design)
  size <- c(length(unique(imputation(design, 1)$variables[[rows]])),
    length(unique(imputation(design, 1)$variables[[cols]])))
  one <- rao_scott(coef(shares[[1]]), vcov(shares[[1]]), size[1], size[2], nrow(d))
  own <- svychisq(as.formula(paste0("~", rows, "+", cols)), imputation(design, 1))
  stopifnot(all.equal(c(one$f, one$df_num), unname(c(own$statistic, own$parameter[1])),
    tolerance = 1e-8))
  r <- MIcombine(lapply(shares, coef), lapply(shares, vcov))
  total <- as.matrix(vcov(r))
  within <- Reduce(`+`, lapply(shares, vcov)) / M
  test <- rao_scott(coef(r), total, size[1], size[2], nrow(d))
  # The missing information of the summed design effects.
  lambda <- 1 - sum(design_effects(coef(r), within, size[1], size[2], nrow(d))) / test$sum
  test$df_den <- barnard_rubin(lambda, complete) * test$df_num
  totals <- each(function(x) svytotal(f, x), design)
  list(
    shares = combine(lapply(shares, coef), lapply(shares, vcov), complete),
    totals = combine(lapply(totals, coef), lapply(totals, vcov), complete),
    test = test[names(test) != "sum"]
  )
}

out <- list(
  ttest = two_groups(function(x) svyttest(pv ~ factor(grp), x)),
  ttest_means = means(~pv, ~grp, degf(taylor) - 1),
  ttest_group = two_groups(function(x) svyttest(x ~ factor(hi), x)),
  ttest_one_sample = two_groups(function(x) svyttest(I(pv - 500) ~ 0, x)),
  ttest_paired = two_groups(function(x) svyttest(I(pv - 100 * x) ~ 0, x)),
  ttest_domain = two_groups(function(x) svyttest(pv ~ factor(grp), subset(x, hi == 1))),
  ttest_jackknife = two_groups(function(x) svyttest(pv ~ factor(grp), x), jackknife),
  rank = two_groups(function(x) svyranktest(pv ~ grp, x)),
  rank_group = two_groups(function(x) svyranktest(x ~ hi, x)),
  rank_normal = two_groups(function(x) svyranktest(pv ~ grp, x, test = "vanderWaerden")),
  rank_median = two_groups(function(x) svyranktest(pv ~ grp, x, test = "median")),
  rank_jackknife = two_groups(function(x) svyranktest(pv ~ grp, x), jackknife),
  rank_several = joint(each(rank_effects)),
  table = table_of("grp", "hi"),
  table_larger = table_of("third", "band"),
  table_jackknife = table_of("third", "band", jackknife)
)
write_json(out, "tests/svy/imputation/imputed_categorical_r_reference.json",
  digits = NA, auto_unbox = FALSE, pretty = TRUE
)
