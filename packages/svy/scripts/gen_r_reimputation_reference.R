# scripts/gen_r_reimputation_reference.R
#
# Regenerate the R reference of tests/svy/imputation/test_reimputed_estimates.py and
# test_reimputed_analyses.py:
#   tests/svy/imputation/reimputation_r_reference.json
#
# survey::withReplicates computes each estimate again under every replicate weight, imputing the
# missing values again with that weight. The imputations are written out below: weighted means and
# ratios by cell, lm() predictions, and for a random imputation the donor (or residual) whose share
# of the cell's weight reaches the row's own random number, kept in the data.
#
# Models are refitted with lm(), glm(), MASS::polr() and nnet::multinom(). As in svyranktest(), a
# rank test totals the influence of each group's mean score with the replicate weights; the scores
# of the values imputed again come from the full sample's ranks. The Rao-Scott test takes its
# generalized design effects from the log odds ratios of the table.
#
# Run from packages/svy:  Rscript scripts/gen_r_reimputation_reference.R
# Needs R with survey (4.5 when recorded), MASS, nnet and jsonlite.

suppressMessages({
  library(survey)
  library(jsonlite)
})
d <- read.csv("tests/test_data/imputation_24122026.csv")
jackknife <- as.svrepdesign(
  svydesign(ids = ~psu, strata = ~st, weights = ~w, data = d),
  type = "JKn"
)
bootstrap <- svrepdesign(
  weights = ~w, repweights = "b[0-9]+", type = "other", scale = 1 / 20, rscales = 1,
  combined.weights = TRUE, data = d
)

missing <- is.na(d$y)
by_g <- function(values, f) {
  for (k in unique(d$g)) {
    to <- missing & d$g == k
    values[to] <- f(which(!missing & d$g == k), which(to))
  }
  values
}
drawn <- function(values, w, u) {
  o <- order(values)
  share <- cumsum(w[o]) / sum(w)
  sapply(u, function(v) values[o][which(share > v)[1]])
}
mean_by_g <- function(w) by_g(d$y, function(r, to) weighted.mean(d$y[r], w[r]))
ratio_by_g <- function(w) by_g(d$y, function(r, to) sum(w[r] * d$y[r]) / sum(w[r] * d$x[r]) * d$x[to])
hotdeck <- function(w) by_g(d$y, function(r, to) drawn(d$y[r], w[r], d$u1[to]))
regression <- function(w, e = factor(d$g)) {
  frame <- data.frame(y = d$y, x = d$x, e = e, w = w)
  fit <- lm(y ~ x * e, frame, weights = w)
  prediction <- predict(fit, frame)
  list(values = ifelse(missing, prediction, d$y), residual = d$y - prediction)
}
regression_by_g <- function(w) {
  by_g(d$y, function(r, to) {
    fit <- lm(y ~ x, data.frame(y = d$y[r], x = d$x[r], w = w[r]), weights = w)
    predict(fit, d[to, ])
  })
}
random_regression <- function(w) {
  fit <- regression(w)
  fit$values[missing] <- fit$values[missing] +
    drawn(fit$residual[!missing], w[!missing], d$u1[missing])
  fit$values
}
# With a jackknife, a value drawn at random moves as its expected value does.
hotdeck_moved <- function(w) hotdeck(d$w) + mean_by_g(w) - mean_by_g(d$w)
random_regression_moved <- function(w) {
  random_regression(d$w) + regression(w)$values - regression(d$w)$values
}
e_completed <- function(w) {
  e <- d$e
  for (k in unique(d$g)) {
    r <- !is.na(d$e) & d$g == k
    to <- is.na(d$e) & d$g == k
    e[to] <- drawn(d$e[r], w[r], d$u2[to])
  }
  e
}
in_turn <- function(w) regression(w, factor(e_completed(w)))$values

mean_of <- function(w, v) sum(w * v) / sum(w)
statistics <- list(
  mean = function(w, y) mean_of(w, y),
  total_by_g = function(w, y) sapply(1:3, function(k) sum((w * y)[d$g == k])),
  mean_where = function(w, y) mean_of(w[d$x > 8], y[d$x > 8]),
  ratio = function(w, y) sum(w * y) / sum(w * d$x),
  weight_above = function(w, y) sum(w[y > 25])
)
reference <- function(design, impute, which = names(statistics)) {
  lapply(statistics[which], function(statistic) {
    r <- withReplicates(design, function(w, data) statistic(w, impute(w)))
    list(est = as.vector(r), se = sqrt(diag(as.matrix(attr(r, "var")))))
  })
}
linear <- c("mean", "total_by_g", "mean_where", "ratio")
category <- function(design) {
  lapply(list(
    share_of_e = function(w, data) sapply(1:3, function(k) mean_of(w, e_completed(w) == k)),
    mean_by_e = function(w, data) {
      sapply(1:3, function(k) {
        here <- e_completed(w) == k
        mean_of(w[here], in_turn(w)[here])
      })
    }
  ), function(f) {
    r <- withReplicates(design, f)
    list(est = as.vector(r), se = sqrt(diag(as.matrix(attr(r, "var")))))
  })
}

# ── Models, tests and tables ────────────────────────────────────────────────

d$k <- floor(d$x) %% 3
d$bin <- as.integer(d$x > 8)
d$two <- as.integer(d$e == 1)
two_completed <- function(w) {
  two <- d$two
  for (k in unique(d$g)) {
    r <- !is.na(d$two) & d$g == k
    to <- is.na(d$two) & d$g == k
    two[to] <- drawn(d$two[r], w[r], d$u2[to])
  }
  two
}
with_cov <- function(design, f) {
  r <- withReplicates(design, f)
  cov <- unname(as.matrix(attr(r, "var")))
  list(est = as.vector(r), cov = matrix(as.vector(cov), nrow(cov)))
}
under <- function(w, y) {
  d$w <- w
  d$y <- y
  d
}
tight <- glm.control(epsilon = 1e-14, maxit = 100)
models <- list(
  outcome = function(w, y) coef(lm(y ~ x + factor(g), under(w, y), weights = w)),
  predictor = function(w, y) coef(lm(x ~ y + factor(g), under(w, y), weights = w)),
  domain = function(w, y) {
    coef(lm(x ~ factor(g), under(w, y), weights = w, subset = y > 20))
  },
  binary = function(w, y) {
    coef(glm(bin ~ y, quasibinomial, under(w, y), weights = w, control = tight))
  },
  ordinal = function(w, y) {
    # Without the rows of weight zero, which polr() would count in its starting values.
    data <- under(w, y)[w > 0, ]
    fit <- suppressWarnings(MASS::polr(factor(k) ~ y, data, weights = w,
      control = list(reltol = 0, maxit = 2000, ndeps = rep(1e-6, 3))))
    c(coef(fit), fit$zeta)
  },
  multinomial = function(w, y) {
    data <- under(w, y - 20)[w > 0, ]
    b <- coef(nnet::multinom(factor(k) ~ y, data, weights = w, trace = FALSE, maxit = 5000,
      reltol = 1e-16, abstol = 0))
    b[, 1] <- b[, 1] - 20 * b[, 2]
    as.vector(t(b))
  },
  splits = function(w, y) {
    data <- under(w, y)
    sapply(0:1, function(j) {
      coef(glm(I(k <= j) ~ y, quasibinomial, data, weights = w, control = tight))[2]
    })
  }
)
fitted <- function(design, impute, which = names(models)) {
  lapply(models[which], function(m) with_cov(design, function(w, data) m(w, impute(w))))
}

shares_of <- function(w, a, b) as.vector(sapply(0:1, function(j) {
  sapply(1:3, function(i) sum(w[a == i & b == j]))
}))
generalized_effects <- function(p, v, nr, nc, n) {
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
table_of <- function(design) {
  totals <- with_cov(design, function(w, data) shares_of(w, e_completed(w), d$bin))
  shares <- with_cov(design, function(w, data) shares_of(w, e_completed(w), d$bin) / sum(w))
  m <- matrix(shares$est, 3)
  e <- outer(rowSums(m), colSums(m))
  x2 <- nrow(d) * sum((m - e)^2 / e)
  effects <- generalized_effects(shares$est, shares$cov, 3, 2, nrow(d))
  list(shares = shares, totals = totals, chisq = x2, f = x2 / sum(effects),
    df_num = sum(effects)^2 / sum(effects^2),
    p_chisq = pchisq(x2 / mean(effects), length(effects), lower.tail = FALSE))
}

scores <- list(
  wilcoxon = function(r, n) r / n, normal = function(r, n) qnorm(r / n),
  median = function(r, n) as.numeric(r > n / 2)
)
# impute() and split() give the outcome and the group under some weights.
rank_test <- function(design, impute, split, score = "wilcoxon", rows = rep(TRUE, nrow(d))) {
  w0 <- d$w[rows]
  y0 <- impute(d$w)[rows]
  o <- order(y0)
  rank0 <- numeric(length(y0))
  rank0[o] <- ave(cumsum(w0[o]) - w0[o] / 2, y0[o])
  score_of <- function(v) {
    scores[[score]](sapply(v, function(one) {
      if (one %in% y0) rank0[match(one, y0)] else sum(w0[y0 < one])
    }), sum(w0))
  }
  s0 <- score_of(y0)
  g0 <- split(d$w)[rows]
  levels <- sort(unique(g0))
  size <- sapply(levels, function(l) sum(w0[g0 == l]))
  mean0 <- sapply(levels, function(l) weighted.mean(s0[g0 == l], w0[g0 == l]))
  r <- with_cov(design, function(w, data) {
    s <- score_of(impute(w)[rows])
    g <- split(w)[rows]
    each <- sapply(seq_along(levels), function(j) {
      sum((w[rows] * (s - mean0[j]))[g == levels[j]]) / size[j]
    })
    each[-1] - each[1]
  })
  b <- mean0[-1] - mean0[1]
  list(est = b, cov = r$cov, f = drop(b %*% solve(r$cov, b)) / length(b))
}
by_group <- function(design, impute, split, levels, value = function(y) y) {
  mean_in <- function(w) {
    sapply(levels, function(l) {
      here <- split(w) == l
      mean_of(w[here], value(impute(w))[here])
    })
  }
  with_cov(design, function(w, data) c(mean_in(w), diff(mean_in(w))))
}
bin <- function(w) d$bin
g <- function(w) d$g
tests <- function(design, impute) {
  list(
    ttest = by_group(design, impute, bin, 0:1),
    paired = by_group(design, impute, function(w) rep(0, nrow(d)), 0, function(y) y - d$x),
    rank = rank_test(design, impute, bin),
    rank_normal = rank_test(design, impute, g, "normal"),
    rank_median = rank_test(design, impute, g, "median"),
    rank_domain = rank_test(design, impute, bin, rows = d$g == 2)
  )
}

write_json(
  list(
    models = list(
      mean = fitted(bootstrap, mean_by_g),
      hotdeck = fitted(bootstrap, hotdeck),
      random_regression = fitted(bootstrap, random_regression),
      mean_jackknife = fitted(jackknife, mean_by_g),
      hotdeck_jackknife = fitted(jackknife, hotdeck_moved, "outcome"),
      random_regression_jackknife = fitted(jackknife, random_regression_moved, "outcome"),
      level = with_cov(bootstrap, function(w, data) {
        coef(lm(x ~ factor(e), transform(under(w, d$y), e = e_completed(w)), weights = w))
      })
    ),
    tests = list(
      mean = tests(bootstrap, mean_by_g),
      hotdeck = tests(bootstrap, hotdeck),
      mean_jackknife = tests(jackknife, mean_by_g),
      hotdeck_jackknife = list(
        ttest = by_group(jackknife, hotdeck_moved, bin, 0:1)
      ),
      group = list(
        ttest = by_group(bootstrap, function(w) d$x, two_completed, 0:1),
        rank = rank_test(bootstrap, function(w) d$x, two_completed),
        rank_several = rank_test(bootstrap, function(w) d$x, e_completed)
      ),
      table = table_of(bootstrap)
    ),
    values = lapply(
      list(
        mean = mean_by_g, ratio = ratio_by_g, regression = function(w) regression(w)$values,
        regression_by_g = regression_by_g, hotdeck = hotdeck,
        random_regression = random_regression, in_turn = in_turn, e = e_completed
      ),
      function(f) unname(f(d$w))
    ),
    bootstrap = list(
      mean = reference(bootstrap, mean_by_g),
      ratio = reference(bootstrap, ratio_by_g),
      regression = reference(bootstrap, function(w) regression(w)$values),
      regression_by_g = reference(bootstrap, regression_by_g),
      hotdeck = reference(bootstrap, hotdeck),
      random_regression = reference(bootstrap, random_regression),
      in_turn = reference(bootstrap, in_turn, linear),
      category = category(bootstrap)
    ),
    jackknife = list(
      mean = reference(jackknife, mean_by_g, linear),
      ratio = reference(jackknife, ratio_by_g, linear),
      regression = reference(jackknife, function(w) regression(w)$values, linear),
      regression_by_g = reference(jackknife, regression_by_g, linear),
      hotdeck = reference(jackknife, hotdeck_moved, linear),
      random_regression = reference(jackknife, random_regression_moved, linear)
    )
  ),
  "tests/svy/imputation/reimputation_r_reference.json",
  digits = NA, auto_unbox = FALSE, pretty = FALSE
)
