# scripts/gen_r_reimputation_reference.R
#
# Regenerate the R reference of tests/svy/imputation/test_reimputed_estimates.py:
#   tests/svy/imputation/reimputation_r_reference.json
#
# survey::withReplicates computes each estimate again under every replicate weight, imputing the
# missing values again with that weight. The imputations are written out below: weighted means and
# ratios by cell, lm() predictions, and for a random imputation the donor (or residual) whose share
# of the cell's weight reaches the row's own random number, kept in the data.
#
# Run from packages/svy:  Rscript scripts/gen_r_reimputation_reference.R
# Needs R with survey (4.5 when recorded) and jsonlite.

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

write_json(
  list(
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
