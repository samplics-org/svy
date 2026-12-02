# Reference for stepwise selection with SAR area effects in test_fh_stepwise.py.
# Run from the repo root, after spatial_transformation_reference.R:
#   Rscript tests/svy_sae/data/stepwise_spatial_reference.R
#
# Candidates on spatial_sim.csv: x1, x2 (in the model that generated y), z1 (the
# neighbours' mean direct, which stands in for the spatial effects), z2-z4 (noise).
# Each candidate model is refitted by sae::eblupSFH (ML); the search applies the
# single drop or add that lowers the criterion most and stops when none does.
suppressMessages(library(sae))
dir <- "tests/svy_sae/data"
data(grapesprox)
W <- as.matrix(grapesprox)
sim <- read.csv(file.path(dir, "spatial_sim.csv"))
m <- nrow(sim)

set.seed(20261102)
sim$z1 <- as.numeric(W %*% asin(sqrt(sim$y))) + rnorm(m, sd = 0.02)
sim$z2 <- rnorm(m)
sim$z3 <- rnorm(m)
sim$z4 <- rnorm(m)
write.csv(sim[, c("area_id", "z1", "z2", "z3", "z4")],
          file.path(dir, "stepwise_spatial_candidates.csv"), row.names = FALSE)
candidates <- c("x1", "x2", "z1", "z2", "z3", "z4")

models <- list(
  y = list(y = sim$y, D = sim$v),
  y_arcsin = list(y = asin(sqrt(sim$y)), D = sim$v / (4 * sim$y * (1 - sim$y)))
)

criterion_value <- function(spec, terms, criteria) {
  d <- cbind(sim[, candidates], yt = spec$y, D = spec$D)
  f <- eblupSFH(reformulate(if (length(terms)) terms else "1", response = "yt"), D, W,
                method = "ML", MAXITER = 1000, PRECISION = 1e-12, data = d)
  k <- length(terms) + 3  # intercept, sigma_u^2, rho
  penalty <- c(AIC = 2 * k, BIC = k * log(m))[[criteria]]
  -2 * f$fit$goodness[["loglike"]] + penalty
}

search <- function(spec, start, criteria, direction) {
  current <- start
  value <- criterion_value(spec, current, criteria)
  first <- value
  repeat {
    moves <- list()
    if (direction != "forward") for (t in current) moves[[paste0("-", t)]] <- setdiff(current, t)
    if (direction != "backward") {
      for (t in setdiff(candidates, current)) moves[[paste0("+", t)]] <- c(current, t)
    }
    if (length(moves) == 0) break
    scores <- vapply(moves, function(mv) criterion_value(spec, mv, criteria), numeric(1))
    if (min(scores) >= value) break
    current <- moves[[which.min(scores)]]
    value <- min(scores)
  }
  list(start = first, final = value, terms = current)
}

rows <- list()
for (model in names(models)) {
  for (criteria in c("AIC", "BIC")) {
    for (direction in c("backward", "forward", "both")) {
      start <- if (direction == "backward") candidates else character(0)
      exact <- search(models[[model]], start, criteria, direction)
      rows[[length(rows) + 1]] <- data.frame(
        model = model, criterion = criteria, direction = direction,
        start = exact$start, final = exact$final,
        terms = paste(sort(exact$terms), collapse = ",")
      )
    }
  }
}
write.csv(do.call(rbind, rows), file.path(dir, "stepwise_spatial_reference.csv"),
          row.names = FALSE)
