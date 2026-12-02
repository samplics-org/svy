# Reference values for test_fh_stepwise.py: stepwise selection with exact ML fits, and
# emdi 2.2.3's step() for the chosen terms. Run from the repo root:
#   Rscript tests/svy_sae/data/stepwise_reference.R
#
# emdi's ML fits stop at optimize()'s default tolerance, short of the maximum, and on the
# arcsine scale that is enough to rank models differently; the reference search refits
# exactly (tol 1e-14) with emdi's rule: apply the single drop or add that lowers the
# criterion most, stop when none does.
#
# emdi's step() agrees on every case but MTMED_arcsin AIC backward (emdi_terms).
# stepwise_vif_reference.csv repeats the search with a VIF cap on additions; emdi has none.
suppressMessages(library(emdi))
dir <- "tests/svy_sae/data"
smp <- read.csv(file.path(dir, "eusilcA_smpAgg.csv"))
pop <- read.csv(file.path(dir, "eusilcA_popAgg.csv"))
data <- merge(smp, pop, by = "Domain", sort = FALSE)
comb <- combine_data(pop, "Domain", smp, "Domain")
candidates <- c("eqsize", "cash", "self_empl", "unempl_ben", "age_ben", "surv_ben",
                "sick_ben", "dis_ben", "rent", "fam_allow", "house_allow", "cap_inv",
                "tax_adj")
models <- list(
  Mean = list(y = data$Mean, D = data$Var_Mean, response = "Mean", vardir = "Var_Mean"),
  MTMED = list(y = data$MTMED, D = data$Var_MTMED, response = "MTMED",
               vardir = "Var_MTMED"),
  Cash = list(y = data$Cash, D = data$Var_Cash, response = "Cash", vardir = "Var_Cash"),
  # Jiang, Lahiri and Wan's variance 1/(4n) on the arcsine scale, as emdi's eff_smpsize.
  MTMED_arcsin = list(y = asin(sqrt(data$MTMED)), D = 1 / (4 * data$n),
                      response = "MTMED", vardir = "Var_MTMED", arcsin = TRUE)
)

ml_loglik <- function(y, D, terms) {
  X <- cbind(1, as.matrix(data[, terms, drop = FALSE]))
  ll <- function(s2) {
    V <- s2 + D
    beta <- solve(crossprod(X / V, X), crossprod(X / V, y))
    r <- y - X %*% beta
    -0.5 * sum(log(2 * pi * V) + r^2 / V)
  }
  optimize(ll, c(0, 10 * var(y)), maximum = TRUE, tol = 1e-14)$objective
}

criterion_value <- function(y, D, terms, criteria) {
  k <- length(terms) + 2
  penalty <- c(AIC = 2 * k, BIC = k * log(length(y)), KIC = 3 * k)[[criteria]]
  -2 * ml_loglik(y, D, terms) + penalty
}

vifs <- function(terms) {
  X <- as.matrix(data[, terms, drop = FALSE])
  if (ncol(X) < 2) return(1)
  sapply(seq_len(ncol(X)), function(j) 1 / (1 - summary(lm(X[, j] ~ X[, -j]))$r.squared))
}

search <- function(y, D, start, criteria, direction, vif_max = Inf) {
  current <- start
  value <- criterion_value(y, D, current, criteria)
  first <- value
  repeat {
    moves <- list()
    if (direction != "forward") for (t in current) moves[[paste0("-", t)]] <- setdiff(current, t)
    if (direction != "backward") {
      for (t in setdiff(candidates, current)) {
        if (max(vifs(c(current, t))) <= vif_max) moves[[paste0("+", t)]] <- c(current, t)
      }
    }
    if (length(moves) == 0) break
    scores <- vapply(moves, function(m) criterion_value(y, D, m, criteria), numeric(1))
    if (min(scores) >= value) break
    current <- moves[[which.min(scores)]]
    value <- min(scores)
  }
  list(start = first, final = value, terms = current)
}

emdi_terms <- function(spec, start, criteria, direction) {
  args <- list(vardir = spec$vardir, combined_data = comb, domains = "Domain",
               method = "ml", MSE = FALSE)
  if (isTRUE(spec$arcsin)) {
    args <- c(args, transformation = "arcsin", backtransformation = "naive",
              eff_smpsize = "n")
  }
  full <- reformulate(candidates, response = spec$response)
  none <- reformulate("1", response = spec$response)
  fit <- suppressMessages(do.call(fh, c(list(fixed = if (length(start)) full else none), args)))
  scope <- if (length(start)) NULL else list(lower = none, upper = full)
  out <- capture.output(step_fit <- suppressMessages(
    step(fit, scope = scope, criteria = criteria, direction = direction, trace = FALSE)
  ))
  attr(terms(step_fit$fixed), "term.labels")
}

rows <- list()
for (model in names(models)) {
  spec <- models[[model]]
  # emdi defines KIC only without a transformation.
  for (criteria in if (isTRUE(spec$arcsin)) c("AIC", "BIC") else c("AIC", "BIC", "KIC")) {
    for (direction in c("backward", "forward", "both")) {
      start <- if (direction == "backward") candidates else character(0)
      exact <- search(spec$y, spec$D, start, criteria, direction)
      by_emdi <- emdi_terms(spec, start, criteria, direction)
      rows[[length(rows) + 1]] <- data.frame(
        model = model, criterion = criteria, direction = direction,
        start = exact$start, final = exact$final,
        terms = paste(sort(exact$terms), collapse = ","),
        emdi_terms = paste(sort(by_emdi), collapse = ",")
      )
    }
  }
}
write.csv(do.call(rbind, rows), file.path(dir, "stepwise_reference.csv"), row.names = FALSE)

rows <- list()
for (model in c("Mean", "MTMED", "MTMED_arcsin")) {
  spec <- models[[model]]
  for (direction in c("forward", "both")) {
    for (vif_max in c(1.5, 10)) {
      exact <- search(spec$y, spec$D, character(0), "AIC", direction, vif_max)
      rows[[length(rows) + 1]] <- data.frame(
        model = model, criterion = "AIC", direction = direction, vif_max = vif_max,
        start = exact$start, final = exact$final,
        terms = paste(sort(exact$terms), collapse = ",")
      )
    }
  }
}
write.csv(do.call(rbind, rows), file.path(dir, "stepwise_vif_reference.csv"), row.names = FALSE)
