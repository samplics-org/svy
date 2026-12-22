# Reference values for test_unit_qsr.py: emdi 2.2.3's quintile share ratio (its ebp indicator,
# with unit weights) on log-normal areas of several sizes.
# Run from the repo root: Rscript tests/svy_sae/data/qsr_reference.R
suppressMessages(library(emdi))
dir <- "tests/svy_sae/data"
qsr <- function(y) {
  w <- rep(1, length(y))
  q <- emdi:::wtd.quantile(x = y, weights = w, probs = c(0.2, 0.8))
  mean(y[y > q[2]]) / mean(y[y <= q[1]])
}
set.seed(20261222)
sizes <- c(2, 5, 7, 10, 15, 99, 266)
units <- do.call(rbind, lapply(seq_along(sizes), function(a) {
  data.frame(area = a, y = round(rlnorm(sizes[a], 9, 0.8), 2))
}))
stopifnot(!anyDuplicated(units$y))
areas <- data.frame(area = seq_along(sizes), n = sizes,
                    qsr = sapply(split(units$y, units$area), qsr))
write.csv(units, file.path(dir, "qsr_units.csv"), row.names = FALSE)
write.csv(areas, file.path(dir, "qsr_areas.csv"), row.names = FALSE)
