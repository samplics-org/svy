# The term sae2 leaves out of the MSE under ML, for rao_yu_reference.R and dynamic_reference.R:
# - b' grad(g1), with b = I^-1 grad(log|X'V^-1 X|) / 2 the second-order bias of the ML estimates
# and g1 the MSE with delta known. Every derivative is numerical, by numDeriv.
# G(delta) is the T x T covariance of one area's effects; rows are sorted by area, then period.
ml_bias_term <- function(X, vardir, T, G, delta) {
  areas <- split(seq_along(vardir), rep(seq_len(length(vardir) / T), each = T))
  V <- function(delta, i) G(delta) + diag(vardir[i])
  log_det <- function(delta) {
    A <- Reduce(`+`, lapply(areas, function(i) t(X[i, ]) %*% solve(V(delta, i), X[i, ])))
    as.numeric(determinant(A)$modulus)
  }
  g1 <- function(delta) {
    unlist(lapply(areas, function(i) diag(G(delta) - G(delta) %*% solve(V(delta, i), G(delta)))))
  }
  dG <- numDeriv::jacobian(function(delta) as.vector(G(delta)), delta)
  info <- matrix(0, length(delta), length(delta))
  for (i in areas) {
    ViA <- lapply(seq_along(delta), function(k) solve(V(delta, i), matrix(dG[, k], T)))
    info <- info + outer(seq_along(delta), seq_along(delta), Vectorize(function(j, k) {
      sum(ViA[[j]] * t(ViA[[k]])) / 2
    }))
  }
  b <- solve(info, numDeriv::grad(log_det, delta)) / 2
  -as.vector(numDeriv::jacobian(g1, delta) %*% b)
}
