# R oracle for the multinomial kernel's unit tests (core/src/regression/multinomial.rs; survey 4.5, nnet).
#
#   Rscript multinomial_r.R
#
# survey has no design-based multinomial. Point estimates: Newton on the analytic score and Hessian,
# checked against nnet::multinom. Covariance: the analytic influence functions through svyrecvar
# (numDeriv loses ~5e-5). multinomial_stata.do rebuilds the data for Stata's svy: mlogit.
suppressMessages({library(survey); library(nnet)})
options(digits = 17)
out <- function(name, v) cat(name, "=", paste(format(unname(v), digits = 17), collapse = ", "), "\n")

i <- 0:59
d <- data.frame(st = i %/% 20 + 1, psu = i %/% 5 + 1, w = 1 + (i * 7) %% 5 / 2,
                x1 = (i * 37) %% 23 / 10 - 1, x2 = (i * 11) %% 7 / 4)
a <- d$x1 + (i * 13) %% 17 / 6
b <- d$x2 + (i * 19) %% 13 / 5
d$y4 <- ifelse(a < 1.2, ifelse(b < 1.5, 0, 1), ifelse(b < 1.8, 2, 3))
d$y3 <- pmin(d$y4, 2)
out("y4", d$y4)
des <- svydesign(ids = ~psu, strata = ~st, weights = ~w, data = d)

# Params stacked by non-base level in code order, each block the columns of X.
# `cut` (n x J, TRUE = level held at probability 0) gives a separated fit's limit, its `drop` params removed.
mlogit <- function(X, y, J, base, w, th = NULL, cut = NULL, drop = integer(0)) {
  k <- ncol(X); lev <- setdiff(0:(J - 1), base); q <- J - 1
  Y <- sapply(lev, function(l) as.numeric(y == l))
  if (is.null(th)) th <- rep(0, k * q)
  keep <- setdiff(seq_len(k * q), drop)
  probs <- function(th) {
    E <- matrix(0, nrow(X), J)
    E[, lev + 1] <- X %*% matrix(th, k, q)
    if (!is.null(cut)) E[cut] <- -Inf
    E <- E - apply(E, 1, max)
    P <- exp(E)
    P / rowSums(P)
  }
  deriv <- function(th) {
    P <- probs(th)[, lev + 1, drop = FALSE]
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
    if (max(abs(step)) < 1e-15 * (1 + max(abs(th[keep])))) break
  }
  dd <- deriv(th)
  P <- probs(th)
  lp <- log(P[cbind(seq_along(y), y + 1)])
  list(th = th, infl = dd$U %*% solve(-dd$H), P = P,
       dev = -2 * sum(ifelse(w > 0, w * lp, 0)) * sum(w > 0) / sum(w))
}
vc <- function(f, design) svyrecvar(f$infl, design$cluster, design$strata, design$fpc,
                                     postStrata = design$postStrata)
show <- function(name, f, design) {
  out(paste0(name, "_coef"), f$th); out(paste0(name, "_se"), sqrt(diag(vc(f, design))))
  out(paste0(name, "_dev"), f$dev)
}
X <- cbind(1, d$x1, d$x2)
nn <- function(fml, data, wt) {
  data$wt <- wt
  m <- multinom(fml, data = data, weights = wt, reltol = 1e-16, abstol = 1e-300, maxit = 100000, trace = FALSE)
  as.vector(t(coef(m)))
}

f4 <- mlogit(X, d$y4, 4, 0, d$w)
show("mn4", f4, des)
out("mn4_cov", vc(f4, des))
out("mn4_vs_nnet", max(abs(f4$th - nn(factor(y4) ~ x1 + x2, d, d$w))))

# J = 3 with the base at either end; the binary logits on each pair of levels are not the multinomial
for (base in c(0, 2)) {
  f <- mlogit(X, d$y3, 3, base, d$w)
  show(paste0("mn3_base", base), f, des)
  d$y3f <- relevel(factor(d$y3), ref = as.character(base))
  out(paste0("mn3_base", base, "_vs_nnet"), max(abs(f$th - nn(y3f ~ x1 + x2, d, d$w))))
  bin <- unlist(lapply(setdiff(0:2, base), function(l) {
    s <- d$y3 %in% c(base, l)
    coef(glm(I(y3 == l) ~ x1 + x2, family = quasibinomial(), data = d[s, ], weights = w,
             control = glm.control(epsilon = 1e-15, maxit = 100)))
  }))
  out(paste0("mn3_base", base, "_binary"), bin)
}

# no intercept (Stata's noconstant); nnet's formula takes it as `- 1`
f0 <- mlogit(X[, 2:3], d$y4, 4, 0, d$w)
show("mn4_noint", f0, des)
out("mn4_noint_vs_nnet", max(abs(f0$th - nn(factor(y4) ~ x1 + x2 - 1, d, d$w))))

# domain: weights zeroed outside it on the full design, as subset() keeps the strata's PSU counts
dom <- i %% 4 != 0
fd <- mlogit(X, d$y4, 4, 0, d$w * dom)
show("mn4_dom", fd, des)
out("mn4_dom_vs_svy_subset", max(abs(sqrt(diag(vc(fd, des))) -
  sqrt(diag(svyrecvar(fd$infl[dom, ], subset(des, dom)$cluster, subset(des, dom)$strata,
                      subset(des, dom)$fpc))))))

# poststratified on r = i %% 3 == 0
d$r <- as.integer(i %% 3 == 0)
ps <- postStratify(update(des, r = d$r), ~r, data.frame(r = c(0, 1), Freq = c(80, 45)))
out("ps_w", weights(ps))
fp <- mlogit(X, d$y4, 4, 0, weights(ps))
show("mn4_ps", fp, ps)

# replicate refits under JKn weights (PSU r dropped, its stratum's three others times 4/3), from the full fit
jkn <- function(r) {
  h <- d$st[d$psu == r][1]
  ifelse(d$psu == r, 0, ifelse(d$st == h, 4 / 3, 1)) * d$w
}
for (r in c(1, 7)) out(paste0("mn4_rep", r), mlogit(X, d$y4, 4, 0, jkn(r), th = f4$th)$th)

# separation: dummy g on every sixth row, none of them at level 1, so beta_(1, g) runs to -infinity.
# The limit holds level 1 at probability 0 on the g rows; the other coefficients are its fit.
d$g <- as.numeric(i %% 6 == 0)
d$ys <- ifelse(d$g == 1 & d$y4 == 1, 2, d$y4)
out("ys", d$ys)
Xg <- cbind(X, d$g)
cut1 <- cbind(FALSE, d$g == 1, FALSE, FALSE)
fs <- mlogit(Xg, d$ys, 4, 0, d$w, cut = cut1, drop = 4)
out("sep_limit", fs$th)
# One g row moved back to level 1 identifies the fit; the JKn replicate dropping its PSU separates.
d$yr <- ifelse(i == 24, 1, d$ys)
out("yr", d$yr)
fr <- mlogit(Xg, d$yr, 4, 0, d$w)
out("sep_full", fr$th)
out("sep_rep5_limit", mlogit(Xg, d$yr, 4, 0, jkn(5), cut = cut1, drop = 4)$th)
out("sep_rep1", mlogit(Xg, d$yr, 4, 0, jkn(1), th = fr$th)$th)
