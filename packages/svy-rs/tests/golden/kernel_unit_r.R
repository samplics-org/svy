# R oracle for the Rust unit tests on src/test_fixtures.rs's sample (survey 4.5, MASS).
#
#   Rscript kernel_unit_r.R
#
# rake runs to convergence: R keeps only its last pass's projections, which match
# the final weights only once the weights have stopped moving.
#
# svyranktest's k-sample result names its fields backwards: `parameter` is the
# chi-square and `statistic` its df.
suppressMessages({library(survey); library(MASS)})
options(digits = 17)
d <- data.frame(
  st = c(1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
  psu = c(1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6),
  w = c(1.5, 2, 1, 3, 2.5, 1, 2, 1.5, 3, 1, 2, 2.5),
  y = c(3.1, 4.2, 2.8, 5.0, 4.4, 4.4, 6.1, 5.5, 2.2, 3.3, 4.8, 4.0),
  g2 = c(0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0),
  g3 = c("a", "b", "c", "a", "b", "c", "a", "b", "c", "a", "b", "c"),
  r = c("x", "y", "x", "y", "y", "x", "x", "y", "x", "y", "y", "x"),
  cc = c("p", "p", "q", "q", "r", "p", "q", "r", "r", "p", "q", "q"),
  k = c(0, 7, 1, 12, 3, 0, 15, 2, 0, 9, 18, 1),
  x2 = c(1.0, 2.5, 0.5, 3.0, 2.0, 1.5, 4.0, 3.5, 0.8, 1.2, 2.8, 2.2)
)
d$g2f <- factor(d$g2)
des <- svydesign(ids = ~psu, strata = ~st, weights = ~w, data = d)
out <- function(name, v) cat(name, "=", paste(format(unname(v), digits = 17), collapse = ", "), "\n")

# ttest
t1 <- svyttest(y ~ 0, des)
out("t1_est", t1$estimate); out("t1_t", t1$statistic); out("t1_df", t1$parameter); out("t1_p", t1$p.value)
m1 <- svymean(~y, des); out("t1_se", SE(m1))
t2 <- svyttest(y ~ g2f, des)
out("t2_diff", t2$estimate); out("t2_t", t2$statistic); out("t2_df", t2$parameter); out("t2_p", t2$p.value)

# ranktest
for (tst in c("wilcoxon", "vanderWaerden", "median")) {
  r2 <- svyranktest(y ~ g2f, des, test = tst)
  out(paste0("rk2_", tst, "_delta"), r2$estimate); out(paste0("rk2_", tst, "_t"), r2$statistic)
  out(paste0("rk2_", tst, "_df"), r2$parameter); out(paste0("rk2_", tst, "_p"), r2$p.value)
}
rk <- svyranktest(y ~ g3, des, test = "wilcoxon")
out("rkk_chisq", rk$parameter); out("rkk_ndf", rk$statistic); out("rkk_ddf", rk$ddf); out("rkk_p", rk$p.value)

# distribution helpers
out("pt_2.3_7", 2 * pt(-2.3, 7)); out("pt_0.4_3.5", 2 * pt(-0.4, 3.5))
out("pf_3.1_2_9", pf(3.1, 2, 9, lower.tail = FALSE)); out("pf_0.7_1.6_8.2", pf(0.7, 1.6, 8.2, lower.tail = FALSE))
out("qnorm_.025_.3_.9", qnorm(c(0.025, 0.3, 0.9)))

# Rao-Scott: cells row-major, r outer
d$cell <- factor(paste(d$r, d$cc, sep = "_"), levels = c("x_p", "x_q", "x_r", "y_p", "y_q", "y_r"))
des <- update(des, cell = d$cell)
mc <- svymean(~cell, des)
out("rs_p", coef(mc)); out("rs_v", as.vector(vcov(mc)))
out("rs_degf", degf(des))
f <- svychisq(~r + cc, des, statistic = "F"); cs <- svychisq(~r + cc, des, statistic = "Chisq")
out("rs_F", f$statistic); out("rs_ndf", f$parameter[1]); out("rs_ddf", f$parameter[2]); out("rs_Fp", f$p.value)
out("rs_X2", cs$statistic); out("rs_X2p", cs$p.value)

# wols: weighted least squares and its design-based SE
fit <- lm(y ~ g2 + x2, data = d, weights = w)
out("wols_beta", coef(fit))
gl <- svyglm(y ~ g2 + x2, des)
out("wols_se", SE(gl))

# negbin
nb <- glm.nb(k ~ x2, data = d, weights = w)
out("nb_beta", coef(nb)); out("nb_theta", nb$theta)
mu <- fitted(nb)
out("nb_theta_ml", theta.ml(d$k, mu, weights = d$w, limit = 100, eps = .Machine$double.eps^0.25))
out("nb_loglik_th2", sum(d$w * dnbinom(d$k, size = 2, mu = mu, log = TRUE)))
out("nb_mu", mu)

# calibration sweeps: svytotal(~y) SE after each adjustment
ps <- postStratify(des, ~r, data.frame(r = c("x", "y"), Freq = c(15, 13)))
out("ps_w", weights(ps)); out("ps_se", SE(svytotal(~y, ps)))
rk2 <- rake(des, list(~r, ~cc), list(data.frame(r = c("x", "y"), Freq = c(15, 13)),
                                     data.frame(cc = c("p", "q", "r"), Freq = c(9, 11, 8))),
            control = list(maxit = 100, epsilon = 1e-12))
out("rake_w", weights(rk2)); out("rake_se", SE(svytotal(~y, rk2)))
gr <- calibrate(des, ~x2, c(`(Intercept)` = 25, x2 = 55))
out("greg_w", weights(gr)); out("greg_se", SE(svytotal(~y, gr)))
out("uncal_se", SE(svytotal(~y, des)))
nbt <- glm.nb(k ~ x2, data = d, weights = w, control = glm.control(epsilon = 1e-15, maxit = 500))
out("nbt_beta", coef(nbt)); out("nbt_theta", nbt$theta)
out("nbt_theta_ml_tight", theta.ml(d$k, fitted(nb), weights = d$w, limit = 100, eps = 1e-14))

# ordinal: o4 cuts k at 0 | 1-3 | 4-9 | 10+. At svyolr's defaults both numbers are ~1e-6 off:
# BFGS stops short even at reltol = 1e-14 (reltol = 0 runs until it cannot improve), and the SEs
# come from optim's finite-difference Hessian, whose ndeps = 1e-3 step costs ~1e-6 (1e-5: ~1e-8).
d$o4 <- factor(cut(d$k, c(-1, 0, 3, 9, Inf), labels = FALSE))
des <- svydesign(ids = ~psu, strata = ~st, weights = ~w, data = d)
ctl <- list(reltol = 0, maxit = 10000, ndeps = rep(1e-5, 5))
# Two svyolr bugs, fixed in a copy: its "cloglog" is MASS's loglog (cloglog here is 1 - exp(-exp(q))),
# and it bounds the cut points at +-100 rather than +-Inf, which only cauchit's heavy tails notice
# (pcauchy(100) = 0.9968). The copy's BFGS stalls on cauchit, so it restarts from its own fit.
src <- deparse(survey:::svyolr.survey.design2)
src <- gsub("c(-100,", "c(-Inf,", src, fixed = TRUE)
src <- gsub("100)", "Inf)", src, fixed = TRUE)
src <- gsub(".Generic", "\"svyolr\"", src, fixed = TRUE)
src <- sub("cloglog = pgumbel", "cloglog = function(q) -expm1(-exp(q))", src, fixed = TRUE)
src <- sub("cloglog = dgumbel", "cloglog = function(x) ifelse(is.finite(x), exp(x - exp(x)), 0)", src, fixed = TRUE)
olr_fixed <- eval(parse(text = src), envir = asNamespace("survey"))
olr <- function(method, design, ...) {
  if (method %in% c("cloglog", "cauchit")) {
    f <- olr_fixed(o4 ~ x2 + y, design, method = method, control = ctl, ...)
    for (i in 1:30) {
      cf <- coef(f)
      f <- olr_fixed(o4 ~ x2 + y, design, method = method, control = ctl,
                     start = c(cf[1:2], cf[3], log(diff(cf[3:5]))))
    }
    return(f)
  }
  svyolr(o4 ~ x2 + y, design, method = c(logit = "logistic", loglog = "cloglog", probit = "probit")[[method]],
         control = ctl, ...)
}
for (m in c("logit", "probit", "cloglog", "loglog", "cauchit")) {
  f <- olr(m, des)
  out(paste0("olr_", m, "_coef"), coef(f)); out(paste0("olr_", m, "_se"), SE(f))
  out(paste0("olr_", m, "_dev"), f$deviance)
}
# MASS::polr agrees on the real cloglog
p <- polr(o4 ~ x2 + y, data = d, weights = w, method = "cloglog", control = ctl)
out("polr_cloglog_coef", c(coef(p), p$zeta))
# domain: subset keeps the full design's PSU counts
fd <- olr("logit", subset(des, g3 != "c"))
out("olr_dom_coef", coef(fd)); out("olr_dom_se", SE(fd))
# poststratified (the calib_sweep fixture's margins)
ps <- postStratify(des, ~r, data.frame(r = c("x", "y"), Freq = c(15, 13)))
fp <- olr("logit", ps)
out("olr_ps_coef", coef(fp)); out("olr_ps_se", SE(fp))
# replicate refits under JKn weights start from the full-sample fit, as svyolr.svyrep.design
rd <- as.svrepdesign(des, type = "JKn")
rw <- weights(rd, "analysis")
for (r in c(1, 4)) {
  d$wr <- rw[, r]
  pr <- polr(o4 ~ x2 + y, data = d, weights = wr, method = "probit", control = ctl)
  out(paste0("olr_rep", r, "_w"), rw[, r]); out(paste0("olr_rep", r, "_probit"), c(coef(pr), pr$zeta))
}
# two levels: the cumulative logit is the logistic regression with its intercept negated
d$o2 <- as.numeric(d$k >= 4)
des <- svydesign(ids = ~psu, strata = ~st, weights = ~w, data = d)
gctl <- glm.control(epsilon = 1e-14, maxit = 100)
gl <- svyglm(o2 ~ x2 + y, des, family = quasibinomial(), control = gctl)
out("olr_two_glm_coef", coef(gl)); out("olr_two_glm_vcov", vcov(gl))
# svyglm's deviance test stops probit ~1e-8 short (gradient 8e-9): Newton on the exact Hessian finishes it.
gp <- svyglm(o2 ~ x2 + y, des, family = quasibinomial(link = "probit"), control = gctl)
X <- model.matrix(gp); b <- coef(gp)
for (i in 1:20) {
  e <- drop(X %*% b); p <- pnorm(e); f <- dnorm(e); r <- d$o2 / p - (1 - d$o2) / (1 - p)
  g <- colSums(X * d$w * f * r)
  h <- crossprod(X * d$w * f * (f * (d$o2 / p^2 + (1 - d$o2) / (1 - p)^2) + e * r), X)
  b <- b + solve(h, g)
}
out("olr_two_glm_probit_coef", b)
# no predictors
f0 <- svyolr(o4 ~ 1, des, control = list(reltol = 0, maxit = 10000, ndeps = rep(1e-5, 3)))
out("olr_null_coef", coef(f0)); out("olr_null_se", SE(f0))
# fpc: 10, 8 and 5 PSUs in the strata's populations
d$npop <- c(10, 8, 5)[d$st]
fpc_des <- svydesign(ids = ~psu, strata = ~st, weights = ~w, fpc = ~npop, data = d)
ff <- olr("logit", fpc_des)
out("olr_fpc_coef", coef(ff)); out("olr_fpc_se", SE(ff))
# stratum 3 sampled one PSU
d$psu1 <- ifelse(d$st == 3, 5, d$psu)
one_des <- svydesign(ids = ~psu1, strata = ~st, weights = ~w, data = d)
for (rule in c("adjust", "average")) {
  options(survey.lonely.psu = rule)
  fs <- olr("logit", one_des)
  out(paste0("olr_lonely_", rule, "_coef"), coef(fs)); out(paste0("olr_lonely_", rule, "_se"), SE(fs))
}
options(survey.lonely.psu = "adjust")
fsd <- olr("logit", subset(one_des, g3 != "c"))
out("olr_lonely_adjust_dom_coef", coef(fsd)); out("olr_lonely_adjust_dom_se", SE(fsd))
options(survey.lonely.psu = "fail")
