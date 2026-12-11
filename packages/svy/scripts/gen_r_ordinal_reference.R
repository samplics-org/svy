# scripts/gen_r_ordinal_reference.R
#
# Regenerate the R references of tests/svy/glm/test_glm_ordinal_parity.py:
#   tests/svy/glm/ordinal_r_reference.json
#   tests/test_data/ordinal_api_rep_10122026.csv  (replicate weights for the JK1 and BRR cases)
#   tests/test_data/ordinal_api_stata_10122026.csv (the same rows for scripts/gen_stata_ordinal_reference.do)
#
# Model: mealcat ~ avg.ed + mobility + stype, mealcat = meals cut at 25, 50, 75 (0 in the lowest).
# svyolr's defaults are ~1e-6 off: BFGS stops short and its SEs come from finite differences at
# ndeps = 1e-3, so every fit runs at reltol = 0, ndeps = 1e-5. svyolr's "cloglog" is MASS's
# loglog, and it bounds the cut points at +-100; the real cloglog and cauchit go through a patched
# copy (as packages/svy-rs/tests/golden/kernel_unit_r.R), restarted from its own fit until BFGS
# stops moving. svyolr.svyrep.design refits each replicate at polr's default tolerance and
# without method= (a probit design's replicates are refit as logit), so olr_rep() refits them
# itself, as svyolr.svyrep.design would with the full fit's control and method.
#
# Run from packages/svy:  Rscript scripts/gen_r_ordinal_reference.R
# Needs R with survey (4.5 when recorded) and jsonlite.

suppressMessages({
  library(survey)
  library(jsonlite)
})
data(api)

prep <- function(d) {
  d$mealcat <- factor(cut(d$meals, c(-1, 25, 50, 75, 100), labels = FALSE))
  d
}
apisrs <- prep(apisrs)
apistrat <- prep(apistrat)
apiclus1 <- prep(apiclus1)
apiclus2 <- prep(apiclus2)

form <- mealcat ~ avg.ed + mobility + stype
k <- 4
ctl <- list(reltol = 0, maxit = 10000, ndeps = rep(1e-5, k + 3))

src <- deparse(survey:::svyolr.survey.design2)
src <- gsub("c(-100,", "c(-Inf,", src, fixed = TRUE)
src <- gsub("100)", "Inf)", src, fixed = TRUE)
src <- gsub(".Generic", "\"svyolr\"", src, fixed = TRUE)
src <- sub("cloglog = pgumbel", "cloglog = function(q) -expm1(-exp(q))", src, fixed = TRUE)
src <- sub("cloglog = dgumbel", "cloglog = function(x) ifelse(is.finite(x), exp(x - exp(x)), 0)",
           src, fixed = TRUE)
olr_fixed <- eval(parse(text = src), envir = asNamespace("survey"))

olr <- function(link, design) {
  if (link %in% c("cloglog", "cauchit")) {
    f <- olr_fixed(form, design, method = link, control = ctl)
    for (i in 1:30) {
      cf <- coef(f)
      f <- olr_fixed(form, design, method = link, control = ctl,
                     start = c(cf[1:k], cf[k + 1], log(diff(cf[(k + 1):(k + 3)]))))
    }
    return(f)
  }
  method <- c(logit = "logistic", probit = "probit", loglog = "cloglog")[[link]]
  svyolr(form, design, method = method, control = ctl)
}

olr_rep <- function(link, design) {
  method <- c(logit = "logistic", probit = "probit", loglog = "cloglog")[[link]]
  f <- svyolr(form, design, method = method, control = ctl)
  df <- model.frame(design)
  start <- c(f$coefficients, f$zeta)
  betas <- apply(weights(design, "analysis"), 2, function(w) {
    environment(form) <- environment()
    m <- suppressWarnings(MASS::polr(form, data = df, weights = w, method = method, start = start,
                                     control = ctl, Hess = FALSE, model = FALSE))
    c(m$coefficients, m$zeta)
  })
  f$var <- svrVar(t(betas), design$scale, design$rscales, mse = design$mse, coef = start)
  f
}

ref <- function(f, alpha = 0.05) {
  est <- coef(f)
  se <- SE(f)
  df <- f$df.residual
  q <- qt(1 - alpha / 2, df)
  # regTermTest(method = "Wald")'s statistic; it cannot re-evaluate a fit made inside olr().
  b <- est[1:k]
  ft <- list(Ftest = drop(b %*% solve(vcov(f)[1:k, 1:k], b)) / k, df = df)
  list(
    terms = names(est), est = unname(est), se = unname(se),
    lci = unname(est - q * se), uci = unname(est + q * se),
    p = unname(2 * pt(-abs(est / se), df)),
    df = df, deviance = f$deviance, f = ft$Ftest
  )
}

srs <- svydesign(id = ~1, weights = ~pw, fpc = ~fpc, data = apisrs)
strat <- svydesign(id = ~1, strata = ~stype, weights = ~pw, fpc = ~fpc, data = apistrat)
clus1 <- svydesign(id = ~dnum, weights = ~pw, fpc = ~fpc, data = apiclus1)
clus2 <- svydesign(id = ~dnum + snum, weights = ~pw, data = apiclus2)
pop_types <- data.frame(stype = c("E", "H", "M"), Freq = c(4421, 755, 1018))
pop_schwide <- data.frame(sch.wide = c("No", "Yes"), Freq = c(1000, 5194))
raked <- rake(clus1, list(~stype, ~sch.wide), list(pop_types, pop_schwide),
              control = list(epsilon = 1e-12, maxit = 200))

jk1 <- as.svrepdesign(svydesign(id = ~dnum, weights = ~pw, data = apiclus1), type = "JK1")

# BRR needs two PSUs per stratum: within each school type, up to 4 schools in snum order make
# a pseudo-stratum, its schools alternating between two PSUs.
b <- apistrat[order(apistrat$stype, apistrat$snum), ]
b$pos <- ave(seq_len(nrow(b)), b$stype, FUN = seq_along)
b$pstr <- paste(b$stype, (b$pos - 1) %/% 4)
b$ppsu <- (b$pos - 1) %% 2
brr <- as.svrepdesign(svydesign(id = ~ppsu, strata = ~pstr, weights = ~pw, data = b, nest = TRUE),
                      type = "BRR")

out <- list(
  srs_logit = ref(olr("logit", srs)),
  strat_logit = ref(olr("logit", strat)),
  strat_probit = ref(olr("probit", strat)),
  clus1_logit = ref(olr("logit", clus1)),
  clus1_probit = ref(olr("probit", clus1)),
  clus1_cloglog = ref(olr("cloglog", clus1)),
  clus1_loglog = ref(olr("loglog", clus1)),
  clus1_cauchit = ref(olr("cauchit", clus1)),
  clus2_logit = ref(olr("logit", clus2)),
  where_logit = ref(olr("logit", subset(clus1, sch.wide == "Yes"))),
  where_loglog = ref(olr("loglog", subset(clus1, sch.wide == "Yes"))),
  raked_logit = ref(olr("logit", raked)),
  jk1_logit = ref(olr_rep("logit", jk1)),
  jk1_probit = ref(olr_rep("probit", jk1)),
  brr_logit = ref(olr_rep("logit", brr))
)
out$jk1_logit$degf <- degf(jk1)
out$brr_logit$degf <- degf(brr)
out$brr_logit$n_reps <- ncol(weights(brr, "analysis"))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "tests/svy/glm/ordinal_r_reference.json")

keep <- c("snum", "stype", "dnum", "pw", "meals", "avg.ed", "mobility")
jw <- weights(jk1, "analysis")
colnames(jw) <- paste0("jk", seq_len(ncol(jw)))
bw <- weights(brr, "analysis")
colnames(bw) <- paste0("brr", seq_len(ncol(bw)))
zeros <- function(n, names) matrix(0, n, length(names), dimnames = list(NULL, names))
jk_rows <- cbind(design = "jk1", apiclus1[, keep], jw, zeros(nrow(apiclus1), colnames(bw)))
brr_rows <- cbind(design = "brr", b[, keep], zeros(nrow(b), colnames(jw)), bw)
write.csv(rbind(jk_rows, brr_rows), "tests/test_data/ordinal_api_rep_10122026.csv",
          row.names = FALSE, na = "")

stata <- function(d, design) {
  data.frame(design = design, snum = d$snum, stype = d$stype, dnum = d$dnum, pw = d$pw,
             fpc = if (is.null(d$fpc)) NA else d$fpc, sch_wide = d$sch.wide,
             mealcat = as.integer(d$mealcat), avg_ed = d$avg.ed, mobility = d$mobility)
}
write.csv(rbind(stata(apisrs, "srs"), stata(apistrat, "strat"), stata(apiclus1, "clus1")),
          "tests/test_data/ordinal_api_stata_10122026.csv", row.names = FALSE, na = "")
