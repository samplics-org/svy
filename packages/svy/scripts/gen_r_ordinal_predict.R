# scripts/gen_r_ordinal_predict.R
#
# R reference of tests/svy/glm/test_glm_ordinal_margins.py for the cloglog link, which Stata has
# no ordinal command for: level probabilities from predict.svyolr at three covariate profiles,
# into tests/svy/glm/ordinal_predict_r_reference.json. predict.svyolr uses the true cloglog
# (pGumbel), so it is the reference for svy's cloglog once the fit is the patched svyolr of
# scripts/gen_r_ordinal_reference.R; it gives no standard errors.
#
# Run from packages/svy:  Rscript scripts/gen_r_ordinal_predict.R

suppressMessages({
  library(survey)
  library(jsonlite)
})
data(api)

apiclus1$mealcat <- factor(cut(apiclus1$meals, c(-1, 25, 50, 75, 100), labels = FALSE))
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

clus1 <- svydesign(id = ~dnum, weights = ~pw, fpc = ~fpc, data = apiclus1)
f <- olr_fixed(form, clus1, method = "cloglog", control = ctl)
for (i in 1:30) {
  cf <- coef(f)
  f <- olr_fixed(form, clus1, method = "cloglog", control = ctl,
                 start = c(cf[1:k], cf[k + 1], log(diff(cf[(k + 1):(k + 3)]))))
}

profiles <- data.frame(avg.ed = c(2.5, 3.2, 1.8), mobility = c(10, 25, 5),
                       stype = factor(c("E", "H", "M"), levels = levels(apiclus1$stype)))
probs <- predict(f, newdata = profiles, type = "probs")
out <- list(clus1_cloglog = list(profiles = profiles, coef = unname(coef(f)),
                                 probs = unname(as.vector(t(probs)))))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE, dataframe = "columns"),
           "tests/svy/glm/ordinal_predict_r_reference.json")
