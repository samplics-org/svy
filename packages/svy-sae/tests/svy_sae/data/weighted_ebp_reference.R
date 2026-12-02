# Reference values for test_unit_weighted_ebp.py, from emdi 2.2.3 (weights="survey_weight",
# the pseudo-EB of Guadarrama, Molina and Rao 2018).
# Run from the repo root: Rscript tests/svy_sae/data/weighted_ebp_reference.R
#
# point_estim is emdi's own point step; called directly so its model parameters
# (weighted betas, gamma_w, area effects) can be exported.
suppressMessages(library(emdi))
dir <- "tests/svy_sae/data"
smp <- read.csv(file.path(dir, "sae_sample_20251230.csv"))
pop <- read.csv(file.path(dir, "sae_census_20251230.csv"))
smp <- smp[order(smp$county_id), ]
f <- income ~ age + education

params <- list()
areas <- list()
inds <- list()
for (tr in c("no", "log")) {
  fw <- emdi:::framework_ebp(fixed = f, pop_data = pop, pop_domains = "county_id",
                            smp_data = smp, smp_domains = "county_id", threshold = 30000,
                            na.rm = TRUE, weights = "survey_weight", pop_weights = NULL)
  set.seed(1)
  pe <- emdi:::point_estim(framework = fw, fixed = f, transformation = tr,
                           interval = "default", L = 1000)
  mp <- pe$model_par
  params[[tr]] <- data.frame(transformation = tr, term = c(rownames(mp$betas)),
                             beta = as.numeric(mp$betas), sigma_e2 = mp$sigmae2est,
                             sigma_u2 = mp$sigmau2est)
  pop_domains <- sort(unique(pop$county_id))
  smp_domains <- sort(unique(smp$county_id))
  gam <- rep(NA, length(pop_domains))
  gam[match(smp_domains, pop_domains)] <- mp$gammaw
  areas[[tr]] <- data.frame(transformation = tr, county_id = pop_domains,
                            u_hat = mp$rand_eff, gamma_w = gam)
  inds[[tr]] <- data.frame(transformation = tr, county_id = pe$ind$Domain, mean = pe$ind$Mean,
                           headcount = pe$ind$Head_Count, gap = pe$ind$Poverty_Gap)
}
write.csv(do.call(rbind, params), file.path(dir, "weighted_ebp_params.csv"), row.names = FALSE)
write.csv(do.call(rbind, areas), file.path(dir, "weighted_ebp_areas.csv"), row.names = FALSE)
write.csv(do.call(rbind, inds), file.path(dir, "weighted_ebp_point.csv"), row.names = FALSE)

fit <- ebp(fixed = f, pop_data = pop, pop_domains = "county_id", smp_data = smp,
           smp_domains = "county_id", threshold = 30000, transformation = "no",
           weights = "survey_weight", L = 50, MSE = TRUE, B = 200, seed = 20261031)
write.csv(data.frame(county_id = fit$MSE$Domain, mean = fit$MSE$Mean,
                     headcount = fit$MSE$Head_Count),
          file.path(dir, "weighted_ebp_mse.csv"), row.names = FALSE)
