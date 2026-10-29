# Two Gaussian variational families: full-rank q(theta) with an independent
# q(logit eta), and full rank jointly over (theta, logit eta). Each family is
# fitted with the exact log(c0), which shows what the family can achieve, and
# by VNPP with the Langevin estimator, all with the optimisation settings of
# settings.R. Factorised (VNPP) and Factorised (Exact) are the Langevin and
# Exact fits of normaliser_fits.R, with the same seeds. family_steps.R varies
# the number of Langevin steps per estimate.
source("experiments/linear_regression/ablations/settings.R")
source("src/vnpp.R")

configurations <- list(
  "Factorised (Exact)" = list(normaliser = "exact", variational_family = "independent"),
  "Joint (Exact)" = list(normaliser = "exact", variational_family = "joint"),
  "Factorised (VNPP)" = list(normaliser = "langevin", variational_family = "independent"),
  "Joint (VNPP)" = list(normaliser = "langevin", variational_family = "joint")
)

data <- load_ablation_data()
fits <- run_fits(configurations, data)
scores <- score_fits(fits, data)
print(scores, digits = 4)

dir.create(ablation_dir, recursive = TRUE, showWarnings = FALSE)
saveRDS(list(fits = fits, scores = scores), file.path(ablation_dir, "family_fits.rds"))
