# Sensitivity of each variational family to the accuracy of the Langevin
# estimator: VNPP with 1 to 20 Langevin steps per estimate of
# d log(c0) / d eta (fewer steps leave the chain further behind eta), with the
# optimisation settings of settings.R. The 20-step fits are the VNPP fits of
# family_fits.R.
source("experiments/linear_regression/ablations/settings.R")
source("src/vnpp.R")

chain_steps <- c(1L, 2L, 5L, 10L, 20L)
families <- c(Factorised = "independent", Joint = "joint")
grid <- expand.grid(steps = chain_steps, family = names(families), stringsAsFactors = FALSE)
configurations <- setNames(lapply(seq_len(nrow(grid)), function(row) {
  list(normaliser = "langevin", variational_family = families[[grid$family[row]]],
    estimator_settings = list(chain_steps = grid$steps[row]))
}), paste0(grid$family, " (VNPP, ", grid$steps, ifelse(grid$steps == 1, " step)", " steps)")))

data <- load_ablation_data()
fits <- run_fits(configurations, data)
scores <- score_fits(fits, data)
index <- match(fits$configuration, names(configurations))
fits$family <- scores$family <- grid$family[index]
fits$steps <- scores$steps <- grid$steps[index]
print(scores, digits = 4)

dir.create(ablation_dir, recursive = TRUE, showWarnings = FALSE)
saveRDS(list(fits = fits, scores = scores), file.path(ablation_dir, "family_steps.rds"))
