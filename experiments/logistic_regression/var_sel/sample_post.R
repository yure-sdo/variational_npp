library(future)
library(hdbayes)
source("experiments/logistic_regression/var_sel/aux_functions.R")
source("src/workers.R")
source("src/mcmc_settings.R")

set.seed(0)

current_data <- actg036
hist_data <- actg019

# Standardise age and cd4 with the current-data (ACTG036) moments.
for (variable in c("age", "cd4")) {
  centre <- mean(current_data[[variable]])
  spread <- sd(current_data[[variable]])
  current_data[[variable]] <- (current_data[[variable]] - centre) / spread
  hist_data[[variable]] <- (hist_data[[variable]] - centre) / spread
}

plan(multisession, workers = n_workers())

post_samples <- samples_models(
  data = list(current_data, hist_data),
  outcome = "outcome",
  family = binomial(link = "logit"),
  a0_seq = a0_grid,
  delta0 = 1,
  lambda0 = 1,
  iter_warmup = mcmc_iter_warmup,
  iter_sampling = mcmc_iter_sampling
)

output_file <- "data/logistic_regression/var_sel/samples_mcmc.rds"
dir.create(dirname(output_file), recursive = TRUE, showWarnings = FALSE)
saveRDS(post_samples, output_file)
