library(arrow)
library(hdbayes)
library(tidyverse)
library(furrr)
library(future)
source("src/workers.R")
source("experiments/linear_regression/sim_study/settings.R")

set.seed(0)

plan(multisession, workers = n_workers(per_job = 4))

formula <- as.formula(paste("y ~", paste(feature_cols, collapse = " + ")))

fit_one <- function(replicate_id) {
  data <- replicate_data(replicate_id)
  start <- proc.time()[["elapsed"]]

  # The sampler settings of approx_mcmc.R.
  fit <- lm.npp(
    formula = formula,
    data.list = list(data$current, data$historical),
    beta.mean = 0, beta.sd = sqrt(diag(V0)),
    sigmasq.shape = sigmasq_shape, sigmasq.scale = sigmasq_scale,
    a0.shape1 = prior_eta[1], a0.shape2 = prior_eta[2],
    iter_warmup = 2000, iter_sampling = 2500, chains = 4,
    parallel_chains = 4, refresh = 0,
    show_messages = FALSE, show_exceptions = FALSE
  )

  samples <- as_tibble(fit) |>
    select(.chain, .iteration, .draw, `(Intercept)`, X1, sigmasq, eta = a0_hist_1) |>
    pivot_longer(
      cols = -c(.chain, .iteration, .draw),
      names_to = "parameter",
      values_to = "value"
    )

  tibble(
    replicate = replicate_id,
    time_seconds = proc.time()[["elapsed"]] - start,
    samples = list(samples)
  )
}

results <- future_map(replicates, fit_one, .options = furrr_options(seed = TRUE)) |>
  list_rbind()

output_dir <- "data/linear_regression/sim_study"
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
write_parquet(results, file.path(output_dir, "results_exact_mcmc.parquet"))
