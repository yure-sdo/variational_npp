library(arrow)
library(cmdstanr)
library(tidyverse)
library(furrr)
library(future)
source("src/lm_npp_lognc.R")
source("src/lm_npp_approx.R")
source("src/mcmc_settings.R")
source("src/workers.R")
source("experiments/linear_regression/sim_study/settings.R")

set.seed(0)

# SIM_GRID=linear: 20 equally spaced values of a0 instead of the default grid.
linear_grid <- Sys.getenv("SIM_GRID") == "linear"
if (linear_grid) a0_grid <- seq(0, 1, length.out = 20)

plan(multisession, workers = n_workers(per_job = 4))

formula <- as.formula(paste("y ~", paste(feature_cols, collapse = " + ")))
# beta | sigma^2 ~ N(0, sigma^2 diag(beta_sd^2)), so beta_sd = sqrt(diag(V0)).
beta_sd <- sqrt(diag(V0))
mod_prior <- cmdstan_model("src/lm_npp_prior.stan")
mod_posterior <- cmdstan_model("src/lm_npp_approx.stan")

fit_one <- function(replicate_id) {
  data <- replicate_data(replicate_id)
  start <- proc.time()[["elapsed"]]

  lognc <- map(a0_grid, function(a0) {
    lm_npp_lognc(
      mod = mod_prior, formula = formula, histdata = data$historical, a0 = a0,
      beta_sd = beta_sd,
      sigmasq_shape = sigmasq_shape, sigmasq_scale = sigmasq_scale,
      iter_warmup = mcmc_iter_warmup, iter_sampling = mcmc_iter_sampling, chains = 4,
      parallel_chains = 4, refresh = 0,
      show_messages = FALSE, show_exceptions = FALSE
    )
  }) |>
    bind_rows()

  fit <- lm_npp_approx(
    mod = mod_posterior, formula = formula,
    data_list = list(data$current, data$historical),
    a0_lognc = lognc$a0, lognc = matrix(lognc$lognc, ncol = 1),
    beta_sd = beta_sd,
    sigmasq_shape = sigmasq_shape, sigmasq_scale = sigmasq_scale,
    a0_shape1 = prior_eta[1], a0_shape2 = prior_eta[2],
    iter_warmup = mcmc_iter_warmup, iter_sampling = mcmc_iter_sampling, chains = 4,
    parallel_chains = 4, refresh = 0,
    show_messages = FALSE, show_exceptions = FALSE
  )

  samples <- as_tibble(fit) |>
    select(.chain, .iteration, .draw, `(Intercept)`, X1, sigmasq, eta = a0) |>
    pivot_longer(
      cols = -c(.chain, .iteration, .draw),
      names_to = "parameter",
      values_to = "value"
    )

  tibble(
    replicate = replicate_id,
    time_seconds = proc.time()[["elapsed"]] - start,
    lognc_min_ess_bulk = min(lognc$min_ess_bulk),
    lognc_max_rhat = max(lognc$max_Rhat),
    samples = list(samples)
  )
}

results <- future_map(replicates, fit_one, .options = furrr_options(seed = TRUE)) |>
  list_rbind()

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
write_parquet(results, file.path(
  output_dir, if (linear_grid) "results_approx_mcmc_linear_grid.parquet" else "results_approx_mcmc.parquet"
))
