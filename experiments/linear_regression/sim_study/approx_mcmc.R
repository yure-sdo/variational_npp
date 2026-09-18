library(arrow)
library(cmdstanr)
library(hdbayes)
library(tidyverse)
library(furrr)
library(future)
source("src/lm_npp_lognc.R")
source("src/lm_npp_approx.R")

data <- read_parquet("data/linear_regression/sim_study/sim_data.parquet")
replicates <- sort(unique(data$replicate))
x_vars <- paste0("X", 1:49)
formula <- as.formula(paste("y ~", paste(x_vars, collapse = " + ")))
a0_grid <- seq(0, 1, length.out = 20)

mod_prior <- cmdstan_model("src/lm_npp_prior.stan")
mod_posterior <- cmdstan_model("src/lm_npp_approx.stan")
outer_workers <- max(1, floor((availableCores() - 1) / 4))
plan(multisession, workers = outer_workers)

fit_one <- function(replicate_id) {
  historical <- data %>%
    filter(replicate == replicate_id, data_id %in% c("hist1", "hist2")) %>%
    select(y, all_of(x_vars))
  current <- data %>%
    filter(replicate == replicate_id, data_id == "current") %>%
    select(y, all_of(x_vars))

  logncfun <- function(a0, ...) {
    lm.npp.lognc(mod = mod_prior, formula = formula,
                 histdata = historical, a0 = a0, ...)
  }

  started <- proc.time()[["elapsed"]]
  normalizers <- map_dfr(a0_grid, logncfun,
    iter_warmup = 2000, iter_sampling = 2000, chains = 4,
    parallel_chains = 4, refresh = 0, show_messages = FALSE,
    show_exceptions = FALSE
  )
  fit <- lm.npp.approx(
    mod = mod_posterior, formula = formula,
    data.list = list(current, historical),
    a0.lognc = normalizers$a0,
    lognc = matrix(normalizers$lognc, ncol = 1),
    iter_warmup = 10000, iter_sampling = 10000, chains = 4,
    parallel_chains = 4, refresh = 0, show_messages = FALSE,
    show_exceptions = FALSE
  )

  samples <- as_tibble(fit) %>%
    select(.chain, .iteration, .draw, `(Intercept)`, all_of(x_vars), sigmasq, a0) %>%
    rename(eta = a0) %>%
    mutate(log_sigma = 0.5 * log(sigmasq)) %>%
    pivot_longer(
      cols = c(`(Intercept)`, all_of(x_vars), log_sigma, sigmasq, eta),
      names_to = "parameter", values_to = "value"
    )

  list(
    replicate = replicate_id,
    time_seconds = proc.time()[["elapsed"]] - started,
    samples = samples
  )
}

results <- future_map(replicates, fit_one, .options = furrr_options(seed = TRUE))
results <- tibble(
  replicate = map_int(results, "replicate"),
  time_seconds = map_dbl(results, "time_seconds"),
  samples = map(results, "samples")
)
write_parquet(results, "data/linear_regression/sim_study/results_approx_mcmc.parquet")
