library(arrow)
library(cmdstanr)
library(hdbayes)
library(tidyverse)
library(furrr)
library(future)

data <- read_parquet("data/linear_regression/sim_study/sim_data.parquet")
replicates <- sort(unique(data$replicate))
x_vars <- paste0("X", 1:49)
formula <- as.formula(paste("y ~", paste(x_vars, collapse = " + ")))
outer_workers <- max(1, floor((availableCores() - 1) / 4))
plan(multisession, workers = outer_workers)

fit_one <- function(replicate_id) {
  historical <- data %>%
    filter(replicate == replicate_id, data_id %in% c("hist1", "hist2")) %>%
    select(y, all_of(x_vars))
  current <- data %>%
    filter(replicate == replicate_id, data_id == "current") %>%
    select(y, all_of(x_vars))

  started <- proc.time()[["elapsed"]]
  fit <- lm.npp(
    formula = formula,
    data.list = list(current, historical),
    iter_warmup = 10000,
    iter_sampling = 10000,
    chains = 4,
    parallel_chains = 4,
    refresh = 0,
    show_messages = FALSE,
    show_exceptions = FALSE
  )

  samples <- as_tibble(fit) %>%
    select(.chain, .iteration, .draw, `(Intercept)`, all_of(x_vars), sigmasq,
           a0_hist_1) %>%
    rename(eta = a0_hist_1) %>%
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
write_parquet(results, "data/linear_regression/sim_study/results_exact_mcmc.parquet")
