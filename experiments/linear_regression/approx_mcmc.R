library(arrow)
library(cmdstanr)
library(tidyverse)
source("src/lm_npp_lognc.R")
source("src/lm_npp_approx.R")
source("src/mcmc_settings.R")

all_data <- read_parquet("data/linear_regression/all_data.parquet")

mod_prior <- cmdstan_model("src/lm_npp_prior.stan")
mod_posterior <- cmdstan_model("src/lm_npp_approx.stan")

results_approx <- list()

for (d in seq(10, 100, by = 10)) {
  set.seed(0)

  x_vars <- paste0("x_", 0:(d - 1))

  hist_data <- all_data |>
    filter(dim == d, dataset == "historical") |>
    select(y, all_of(x_vars))

  curr_data <- all_data |>
    filter(dim == d, dataset == "current") |>
    select(y, all_of(x_vars))

  data_list <- list(curr_data, hist_data)
  formula <- as.formula(paste("y ~", paste(x_vars, collapse = " + ")))

  lognc_fun <- function(a0, ...) {
    lm_npp_lognc(mod = mod_prior, formula = formula, histdata = hist_data, a0 = a0, ...)
  }

  time_approx <- system.time({
    a0_lognc <- lapply(
      X = a0_grid,
      FUN = lognc_fun,
      iter_warmup = mcmc_iter_warmup,
      iter_sampling = mcmc_iter_sampling,
      chains = 4,
      parallel_chains = 4,
      refresh = 0,
      show_messages = FALSE,
      show_exceptions = FALSE
    )

    a0_lognc <- data.frame(do.call(rbind, a0_lognc))
    message("p = ", d, " grid fits:")
    print(a0_lognc)

    fit_approx <- lm_npp_approx(
      mod = mod_posterior,
      formula = formula,
      data_list = data_list,
      a0_lognc = a0_lognc$a0,
      lognc = matrix(a0_lognc$lognc, ncol = 1),
      iter_warmup = mcmc_iter_warmup,
      iter_sampling = linear_mcmc_iter_sampling,
      chains = 4,
      parallel_chains = 4,
      refresh = 0,
      show_messages = FALSE,
      show_exceptions = FALSE
    )
  })

  results_approx[[length(results_approx) + 1]] <- list(
    dim = d,
    time_seconds = time_approx["elapsed"],
    samples = fit_approx |>
      as_tibble() |>
      select(-starts_with("z")) |>
      rename(eta = a0, logit_eta = logit_a0) |>
      mutate(log_sigma = 0.5 * log(sigmasq))
  )
}

results_approx_long <- lapply(results_approx, function(x) {
  x$samples <- x$samples |>
    pivot_longer(
      cols = -c(.chain, .iteration, .draw),
      names_to = "parameter",
      values_to = "value"
    )
  x
})

results_tbl <- tibble(
  dim = map_dbl(results_approx_long, "dim"),
  time_seconds = map_dbl(results_approx_long, ~ .x$time_seconds[["elapsed"]]),
  samples = map(results_approx_long, "samples")
)

write_parquet(results_tbl, "data/linear_regression/results_approx_mcmc.parquet")
