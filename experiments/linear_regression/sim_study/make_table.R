library(arrow)
library(dplyr)
library(tidyr)
library(purrr)
library(readr)
library(knitr)
library(scoringutils)
source("src/variational_density.R")

input_dir <- "data/linear_regression/sim_study"
quantile_level <- c(0.025, 0.25, 0.5, 0.75, 0.975)
targets <- c("intercept", "x0", "sigmasq", "eta")
mcmc_columns <- c(intercept = "(Intercept)", x0 = "X1",
                  sigmasq = "sigmasq", eta = "eta")
true_beta <- read_csv(file.path(input_dir, "true_beta.csv"), show_col_types = FALSE)$beta
true_values <- c(intercept = true_beta[1], x0 = true_beta[2],
                 sigmasq = 1, eta = NA_real_)

read_mcmc <- function(path, method) {
  result <- read_parquet(path)
  map_dfr(seq_len(nrow(result)), function(index) {
    result$samples[[index]] %>%
      filter(parameter %in% unname(mcmc_columns)) %>%
      mutate(
        replicate = result$replicate[index], method = method,
        target = recode(parameter, !!!setNames(names(mcmc_columns), mcmc_columns))
      )
  })
}

mcmc <- bind_rows(
  read_mcmc(file.path(input_dir, "results_approx_mcmc.parquet"), "Approx. MCMC"),
  read_mcmc(file.path(input_dir, "results_exact_mcmc.parquet"), "Exact MCMC")
)

mcmc_quantiles <- mcmc %>%
  group_by(method, replicate, target) %>%
  summarise(prediction = list(quantile(value, quantile_level, names = FALSE)),
            .groups = "drop") %>%
  mutate(quantile_level = list(quantile_level)) %>%
  unnest(c(prediction, quantile_level))

read_variational <- function(path, method) {
  fits <- readRDS(path)
  map_dfr(names(fits), function(replicate_id) {
    fit <- fits[[replicate_id]]
    map_dfr(targets, function(target) {
      parameter <- switch(target, intercept = "(Intercept)", x0 = "X1",
                          sigmasq = "log_sigma", eta = "logit_eta")
      marginal <- vnpp_marginal(fit, parameter)
      values <- qnorm(quantile_level, marginal["mean"], marginal["sd"])
      values <- switch(target, sigmasq = exp(2 * values), eta = plogis(values), values)
      tibble(replicate = as.integer(replicate_id), method = method,
             target = target, quantile_level = quantile_level,
             prediction = values)
    })
  })
}

quantiles <- bind_rows(
  mcmc_quantiles,
  read_variational(file.path(input_dir, "fit_variational.rds"), "Approx. VNPP"),
  read_variational(file.path(input_dir, "fit_variational_exact.rds"), "Exact VNPP")
) %>%
  mutate(true_value = unname(true_values[target]))

scored <- quantiles %>% filter(!is.na(true_value))
wis <- scored %>%
  as_forecast_quantile(
    forecast_unit = c("method", "target", "replicate"),
    observed = "true_value", predicted = "prediction",
    quantile_level = "quantile_level"
  ) %>%
  score() %>%
  summarise_scores(by = c("method", "target", "replicate")) %>%
  select(method, target, replicate, wis)

summary <- quantiles %>%
  group_by(method, target, replicate) %>%
  summarise(
    mean = prediction[quantile_level == 0.5],
    q025 = prediction[quantile_level == 0.025],
    q975 = prediction[quantile_level == 0.975],
    true_value = first(true_value),
    .groups = "drop"
  ) %>%
  mutate(
    bias = if_else(is.na(true_value), NA_real_, mean - true_value),
    coverage_95 = if_else(is.na(true_value), NA, true_value >= q025 & true_value <= q975)
  ) %>%
  left_join(wis, by = c("method", "target", "replicate"))

table <- summary %>%
  group_by(method, target) %>%
  summarise(
    mean_bias = mean(bias, na.rm = TRUE),
    mse = mean(bias^2, na.rm = TRUE),
    mean_wis = mean(wis, na.rm = TRUE),
    coverage_95 = mean(coverage_95, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  arrange(target, method)

dir.create("tables/linear_regression/sim_study", recursive = TRUE, showWarnings = FALSE)
writeLines(
  kable(table, format = "latex", booktabs = TRUE, digits = 3, row.names = FALSE),
  "tables/linear_regression/sim_study/linear_regression_simulation_summary.tex"
)
