library(arrow)
library(dplyr)
library(tidyr)
library(purrr)
library(knitr)
library(kableExtra)
library(scoringutils)
source("src/variational_density.R")
source("experiments/linear_regression/sim_study/settings.R")

input_dir <- output_dir
quantile_level <- c(0.025, 0.25, 0.5, 0.75, 0.975)
targets <- c("intercept", "x1", "sigma")
# The MCMC samples sigma^2; its square root is taken below.
mcmc_parameters <- c(intercept = "(Intercept)", x1 = "X1", sigma = "sigmasq")
vnpp_parameters <- c(intercept = "(Intercept)", x1 = "X1", sigma = "log_sigma")

mcmc_files <- c(
  "Exact MCMC" = "results_exact_mcmc.parquet",
  "Approx. MCMC" = "results_approx_mcmc.parquet"
)
vnpp_files <- c("Exact VNPP" = "fit_variational_exact.rds", "VNPP" = "fit_variational.rds")
method_levels <- c("Approx. MCMC", "Exact MCMC", "VNPP", "Exact VNPP")

mcmc_results <- map(mcmc_files, \(file) read_parquet(file.path(input_dir, file)))
vnpp_fits <- map(vnpp_files, \(file) readRDS(file.path(input_dir, file)))
# Replicates that every method fitted.
replicates <- Reduce(intersect, c(
  map(mcmc_results, \(results) results$replicate),
  map(vnpp_fits, \(fits) as.integer(names(fits)))
))
message("Scoring ", length(replicates), " replicates")

mcmc_quantiles <- function(results, method) {
  results <- filter(results, replicate %in% replicates)
  map2(results$replicate, results$samples, function(replicate_id, samples) {
    samples |>
      filter(parameter %in% mcmc_parameters) |>
      mutate(
        target = names(mcmc_parameters)[match(parameter, mcmc_parameters)],
        value = replace(value, target == "sigma", sqrt(value[target == "sigma"]))
      ) |>
      group_by(target) |>
      reframe(
        quantile_level = quantile_level,
        prediction = quantile(value, quantile_level, names = FALSE)
      ) |>
      mutate(replicate = replicate_id, method = method)
  }) |>
    list_rbind()
}

# VNPP marginals are Gaussian on the latent scale; quantiles transform directly.
vnpp_quantiles <- function(fits, method) {
  map(as.character(replicates), function(replicate_id) {
    map(targets, function(target) {
      marginal <- vnpp_marginal(fits[[replicate_id]], vnpp_parameters[[target]])
      values <- qnorm(quantile_level, marginal["mean"], marginal["sd"])
      if (target == "sigma") {
        values <- exp(values)
      }
      tibble(
        target = target, quantile_level = quantile_level, prediction = values,
        replicate = as.integer(replicate_id), method = method
      )
    }) |>
      list_rbind()
  }) |>
    list_rbind()
}

# True values on each replicate's standardised scale (see settings.R).
truth <- map(replicates, function(replicate_id) {
  values <- true_values(replicate_id)
  tibble(replicate = replicate_id, target = names(values), true_value = unname(values))
}) |>
  list_rbind()

quantiles <- c(imap(mcmc_results, mcmc_quantiles), imap(vnpp_fits, vnpp_quantiles)) |>
  list_rbind() |>
  left_join(truth, by = c("replicate", "target"))

wis <- quantiles |>
  as_forecast_quantile(
    forecast_unit = c("method", "target", "replicate"),
    observed = "true_value", predicted = "prediction",
    quantile_level = "quantile_level"
  ) |>
  score() |>
  summarise_scores(by = c("method", "target", "replicate")) |>
  select(method, target, replicate, wis)

summary <- quantiles |>
  group_by(method, target, replicate) |>
  summarise(
    median = prediction[quantile_level == 0.5],
    q025 = prediction[quantile_level == 0.025],
    q975 = prediction[quantile_level == 0.975],
    true_value = first(true_value),
    .groups = "drop"
  ) |>
  mutate(
    bias = median - true_value,
    coverage_95 = true_value >= q025 & true_value <= q975
  ) |>
  left_join(wis, by = c("method", "target", "replicate"))

parameter_labels <- c(intercept = "$\\beta_0$", x1 = "$\\beta_1$", sigma = "$\\sigma$")

table <- summary |>
  group_by(method, target) |>
  summarise(
    mean_bias = mean(bias),
    mse = mean(bias^2),
    mean_wis = mean(wis),
    coverage_95 = mean(coverage_95),
    .groups = "drop"
  ) |>
  mutate(
    parameter = factor(unname(parameter_labels[target]), parameter_labels),
    method = factor(method, method_levels)
  ) |>
  arrange(parameter, method) |>
  select(parameter, method, mean_bias, mse, mean_wis, coverage_95) |>
  mutate(across(where(is.numeric), \(x) sprintf("%.3f", x)))

output_file <- file.path(
  "tables/linear_regression/sim_study", paste0("lin_reg_sim_", scenario, "_table.tex")
)
dir.create(dirname(output_file), recursive = TRUE, showWarnings = FALSE)
latex <- kable(
  table,
  format = "latex",
  booktabs = TRUE,
  escape = FALSE,
  row.names = FALSE,
  col.names = c("Parameter", "Method", "Bias", "MSE", "WIS", "Coverage (95\\%)"),
  align = "llrrrc"
) |>
  collapse_rows(columns = 1, valign = "top", latex_hline = "major")

caption <- paste0(
  "\\textbf{Linear regression simulation study, ",
  c(incompat = "incompatible", compat = "compatible")[[scenario]],
  " historical data.} Bias and mean squared error ",
  "(MSE) of the posterior median, weighted interval score (WIS) and empirical ",
  "coverage of the central 95\\% credible interval, average over ",
  length(replicates), " replicates."
)
writeLines(c(
  "\\begin{table}[H]",
  "\\centering",
  latex,
  paste0("\\caption{", caption, "}"),
  paste0("\\label{tab:lin_reg_sim_", scenario, "}"),
  "\\end{table}"
), output_file)
