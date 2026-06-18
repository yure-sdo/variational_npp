library(tidyverse)
library(posterior)
library(arrow)
library(knitr)
library(kableExtra)

variational_data <- read_parquet("data/linear_regression/results_variational.parquet")
approx_mcmc_data <- read_parquet("data/linear_regression/results_approx_mcmc.parquet")
exact_mcmc_data <- read_parquet("data/linear_regression/results_exact_mcmc.parquet")

mcse_mcmc <- function(vec, n_iter = 10000, n_chains = 4) {
  m <- matrix(vec, nrow = n_iter, ncol = n_chains)
  posterior::mcse_mean(posterior::as_draws_matrix(m))
}

df_summary_var <- variational_data |>
  transmute(dim, method = "Variational", y = y_samples) |>
  unnest(y) |>
  group_by(method, dim) |>
  summarise(
    q2 = quantile(y, 0.025), q50 = median(y), q97 = quantile(y, 0.975),
    mean = mean(y), sd = sd(y), mcse = sd / sqrt(n()),
    .groups = "drop"
  )

df_summary_mcmc <- bind_rows(
  approx_mcmc_data |> transmute(dim, method = "Approx. MCMC", y_samples),
  exact_mcmc_data |> transmute(dim, method = "Exact MCMC", y_samples)
) |>
  rowwise() |>
  mutate(
    q2 = quantile(y_samples, 0.025),
    q50 = median(y_samples),
    q97 = quantile(y_samples, 0.975),
    mean = mean(y_samples),
    sd = sd(y_samples),
    mcse = mcse_mcmc(y_samples)
  ) |>
  ungroup() |>
  select(-y_samples)

df_summary <- bind_rows(df_summary_var, df_summary_mcmc)


df_summary |>
  arrange(dim, method) |>
  mutate(
    across(c(q2, q50, q97, mean, sd), ~ sprintf("%.3f", .)),
    mcse = sprintf("%.2e", mcse),
    mcse = paste0("$", gsub("e", "\\\\times 10^{", mcse), "}$") |>
      gsub("\\\\times 10\\^\\{\\+?(-?)0*([0-9]+)\\}", "\\\\times 10^{\\1\\2}", .)
  ) |>
  select(dim, method, q2, q50, q97, mean, sd, mcse) |>
  kable(
    format = "latex",
    booktabs = TRUE,
    escape = FALSE,
    col.names = c("Dimension", "Method", "2.5%", "Median", "97.5%", "Mean", "SD", "MCSE"),
    caption = "Comparison of Posterior Summaries Across Inference Methods",
    label = "tab:method_comparison",
    align = "llrrrrrr"
  ) |>
  collapse_rows(columns = 1, valign = "top", latex_hline = "major")
