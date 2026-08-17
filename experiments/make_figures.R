library(tidyverse)
library(patchwork)
library(arrow)
library(expm)
library(transport)
library(ggforce)
library(GGally)
library(ggh4x)

method_colors <- c("Variational" = "#377EB8", "Approx. MCMC" = "#E41A1C", "Exact MCMC" = "#4DAF4A")

# preprocessing -----------------------------------------------------------

variational_data <- read_parquet("data/linear_regression/results_variational.parquet")
approx_mcmc_data <- read_parquet("data/linear_regression/results_approx_mcmc.parquet")
exact_mcmc_data <- read_parquet("data/linear_regression/results_exact_mcmc.parquet")
exact_mcmc_long_data <- read_parquet("data/linear_regression/results_exact_mcmc_long.parquet")


time <- bind_rows(
  variational_data |> transmute(dim, time_seconds, method = "Variational"),
  approx_mcmc_data |>  transmute(dim, time_seconds, method = "Approx. MCMC"),
  tibble(dim = 10, time_seconds = NA, method = "Exact MCMC")
)

to_matrix <- function(x, dim_size) {
  if (is.matrix(x)) return(x)
  return(matrix(as.numeric(x), nrow = dim_size, ncol = dim_size))
}

calc_w2 <- function(mu1, Sigma1, mu2, Sigma2) {
  diff_mu <- as.numeric(mu1) - as.numeric(mu2)
  term1 <- sum(diff_mu^2)
  
  Sigma1_sqrt <- sqrtm(Sigma1)
  
  cross_term_inner <- Sigma1_sqrt %*% Sigma2 %*% Sigma1_sqrt
  cross_term <- sqrtm(cross_term_inner)
  
  term2 <- sum(diag(Sigma1 + Sigma2 - 2 * cross_term))
  
  return(sqrt(max(0, term1 + term2)))
}

w2_results <- list()

for (d in seq(10, 100, by = 10)) {
  row_exact_long <- exact_mcmc_long_data |> filter(dim == d)
  mu_exact_long <- unlist(row_exact_long$mean)
  cov_exact_long <- to_matrix(row_exact_long$cov[[1]], d + 1)
  
  row_exact <- exact_mcmc_data |> filter(dim == d)
  mu_exact <- unlist(row_exact$mean)
  cov_exact <- to_matrix(row_exact$cov[[1]], d + 1)
  
  row_var <- variational_data |> filter(dim == d)
  mu_var <- unlist(row_var$mean)
  cov_var <- to_matrix(row_var$cov[[1]], length(mu_var))
  
  row_approx <- approx_mcmc_data |> filter(dim == d)
  mu_approx <- unlist(row_approx$mean)
  cov_approx <- to_matrix(row_approx$cov[[1]], d + 1)
  
  w2_exact <- calc_w2(mu_exact, cov_exact, mu_exact_long, cov_exact_long) / sqrt(d)
  w2_var <- calc_w2(mu_var, cov_var, mu_exact_long, cov_exact_long) / sqrt(d)
  w2_approx <- calc_w2(mu_approx, cov_approx, mu_exact_long, cov_exact_long) / sqrt(d)
  
  w2_results[[length(w2_results) + 1]] <- tibble(
    dim = d,
    `Exact MCMC` = w2_exact,
    Variational = w2_var,
    `Approx. MCMC` = w2_approx
  )
}

df_w2 <- bind_rows(w2_results) %>%
  pivot_longer(cols = -dim, names_to = "method", values_to = "W2")

w2_pred_results <- list()

for (d in seq(10, 100, by = 10)) {
  row_exact_long <- exact_mcmc_long_data |> filter(dim == d)
  y_exact_long <- as.numeric(unlist(row_exact_long$y_samples))
  
  row_exact <- exact_mcmc_data |> filter(dim == d)
  y_exact <- as.numeric(unlist(row_exact$y_samples))
  val_exact <- wasserstein1d(y_exact, y_exact_long, p = 2)
  
  row_var <- variational_data |> filter(dim == d)
  y_var <- as.numeric(unlist(row_var$y_samples))
  val_var <- wasserstein1d(y_var, y_exact_long, p = 2)
  
  row_approx <- approx_mcmc_data |> filter(dim == d)
  y_approx <- as.numeric(unlist(row_approx$y_samples))
  val_approx <- wasserstein1d(y_approx, y_exact_long, p = 2)
  
  w2_pred_results[[length(w2_pred_results) + 1]] <- tibble(
    dim = d,
    `Exact MCMC` = val_exact,
    Variational = val_var,
    `Approx. MCMC` = val_approx
  )
}

df_w2_pred <- bind_rows(w2_pred_results) |> 
  pivot_longer(cols = -dim, names_to = "method", values_to = "W2")

dim_plot_idx = c(10, 20, 50, 100)

df_pred_density <- bind_rows(
  variational_data |> transmute(dim, method = "Variational", y = y_samples),
  approx_mcmc_data |> transmute(dim, method = "Approx. MCMC", y = y_samples),
  exact_mcmc_data |> transmute(dim, method = "Exact MCMC", y = y_samples)
) |> 
  filter(dim %in% dim_plot_idx) |>
  unnest(cols = y)

extract_beta1_params <- function(data, d, method_name) {
  row_data <- data |> filter(dim == d)
  if(nrow(row_data) == 0) return(NULL)
  mu <- unlist(row_data$mean)
  cov_mat <- to_matrix(row_data$cov[[1]], length(mu)) 
  tibble(
    dim = d,
    method = method_name,
    mean = mu[2], 
    sd = sqrt(cov_mat[2, 2]) 
  )
}

df_beta1_params_list <- list()

for (d in dim_plot_idx) {
  df_beta1_params_list[[length(df_beta1_params_list) + 1]] <- extract_beta1_params(variational_data, d, "Variational")
  df_beta1_params_list[[length(df_beta1_params_list) + 1]] <- extract_beta1_params(approx_mcmc_data, d, "Approx. MCMC")
  df_beta1_params_list[[length(df_beta1_params_list) + 1]] <- extract_beta1_params(exact_mcmc_data, d, "Exact MCMC")
}

df_beta1_params <- bind_rows(df_beta1_params_list)

df_beta1_density <- df_beta1_params |>
  group_by(dim, method) |>
  reframe(
    x = seq(mean - 4 * sd, mean + 4 * sd, length.out = 200),
    density = dnorm(x, mean = mean, sd = sd)
  )

# linear regression -------------------------------------------------------

plot_time <- ggplot(time, aes(x = dim, y = time_seconds, color = method)) +
  geom_line(linewidth = 1) +
  geom_point(size = 3) +
  scale_x_continuous(breaks = seq(10, 100, by = 10)) +
  labs(x = "Dimension (p)", y = "Time (seconds)") +
  theme_minimal() +
  scale_color_manual(values = method_colors) 

plot_w2 <- ggplot(df_w2, aes(x = dim, y = W2, color = method)) +
  geom_line(linewidth = 1) +
  geom_point(size = 3) +
  scale_y_continuous(limits = c(0, 0.03)) +
  scale_x_continuous(breaks = seq(10, 100, by = 10)) +
  labs(x = "Dimension (p)", y = expression(W[2] / sqrt(p))) +
  theme_minimal() +
  scale_color_manual(values = method_colors)

plot_w2_pred <- ggplot(df_w2_pred, aes(x = dim, y = W2, color = method)) +
  geom_line(linewidth = 1) +
  geom_point(size = 3) +
  scale_y_continuous(limits = c(0, 0.05)) +
  scale_x_continuous(breaks = seq(10, 100, by = 10)) +
  labs(x = "Dimension (p)", y = expression(W[2])) +
  theme_minimal() +
  scale_color_manual(values = method_colors)

combined_plot <- (plot_time + plot_w2 + plot_w2_pred) +
  plot_layout(ncol = 3, guides = "collect") &
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    legend.text = element_text(size = 10),
    panel.grid.major.x = element_blank(),
    panel.grid.minor.x = element_blank()
  )

plot_pred <- ggplot(df_pred_density, aes(x = y, color = method)) +
  geom_density(linewidth = 1) +
  facet_wrap(~ dim, scales = "free", ncol = 4,
             labeller = labeller(dim = function(x) paste0("p = ", x))) +
  labs(x = "y", y = "Density") +
  scale_x_continuous(n.breaks = 6) +
  theme_minimal() +
  theme(
    legend.title = element_blank(),
    legend.position = "bottom",
    legend.text = element_text(size = 10),
    strip.text = element_text(size = 12, face = "bold"),
    panel.grid.minor = element_blank()
  ) +
  scale_color_manual(values = method_colors)

plot_beta1 <- ggplot(df_beta1_density, aes(x = x, y = density, color = method)) +
  geom_line(linewidth = 1) +
  facet_wrap(~ dim, scales = "free", ncol = 4,
             labeller = labeller(dim = function(x) paste0("p = ", x))) +
  labs(x = expression(beta[1]), y = "Density") +
  scale_x_continuous(n.breaks = 4) +
  theme_minimal() +
  theme(
    legend.title = element_blank(),
    legend.position = "bottom",
    legend.text = element_text(size = 10),
    strip.text = element_text(size = 12, face = "bold"),
    panel.grid.minor = element_blank()
  ) +
  scale_color_manual(values = method_colors)

ggsave("figures/linear_regression_comparison.png", plot = combined_plot, width = 12, height = 5)
ggsave("figures/linear_regression_predictives.png", plot = plot_pred, width = 10, height = 3)
ggsave("figures/linear_regression_beta1.png", plot = plot_beta1, width = 10, height = 3)

# logistic regression -----------------------------------------------------

variational_samples <- read_parquet("data/logistic_regression/samples_variational.parquet")
mcmc_samples <- read_parquet("data/logistic_regression/samples_approx_mcmc.parquet")

params <- c("(Intercept)", "age", "race", "treatment", "cd4", "eta")

all_samples <- bind_rows(
  variational_samples |> mutate(method = "Variational"),
  mcmc_samples |> mutate(method = "Approx. MCMC")
) |> 
  pivot_longer(
    cols = all_of(params),
    names_to = "parameter",
    values_to = "value"
  ) |> 
  mutate(parameter = factor(parameter, levels = params))

log_reg_marginals <- ggplot(all_samples, aes(x = value, color = method, fill = method)) +
  geom_density(alpha = 0.25) +
  facet_wrap(~ parameter, scales = "free", ncol = 2,
             labeller = as_labeller(function(x) ifelse(x == "eta", "\u03b7", x))) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    strip.text = element_text(size = 12, face = "bold")
  ) +
  scale_color_manual(values = method_colors) +
  scale_fill_manual(values = method_colors) +
  labs(x = NULL, y = "Density")

wide_samples <- bind_rows(
  variational_samples |> mutate(method = "Variational"),
  mcmc_samples        |> mutate(method = "Approx. MCMC")
)

contour_fn <- function(data, mapping, ...) {
  ggplot(data = data, mapping = mapping) +
    geom_density_2d(linewidth = 0.5, ...) +
    theme_minimal()
}

diag_fn <- function(data, mapping, ...) {
  ggplot(data = data, mapping = mapping) +
    geom_density(linewidth = 0.5, ...) +
    theme_minimal()
}

log_reg_bivariate <- ggpairs(
  wide_samples |> mutate(eta_logit = log(eta / (1 - eta))),
  columns  = c("(Intercept)", "age", "race", "treatment", "cd4", "eta_logit"),
  mapping  = aes(color = method),
  upper    = list(continuous = wrap(contour_fn)),
  lower    = list(continuous = "blank"),
  diag     = list(continuous = wrap(diag_fn, alpha = 0.25)),
  labeller = as_labeller(function(x) ifelse(x == "eta", "logit(\u03b7)", x)),
  legend = c(1, 1)
) +
  scale_color_manual(values = method_colors) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    legend.title    = element_blank(),
    strip.text      = element_text(size = 12, face = "bold"),
    axis.text       = element_blank(),
    axis.ticks      = element_blank()
  )

or_samples <- all_samples |>
  mutate(
    value = case_when(
      parameter == "(Intercept)" ~ value,
      parameter == "eta" ~ value,
      TRUE ~ exp(value)
    ),
    parameter = case_when(
      parameter == "(Intercept)" ~ "(Intercept)",
      parameter == "eta" ~ "eta",
      TRUE ~ paste0("OR(", parameter, ")")
    )
  )

or_order <- c("(Intercept)", "OR(age)", "OR(race)", "OR(treatment)", "OR(cd4)", "eta")

or_samples <- or_samples |> 
  mutate(parameter = factor(parameter, levels = or_order))

scales_list <- setNames(
  lapply(levels(all_samples$parameter), function(p) {
    if (!p %in% c("eta", "(Intercept)")) scale_x_continuous(limits = c(-1, 3)) else scale_x_continuous()
  }),
  levels(all_samples$parameter)
)

log_reg_or <- ggplot(or_samples, aes(x = value, color = method, fill = method)) +
  geom_vline(
    data = ~ filter(.x, parameter %in% c("OR(age)", "OR(race)", "OR(treatment)", "OR(cd4)")),
    aes(xintercept = 1), linetype = "dashed", color = "black", linewidth = 0.7
  ) +
  geom_density(alpha = 0.25) +
  facet_wrap(~ parameter, scales = "free", ncol = 2,
             labeller = as_labeller(function(x) ifelse(x == "eta", "\u03b7", x))) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    strip.text = element_text(size = 12, face = "bold")
  ) +
  facetted_pos_scales(x = scales_list) +
  scale_color_manual(values = method_colors) +
  scale_fill_manual(values = method_colors) +
  labs(x = NULL, y = "Density")

ggsave("figures/logistic_regression_marginals.png", log_reg_marginals, width = 10, height = 6)
ggsave("figures/logistic_regression_bivariates.png", log_reg_bivariate, width = 10, height = 10)
ggsave("figures/logistic_regression_odds_ratio.png", log_reg_or, width = 10, height = 6)

# poisson regression ------------------------------------------------------

variational_samples <- read_parquet("data/poisson_regression/samples_variational.parquet")
mcmc_samples <- read_parquet("data/poisson_regression/samples_approx_mcmc.parquet")

params <- c("(Intercept)", "interval(0.26, 0.54]", "interval(0.54, 0.89]",
            "interval(0.89, 1.63]", "interval(1.63, inf]", "treatment",
            "sex", "cage", "node_bin", "eta")

all_samples <- bind_rows(
  variational_samples |> mutate(method = "Variational"),
  mcmc_samples |> mutate(method = "Approx. MCMC")
) |> 
  pivot_longer(
    cols = all_of(params),
    names_to = "parameter",
    values_to = "value"
  ) |> 
  mutate(parameter = factor(parameter, levels = params))

poi_reg_marginals <- ggplot(all_samples, aes(x = value, color = method, fill = method)) +
  geom_density(alpha = 0.25) +
  facet_wrap(~ parameter, scales = "free", ncol = 2,
             labeller = as_labeller(function(x) ifelse(x == "eta", "\u03b7", x))) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    strip.text = element_text(size = 12, face = "bold")
  ) +
  scale_color_manual(values = method_colors) +
  scale_fill_manual(values = method_colors) +
  labs(x = NULL, y = "Density")

ggsave("figures/poisson_regression_marginals.png", poi_reg_marginals, width = 10, height = 8)