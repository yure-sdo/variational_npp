library(arrow)
library(ggplot2)
library(patchwork)
source("src/variational_density.R")
source("src/plot_colors.R")

input_dir <- "data/linear_regression"

fits <- list(
  "VNPP" = readRDS(file.path(input_dir, "fit_variational.rds")),
  "Exact VNPP" = readRDS(file.path(input_dir, "fit_variational_exact.rds"))
)

approx <- read_parquet(file.path(input_dir, "results_approx_mcmc.parquet"))
exact <- read_parquet(file.path(input_dir, "results_exact_mcmc.parquet"))
reference <- read_parquet(file.path(input_dir, "results_exact_mcmc_long.parquet"))

dimensions <- sort(approx$dim)

colors <- method_colors[c("VNPP", "Exact VNPP", "Approx. MCMC", "Exact MCMC")]

selected_dimensions <- c(10, 20, 50, 100)

mean_marginal_wasserstein <- function(location, covariance, target_mean, target_covariance) {
  marginal_distances <- sqrt((location - target_mean)^2 +
    (sqrt(diag(covariance)) - sqrt(diag(target_covariance)))^2)
  mean(marginal_distances)
}

normal_quadrature <- function(n = 80) {
  jacobi <- matrix(0, n, n)
  jacobi[cbind(seq_len(n - 1), 2:n)] <- sqrt(seq_len(n - 1))
  decomposition <- eigen(jacobi + t(jacobi), symmetric = TRUE)
  list(nodes = decomposition$values, weights = decomposition$vectors[1, ]^2)
}

quadrature <- normal_quadrature()

predictive_mixture <- function(fit, beta_indices) {
  noise_index <- match("log_sigma", fit$param_names)
  covariance <- fit$covariance_matrix
  noise_variance <- covariance[noise_index, noise_index]
  cross_covariance <- sum(covariance[beta_indices, noise_index])
  conditional_variance <- sum(covariance[beta_indices, beta_indices]) -
    cross_covariance^2 / noise_variance
  log_sigma <- fit$loc[noise_index] + sqrt(noise_variance) * quadrature$nodes
  list(
    mean = sum(fit$loc[beta_indices]) +
      cross_covariance / sqrt(noise_variance) * quadrature$nodes,
    sd = sqrt(pmax(0, conditional_variance) + exp(2 * log_sigma)),
    weights = quadrature$weights
  )
}

mixture_evaluate <- function(x, mixture, cumulative = FALSE) {
  evaluate <- if (cumulative) pnorm else dnorm
  result <- numeric(length(x))
  for (j in seq_along(mixture$weights)) {
    result <- result + mixture$weights[j] *
      evaluate(x, mixture$mean[j], mixture$sd[j])
  }
  result
}

mixture_quantiles <- function(probabilities, mixture) {
  limits <- range(mixture$mean - 9 * mixture$sd, mixture$mean + 9 * mixture$sd)
  grid <- seq(limits[1], limits[2], length.out = 32769)
  cdf <- mixture_evaluate(grid, mixture, cumulative = TRUE)
  approx(cdf, grid, xout = probabilities, ties = "ordered", rule = 2)$y
}

mcmc_matrix <- function(samples, parameters) {
  columns <- lapply(parameters, function(parameter) {
    rows <- samples[samples$parameter == parameter, ]
    rows <- rows[order(rows$.chain, rows$.draw), ]
    list(key = paste(rows$.chain, rows$.draw), value = rows$value)
  })
  result <- do.call(cbind, lapply(columns, `[[`, "value"))
  colnames(result) <- parameters
  result
}

metrics <- coefficient_curves <- predictive_curves <- list()

probabilities <- (seq_len(16384) - 0.5) / 16384

set.seed(2026)

for (dimension in dimensions) {
  beta_names <- c("(Intercept)", paste0("x_", 0:(dimension - 1)))
  n_beta <- length(beta_names)
  
  exact_row <- match(dimension, exact$dim)
  reference_row <- match(dimension, reference$dim)
  approx_row <- match(dimension, approx$dim)
  
  target_mean <- reference$mean[[reference_row]]
  target_covariance_values <- reference$cov[[reference_row]]
  target_covariance <- matrix(target_covariance_values,
                              nrow = length(target_mean),
                              ncol = length(target_mean))
  target_predictive <- quantile(reference$y_samples[[reference_row]],
                                probabilities, names = FALSE)
  
  approx_draws <- mcmc_matrix(
    approx$samples[[approx_row]], c(beta_names, "log_sigma"))
  approx_beta_draws <- approx_draws[, beta_names, drop = FALSE]
  
  exact_draws <- mcmc_matrix(
    exact$samples[[exact_row]], c(beta_names, "log_sigma"))
  exact_beta_draws <- exact_draws[, beta_names, drop = FALSE]

  approx_predictive <- rowSums(approx_beta_draws) +
    rnorm(nrow(approx_draws), sd = exp(approx_draws[, "log_sigma"]))
  
  exact_predictive <- rowSums(exact_beta_draws) +
    rnorm(nrow(exact_draws), sd = exp(exact_draws[, "log_sigma"]))
  
  summaries <- list(
    "Approx. MCMC" = list(mean = colMeans(approx_beta_draws),
                          covariance = cov(approx_beta_draws),
                          time = approx$time_seconds[approx_row],
                          predictive = approx_predictive),
    "Exact MCMC" = list(mean = colMeans(exact_beta_draws),
                         covariance = cov(exact_beta_draws),
                         time = exact$time_seconds[exact_row],
                         predictive = exact_predictive)
  )
  
  for (method in names(fits)) {
    fit <- fits[[method]][[as.character(dimension)]]
    validate_variational_fit(fit)
    indices <- match(beta_names, fit$param_names)
    summaries[[method]] <- list(mean = fit$loc[indices],
      covariance = fit$covariance_matrix[indices, indices], time = fit$time_seconds,
      mixture = predictive_mixture(fit, indices))
  }
  
  beta_limits <- range(vapply(summaries, function(s) {
    s$mean[2] + c(-4, 4) * sqrt(s$covariance[2, 2])
  }, numeric(2)))
  beta_grid <- seq(beta_limits[1], beta_limits[2], length.out = 1024)

  predictive_limits <- range(unlist(lapply(summaries, function(summary) {
    if (!is.null(summary$mixture)) {
      mixture_quantiles(c(0.0001, 0.9999), summary$mixture)
    } else {
      quantile(summary$predictive, c(0.0001, 0.9999), names = FALSE)
    }
  })))
  predictive_grid <- seq(predictive_limits[1], predictive_limits[2],
                         length.out = 2048)
  
  for (method in names(summaries)) {
    summary <- summaries[[method]]
    
    predictive_quantiles <- if (!is.null(summary$mixture)) {
      mixture_quantiles(probabilities, summary$mixture)
    } else quantile(summary$predictive, probabilities, names = FALSE)
    
    metrics[[length(metrics) + 1]] <- data.frame(
      dim = dimension, method = method, time = summary$time,
      coefficient_w2 = mean_marginal_wasserstein(summary$mean, summary$covariance,
        target_mean, target_covariance),
      predictive_w2 = sqrt(mean((predictive_quantiles - target_predictive)^2)))
    
    if (!dimension %in% selected_dimensions) next
    coefficient_curves[[length(coefficient_curves) + 1]] <- data.frame(
      dim = dimension, method = method, value = beta_grid,
      density = dnorm(beta_grid, summary$mean[2], sqrt(summary$covariance[2, 2])))
    
    if (!is.null(summary$mixture)) {
      grid <- predictive_grid
      density_values <- mixture_evaluate(grid, summary$mixture)
    } else {
      estimate <- density(summary$predictive, from = predictive_limits[1],
                          to = predictive_limits[2], n = length(predictive_grid))
      grid <- estimate$x
      density_values <- estimate$y
    }
    
    predictive_curves[[length(predictive_curves) + 1]] <- data.frame(
      dim = dimension, method = method, value = grid, density = density_values)
  }
}

metrics <- do.call(rbind, metrics)

plot_style <- function() {
  list(scale_color_manual(values = colors, limits = names(colors)),
       labs(color = NULL), theme_minimal(base_size = 12),
       theme(legend.position = "bottom", panel.grid.minor = element_blank(),
             strip.text = element_text(face = "bold")))
}

comparison_panel <- function(variable, label) {
  ggplot(metrics, aes(dim, .data[[variable]], color = method)) +
    geom_line(linewidth = 1) + geom_point(size = 3) +
    scale_x_continuous(breaks = dimensions) +
    scale_y_continuous(limits = c(0, NA)) +
    labs(x = "p", y = label) + plot_style()
}

comparison <- (comparison_panel("time", "Time (seconds)") +
  comparison_panel("coefficient_w2", expression("Average " * W[2])) +
  comparison_panel("predictive_w2", expression(W[2]))) +
  plot_layout(guides = "collect") & theme(legend.position = "bottom")

curve_plot <- function(curves, x_label) {
  ggplot(do.call(rbind, curves), aes(value, density, color = method)) +
    geom_line(linewidth = 1) +
    facet_wrap(~dim, ncol = 4, scales = "free",
               labeller = labeller(dim = function(x) paste("p =", x))) +
    labs(x = x_label, y = "Density") + plot_style()
}

plots <- list(linear_regression_comparison = comparison,
              linear_regression_predictives = curve_plot(predictive_curves, "y"),
              linear_regression_beta1 = curve_plot(coefficient_curves, expression(beta[1])))

dir.create("figures/linear_regression", showWarnings = FALSE)

for (name in names(plots)) {
  is_comparison <- name == "linear_regression_comparison"
  for (extension in c("png", "pdf")) {
    ggsave(file.path("figures/linear_regression", paste0(name, ".", extension)), plots[[name]],
           width = if (is_comparison) 12 else 10,
           height = if (is_comparison) 5 else 3, dpi = 300)
  }
}

marginal_dimensions <- c(10, 20, 50, 100)
marginal_parameters <- c("(Intercept)", "x_0", "log_sigma", "logit_eta")
marginal_labels <- c("'Intercept'", "x[0]", "sigma^2", "bold(eta)")

original_scale <- function(z, parameter) {
  switch(parameter, log_sigma = exp(2 * z), logit_eta = plogis(z), z)
}

density_jacobian <- function(z, parameter) {
  switch(
    parameter,
    log_sigma = 1 / (2 * exp(2 * z)),
    logit_eta = 1 / (plogis(z) * plogis(-z)),
    rep(1, length(z))
  )
}

marginal_curves <- list()
marginal_panel_levels <- character()

for (dimension in marginal_dimensions) {
  approx_samples <- approx$samples[[match(dimension, approx$dim)]]
  exact_samples <- exact$samples[[match(dimension, exact$dim)]]

  for (index in seq_along(marginal_parameters)) {
    parameter <- marginal_parameters[index]
    panel <- paste0("atop(p == ", dimension, ", ", marginal_labels[index], ")")
    marginal_panel_levels <- c(marginal_panel_levels, panel)
    draws <- list(
      "Approx. MCMC" = approx_samples$value[approx_samples$parameter == parameter],
      "Exact MCMC" = exact_samples$value[exact_samples$parameter == parameter]
    )
    gaussian <- lapply(fits, function(result) {
      fit <- result[[as.character(dimension)]]
      parameter_index <- match(parameter, fit$param_names)
      c(mean = fit$loc[parameter_index],
        sd = sqrt(fit$covariance_matrix[parameter_index, parameter_index]))
    })
    limits <- range(
      unlist(lapply(draws, function(values) range(values) + c(-3, 3) * bw.nrd0(values))),
      unlist(lapply(gaussian, function(g) g["mean"] + c(-4, 4) * g["sd"]))
    )
    z <- seq(limits[1], limits[2], length.out = 2048)
    densities <- c(
      lapply(draws, function(values) {
        estimate <- density(values, from = limits[1], to = limits[2], n = length(z))
        pmax(0, estimate$y)
      }),
      lapply(gaussian, function(g) dnorm(z, mean = g["mean"], sd = g["sd"]))
    )
    for (method in names(densities)) {
      marginal_curves[[length(marginal_curves) + 1]] <- data.frame(
        dim = dimension, parameter = parameter, panel = panel, method = method,
        value = original_scale(z, parameter),
        density = densities[[method]] * density_jacobian(z, parameter)
      )
    }
  }
}

marginal_densities <- do.call(rbind, marginal_curves)
marginal_densities$panel <- factor(marginal_densities$panel,
                                   levels = marginal_panel_levels)
marginal_densities$method <- factor(marginal_densities$method,
                                    levels = names(colors))
eta_panels <- unique(marginal_densities$panel[
  marginal_densities$parameter == "logit_eta"])
eta_bounds <- expand.grid(panel = eta_panels, value = c(0, 1))
eta_bounds$density <- 0

marginal_plot <- ggplot(
  marginal_densities, aes(value, density, color = method, linetype = method)
) +
  geom_line(linewidth = 0.7) +
  geom_blank(data = eta_bounds, aes(value, density), inherit.aes = FALSE) +
  facet_wrap(~ panel, ncol = 4, scales = "free", labeller = label_parsed) +
  scale_color_manual(values = colors, drop = FALSE) +
  scale_linetype_manual(values = c("solid", "dashed", "dotdash", "longdash"),
                        drop = FALSE) +
  scale_x_continuous(n.breaks = 4, expand = expansion(mult = 0)) +
  scale_y_continuous(n.breaks = 3, expand = expansion(mult = c(0, 0.05))) +
  coord_cartesian(clip = "off") +
  labs(x = NULL, y = "Density", color = NULL, linetype = NULL) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom", panel.grid.minor = element_blank(),
        plot.margin = margin(5.5, 14, 5.5, 5.5))

for (extension in c("png", "pdf")) {
  ggsave(file.path("figures/linear_regression",
                   paste0("linear_regression_marginals.", extension)),
         marginal_plot, width = 12,
         height = 2.2 * length(marginal_dimensions) + 0.6, dpi = 300)
}
