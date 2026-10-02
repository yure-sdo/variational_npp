library(arrow)
library(ggplot2)
library(patchwork)
source("src/variational_density.R")
source("src/plot_colours.R")

input_dir <- "data/linear_regression"

fits <- list(
  "VNPP" = readRDS(file.path(input_dir, "fit_variational.rds")),
  "Exact VNPP" = readRDS(file.path(input_dir, "fit_variational_exact.rds"))
)

approx <- read_parquet(file.path(input_dir, "results_approx_mcmc.parquet"))
exact <- read_parquet(file.path(input_dir, "results_exact_mcmc.parquet"))
all_data <- read_parquet(file.path(input_dir, "all_data.parquet"))

dimensions <- sort(approx$dim)

colours <- method_colours[c("VNPP", "Exact VNPP", "Approx. MCMC", "Exact MCMC")]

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

# The prior of exact_mcmc.R (the hdbayes::lm.npp defaults):
# beta | sigma^2 ~ N(0, sigma^2 V0) with V0 = 100 I, sigma^2 ~ InvGamma(2.1, 1.1)
# and eta ~ Beta(1, 1).
prior_variance <- 100
sigmasq_shape <- 2.1
sigmasq_scale <- 1.1
eta_grid <- (seq_len(4000) - 0.5) / 4000

# Normal-inverse-gamma update with data summarised by X'X, X'y, y'y and n (a
# likelihood raised to the power eta enters as eta times each). log_z is the
# log of the integral of the likelihood times the prior.
nig_update <- function(XtX, Xty, yy, n) {
  cholesky <- chol(diag(1 / prior_variance, nrow(XtX)) + XtX)
  mean <- backsolve(cholesky, forwardsolve(t(cholesky), Xty))
  shape <- sigmasq_shape + n / 2
  rate <- sigmasq_scale + 0.5 * (yy - sum(mean * Xty))
  log_z <- -n / 2 * log(2 * pi) - nrow(XtX) / 2 * log(prior_variance) -
    sum(log(diag(cholesky))) + sigmasq_shape * log(sigmasq_scale) -
    shape * log(rate) + lgamma(shape) - lgamma(sigmasq_shape)
  list(cholesky = cholesky, mean = mean, shape = shape, rate = rate, log_z = log_z)
}

# Exact NPP posterior mean and covariance of beta. Given eta, beta is
# multivariate t with covariance rate / (shape - 1) times the inverse posterior
# precision; the moments are mixed over the eta grid points that carry all but
# 1e-12 of the posterior mass of eta.
exact_coefficient_moments <- function(X_curr, y_curr, X_hist, y_hist) {
  current <- list(
    XtX = crossprod(X_curr), Xty = drop(crossprod(X_curr, y_curr)),
    yy = sum(y_curr^2), n = length(y_curr)
  )
  historical <- list(
    XtX = crossprod(X_hist), Xty = drop(crossprod(X_hist, y_hist)),
    yy = sum(y_hist^2), n = length(y_hist)
  )
  posterior_at <- function(eta) {
    nig_update(
      current$XtX + eta * historical$XtX, current$Xty + eta * historical$Xty,
      current$yy + eta * historical$yy, current$n + eta * historical$n
    )
  }
  log_weights <- vapply(eta_grid, function(eta) {
    normaliser <- nig_update(
      eta * historical$XtX, eta * historical$Xty, eta * historical$yy, eta * historical$n
    )$log_z
    dbeta(eta, 1, 1, log = TRUE) + posterior_at(eta)$log_z - normaliser
  }, numeric(1))
  weights <- exp(log_weights - max(log_weights))
  weights <- weights / sum(weights)
  by_weight <- order(weights, decreasing = TRUE)
  kept <- by_weight[seq_len(which(cumsum(weights[by_weight]) >= 1 - 1e-12)[1])]
  weights <- weights[kept] / sum(weights[kept])

  mean <- 0
  second_moment <- 0
  for (index in seq_along(kept)) {
    posterior <- posterior_at(eta_grid[kept[index]])
    covariance <- posterior$rate / (posterior$shape - 1) * chol2inv(posterior$cholesky)
    mean <- mean + weights[index] * posterior$mean
    second_moment <- second_moment +
      weights[index] * (covariance + tcrossprod(posterior$mean))
  }
  list(mean = mean, covariance = second_moment - tcrossprod(mean))
}

metrics <- coefficient_curves <- predictive_curves <- list()

set.seed(0)

for (dimension in dimensions) {
  beta_names <- c("(Intercept)", paste0("x_", 0:(dimension - 1)))
  n_beta <- length(beta_names)

  exact_row <- match(dimension, exact$dim)
  approx_row <- match(dimension, approx$dim)

  x_vars <- beta_names[-1]
  observed <- all_data[all_data$dim == dimension, c("dataset", "y", x_vars)]
  current <- observed[observed$dataset == "current", ]
  historical <- observed[observed$dataset == "historical", ]
  exact_moments <- exact_coefficient_moments(
    cbind(1, as.matrix(current[, x_vars])), current$y,
    cbind(1, as.matrix(historical[, x_vars])), historical$y
  )

  approx_draws <- mcmc_matrix(
    approx$samples[[approx_row]], c(beta_names, "log_sigma")
  )
  approx_beta_draws <- approx_draws[, beta_names, drop = FALSE]

  exact_draws <- mcmc_matrix(
    exact$samples[[exact_row]], c(beta_names, "log_sigma")
  )
  exact_beta_draws <- exact_draws[, beta_names, drop = FALSE]

  approx_predictive <- rowSums(approx_beta_draws) +
    rnorm(nrow(approx_draws), sd = exp(approx_draws[, "log_sigma"]))

  exact_predictive <- rowSums(exact_beta_draws) +
    rnorm(nrow(exact_draws), sd = exp(exact_draws[, "log_sigma"]))

  summaries <- list(
    "Approx. MCMC" = list(
      mean = colMeans(approx_beta_draws),
      covariance = cov(approx_beta_draws),
      time = approx$time_seconds[approx_row],
      predictive = approx_predictive
    ),
    "Exact MCMC" = list(
      mean = colMeans(exact_beta_draws),
      covariance = cov(exact_beta_draws),
      time = exact$time_seconds[exact_row],
      predictive = exact_predictive
    )
  )

  for (method in names(fits)) {
    fit <- fits[[method]][[as.character(dimension)]]
    validate_variational_fit(fit)
    indices <- match(beta_names, fit$param_names)
    summaries[[method]] <- list(
      mean = fit$loc[indices],
      covariance = fit$covariance_matrix[indices, indices], time = fit$time_seconds,
      mixture = predictive_mixture(fit, indices)
    )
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
    length.out = 2048
  )

  for (method in names(summaries)) {
    summary <- summaries[[method]]

    metrics[[length(metrics) + 1]] <- data.frame(
      dim = dimension, method = method, time = summary$time,
      coefficient_w2 = mean_marginal_wasserstein(
        summary$mean, summary$covariance,
        exact_moments$mean, exact_moments$covariance
      )
    )

    if (!dimension %in% selected_dimensions) next
    coefficient_curves[[length(coefficient_curves) + 1]] <- data.frame(
      dim = dimension, method = method, value = beta_grid,
      density = dnorm(beta_grid, summary$mean[2], sqrt(summary$covariance[2, 2]))
    )

    if (!is.null(summary$mixture)) {
      grid <- predictive_grid
      density_values <- mixture_evaluate(grid, summary$mixture)
    } else {
      estimate <- density(summary$predictive,
        from = predictive_limits[1],
        to = predictive_limits[2], n = length(predictive_grid)
      )
      grid <- estimate$x
      density_values <- estimate$y
    }

    predictive_curves[[length(predictive_curves) + 1]] <- data.frame(
      dim = dimension, method = method, value = grid, density = density_values
    )
  }
}

metrics <- do.call(rbind, metrics)

# Held-out log score loss relative to the true model on simulated test points,
# which follow the current-data model in generate_data.R: x ~ N(0, I),
# y = x'1 + e with e ~ N(0, 1) and no intercept. Seeded separately, so that the
# test points do not depend on the draws above.
n_test <- 5000
chunk_size <- 500

log_sum_exp_rows <- function(log_values) {
  maxima <- apply(log_values, 1, max)
  maxima + log(rowSums(exp(log_values - maxima)))
}

# Log predictive density under the Gaussian variational posterior, integrating
# log_sigma by Gauss-Hermite quadrature given its correlation with beta.
variational_log_predictive <- function(fit, beta_indices, X, y) {
  noise_index <- match("log_sigma", fit$param_names)
  covariance <- fit$covariance_matrix
  noise_variance <- covariance[noise_index, noise_index]
  location <- drop(X %*% fit$loc[beta_indices])
  cross <- drop(X %*% covariance[beta_indices, noise_index])
  conditional_variance <- pmax(
    0,
    rowSums((X %*% covariance[beta_indices, beta_indices]) * X) -
      cross^2 / noise_variance
  )
  log_sigma <- fit$loc[noise_index] + sqrt(noise_variance) * quadrature$nodes
  means <- location + outer(cross / sqrt(noise_variance), quadrature$nodes)
  sds <- sqrt(outer(conditional_variance, exp(2 * log_sigma), `+`))
  log_densities <- dnorm(y, means, sds, log = TRUE)
  log_sum_exp_rows(sweep(log_densities, 2, log(quadrature$weights), `+`))
}

# Rao-Blackwellised log predictive density: average of N(y; x'beta_s, sigma_s^2)
# over the MCMC draws, computed in chunks of test points.
mcmc_log_predictive <- function(beta_draws, log_sigma_draws, X, y) {
  chunks <- split(seq_len(nrow(X)), ceiling(seq_len(nrow(X)) / chunk_size))
  unlist(lapply(chunks, function(rows) {
    means <- X[rows, , drop = FALSE] %*% t(beta_draws)
    log_densities <- -0.5 * log(2 * pi) -
      rep(log_sigma_draws, each = length(rows)) -
      0.5 * ((y[rows] - means) / rep(exp(log_sigma_draws), each = length(rows)))^2
    log_sum_exp_rows(log_densities) - log(length(log_sigma_draws))
  }), use.names = FALSE)
}

set.seed(0)
log_score_loss <- list()

for (dimension in dimensions) {
  beta_names <- c("(Intercept)", paste0("x_", 0:(dimension - 1)))
  X_test <- cbind(1, matrix(rnorm(n_test * dimension), n_test, dimension))
  true_mean <- rowSums(X_test[, -1, drop = FALSE])
  y_test <- true_mean + rnorm(n_test)
  oracle_log_density <- dnorm(y_test, true_mean, 1, log = TRUE)

  log_predictive <- lapply(fits, function(result) {
    fit <- result[[as.character(dimension)]]
    variational_log_predictive(fit, match(beta_names, fit$param_names), X_test, y_test)
  })
  for (method in c("Approx. MCMC", "Exact MCMC")) {
    results <- if (method == "Approx. MCMC") approx else exact
    draws <- mcmc_matrix(
      results$samples[[match(dimension, results$dim)]], c(beta_names, "log_sigma")
    )
    log_predictive[[method]] <- mcmc_log_predictive(
      draws[, beta_names, drop = FALSE], draws[, "log_sigma"], X_test, y_test
    )
  }

  for (method in names(log_predictive)) {
    log_score_loss[[length(log_score_loss) + 1]] <- data.frame(
      dim = dimension, method = method,
      log_score_loss = mean(oracle_log_density - log_predictive[[method]])
    )
  }
}

metrics <- merge(metrics, do.call(rbind, log_score_loss), by = c("dim", "method"))

plot_style <- function() {
  list(
    scale_colour_manual(values = colours, limits = names(colours)),
    labs(colour = NULL), theme_minimal(base_size = 12),
    theme(
      legend.position = "bottom", panel.grid.minor = element_blank(),
      strip.text = element_text(face = "bold")
    )
  )
}

comparison_panel <- function(variable, label, upper = NA) {
  ggplot(metrics, aes(dim, .data[[variable]], colour = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 3) +
    scale_x_continuous(breaks = dimensions) +
    scale_y_continuous(limits = c(0, upper)) +
    labs(x = "p", y = label) +
    plot_style()
}

comparison <- (comparison_panel("time", "Time (seconds)") +
  comparison_panel("coefficient_w2", expression("Average " * W[2])) +
  comparison_panel("log_score_loss", "Log score loss vs true model", upper = 0.08)) +
  plot_layout(guides = "collect") & theme(legend.position = "bottom")

curve_plot <- function(curves, x_label) {
  ggplot(do.call(rbind, curves), aes(value, density, colour = method)) +
    geom_line(linewidth = 1) +
    facet_wrap(~dim,
      ncol = 4, scales = "free",
      labeller = labeller(dim = function(x) paste("p =", x))
    ) +
    labs(x = x_label, y = "Density") +
    plot_style()
}

plots <- list(
  linear_regression_comparison = comparison,
  linear_regression_predictives = curve_plot(predictive_curves, "y"),
  linear_regression_beta1 = curve_plot(coefficient_curves, expression(beta[1]))
)

dir.create("figures/linear_regression", recursive = TRUE, showWarnings = FALSE)

for (name in names(plots)) {
  is_comparison <- name == "linear_regression_comparison"
  for (extension in c("png", "pdf")) {
    ggsave(file.path("figures/linear_regression", paste0(name, ".", extension)), plots[[name]],
      width = if (is_comparison) 12 else 10,
      height = if (is_comparison) 5 else 3, dpi = 300
    )
  }
}

marginal_dimensions <- c(10, 20, 50, 100)
marginal_parameters <- c("(Intercept)", "x_0", "log_sigma", "logit_eta")
marginal_labels <- c("'Intercept'", "x[0]", "sigma^2", "bold(eta)")

original_scale <- function(z, parameter) {
  switch(parameter,
    log_sigma = exp(2 * z),
    logit_eta = plogis(z),
    z
  )
}

density_jacobian <- function(z, parameter) {
  switch(parameter,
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
      c(
        mean = fit$loc[parameter_index],
        sd = sqrt(fit$covariance_matrix[parameter_index, parameter_index])
      )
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
  levels = marginal_panel_levels
)
marginal_densities$method <- factor(marginal_densities$method,
  levels = names(colours)
)

marginal_plot <- ggplot(
  marginal_densities, aes(value, density, colour = method, linetype = method)
) +
  geom_line(linewidth = 0.7) +
  facet_wrap(~panel, ncol = 4, scales = "free", labeller = label_parsed) +
  scale_colour_manual(values = colours, drop = FALSE) +
  scale_linetype_manual(
    values = c("solid", "dashed", "dotdash", "longdash"),
    drop = FALSE
  ) +
  scale_x_continuous(n.breaks = 4, expand = expansion(mult = 0)) +
  scale_y_continuous(n.breaks = 3, expand = expansion(mult = c(0, 0.05))) +
  coord_cartesian(clip = "off") +
  labs(x = NULL, y = "Density", colour = NULL, linetype = NULL) +
  theme_minimal(base_size = 11) +
  theme(
    legend.position = "bottom", panel.grid.minor = element_blank(),
    plot.margin = margin(5.5, 14, 5.5, 5.5)
  )

for (extension in c("png", "pdf")) {
  ggsave(
    file.path(
      "figures/linear_regression",
      paste0("linear_regression_marginals.", extension)
    ),
    marginal_plot,
    width = 12,
    height = 2.2 * length(marginal_dimensions) + 0.6, dpi = 300
  )
}
