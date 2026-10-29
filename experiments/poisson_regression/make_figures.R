library(arrow)
library(ggplot2)
source("src/variational_density.R")
source("src/plot_colours.R")
source("src/chain_trace.R")
source("src/boundary_kde.R")

method_colours <- method_colours[c("VNPP", "Approx. MCMC")]

read_model_results <- function() {
  directory <- file.path("data", "poisson_regression")
  fit <- readRDS(file.path(directory, "fit_variational.rds"))
  validate_variational_fit(fit)
  parameters <- replace(fit$param_names, fit$param_names == "logit_eta", "eta")
  mcmc <- as.data.frame(read_parquet(file.path(directory, "samples_approx_mcmc.parquet")))
  list(fit = fit, mcmc = mcmc[, parameters], parameters = parameters)
}

marginal_curves <- function(results) {
  curves <- list()
  labels <- replace(results$parameters, results$parameters == "eta", "eta")
  for (index in seq_along(results$parameters)) {
    parameter <- results$parameters[index]
    draws <- results$mcmc[[parameter]]
    marginal <- vnpp_marginal(results$fit, parameter)
    bandwidth <- bw.nrd0(draws)
    variational_limits <- marginal["mean"] + c(-4.5, 4.5) * marginal["sd"]
    if (parameter == "eta") variational_limits <- plogis(variational_limits)
    limits <- range(range(draws) + c(-3, 3) * bandwidth, variational_limits)
    if (parameter == "eta") limits <- c(0, 1)
    estimate <- density(draws, bw = bandwidth, from = limits[1], to = limits[2], n = 1024)
    if (parameter == "eta") estimate$y <- boundary_kde(draws, estimate$x, bw = bandwidth)
    curves[[index]] <- data.frame(
      parameter = labels[index], method = rep(names(method_colours), each = 1024),
      value = rep(estimate$x, 2L),
      density = c(vnpp_density(estimate$x, results$fit, parameter), pmax(estimate$y, 0))
    )
  }
  result <- do.call(rbind, curves)
  result$parameter <- factor(result$parameter, levels = labels)
  result$method <- factor(result$method, levels = names(method_colours))
  result
}

plot_marginals <- function(curves) {
  eta_bounds <- data.frame(
    parameter = factor("eta", levels = levels(curves$parameter)),
    value = c(0, 1), density = 0
  )
  panel_levels <- levels(curves$parameter)
  panel_labels <- ifelse(panel_levels == "eta", "bold(eta)", paste0("'", panel_levels, "'"))
  curves$panel <- factor(panel_labels[match(as.character(curves$parameter), panel_levels)],
    levels = panel_labels
  )
  eta_bounds$panel <- factor("bold(eta)", levels = panel_labels)
  ggplot(curves, aes(value, density, colour = method, fill = method)) +
    geom_area(alpha = 0.25, position = "identity", stat = "identity") +
    geom_line(linewidth = 0.65) +
    geom_blank(data = eta_bounds, aes(value, density), inherit.aes = FALSE) +
    facet_wrap(~panel, scales = "free", ncol = 2, labeller = label_parsed) +
    scale_colour_manual(values = method_colours) +
    scale_fill_manual(values = method_colours) +
    scale_x_continuous(expand = expansion(mult = 0)) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
    coord_cartesian(clip = "off") +
    labs(x = NULL, y = "Density", colour = NULL, fill = NULL) +
    theme_minimal(base_size = 11) +
    theme(
      legend.position = "bottom", strip.text = element_text(size = 12, face = "bold"),
      panel.grid.minor = element_blank(), plot.margin = margin(5.5, 14, 5.5, 5.5)
    )
}

save_figure <- function(plot) {
  dir.create("figures/poisson_regression", recursive = TRUE, showWarnings = FALSE)
  for (extension in c("png", "pdf")) {
    ggsave(
      file.path(
        "figures/poisson_regression",
        paste0("poisson_regression_marginals.", extension)
      ),
      plot,
      width = 10, height = 8, dpi = 300
    )
  }
}

poisson <- read_model_results()
save_figure(plot_marginals(marginal_curves(poisson)))

# The Langevin chain's estimate of d log(c0) / d eta along the VNPP fit.
save_chain_trace(
  readRDS("data/poisson_regression/chain_trace.rds"),
  "figures/poisson_regression", "poisson_regression_chain_trace"
)
