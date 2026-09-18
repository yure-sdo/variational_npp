library(arrow)
library(ggplot2)
library(GGally)
source("src/variational_density.R")
source("src/plot_colors.R")

method_colors <- method_colors[c("VNPP", "Approx. MCMC")]

read_model_results <- function() {
  directory <- file.path("data", "logistic_regression")
  fit <- readRDS(file.path(directory, "fit_variational.rds"))
  validate_variational_fit(fit)
  mcmc <- as.data.frame(read_parquet(file.path(directory, "samples_approx_mcmc.parquet")))
  parameters <- replace(fit$param_names, fit$param_names == "logit_eta", "eta")
  list(fit = fit, mcmc = mcmc[, parameters], parameters = parameters)
}

align_logistic_scales <- function(results) {
  current <- read.csv("data/logistic_regression/actg036.csv")
  historical <- read.csv("data/logistic_regression/actg019.csv")
  for (parameter in c("age", "cd4")) {
    target <- results$fit$standardization[[parameter]]
    if (is.null(target)) {
      target <- c(center = mean(historical[[parameter]]), scale = sd(historical[[parameter]]))
    }
    coefficient <- results$mcmc[[parameter]]
    results$mcmc[["(Intercept)"]] <- results$mcmc[["(Intercept)"]] + coefficient *
      (target["center"] - mean(current[[parameter]])) / sd(current[[parameter]])
    results$mcmc[[parameter]] <- coefficient * target["scale"] / sd(current[[parameter]])
  }
  results
}

marginal_curves <- function(results, odds_ratios = FALSE) {
  curves <- list()
  parameter_order <- c("(Intercept)", "age", "race", "treatment", "cd4", "eta")
  parameters <- intersect(parameter_order, results$parameters)
  labels <- parameters
  slopes <- !labels %in% c("(Intercept)", "eta")
  if (odds_ratios) labels[slopes] <- paste0("OR(", labels[slopes], ")")
  # Use an ASCII label instead of a raw Unicode glyph; this renders reliably
  # with the base PDF device.
  labels[labels == "eta"] <- "eta"

  for (index in seq_along(parameters)) {
    parameter <- parameters[index]
    draws <- results$mcmc[[parameter]]
    marginal <- vnpp_marginal(results$fit, parameter)
    bandwidth <- bw.nrd0(draws)
    variational_limits <- marginal["mean"] + c(-4.5, 4.5) * marginal["sd"]
    if (parameter == "eta") variational_limits <- plogis(variational_limits)
    limits <- range(range(draws) + c(-3, 3) * bandwidth, variational_limits)
    if (parameter == "eta") limits <- c(0, 1)
    if (odds_ratios && slopes[index]) limits <- range(limits, log(1e-4), log(2.5))
    estimate <- density(draws, bw = bandwidth, from = limits[1], to = limits[2], n = 1024)
    values <- estimate$x
    mcmc_density <- pmax(estimate$y, 0)
    if (odds_ratios && slopes[index]) {
      values <- exp(values)
      mcmc_density <- mcmc_density / values
      variational_density <- vnpp_density(values, results$fit, parameter, transform = "exp")
    } else {
      variational_density <- vnpp_density(values, results$fit, parameter)
    }
    curves[[index]] <- data.frame(
      parameter = labels[index], method = rep(names(method_colors), each = length(values)),
      value = rep(values, 2L), density = c(variational_density, mcmc_density)
    )
  }
  result <- do.call(rbind, curves)
  result$parameter <- factor(result$parameter, levels = labels)
  result$method <- factor(result$method, levels = names(method_colors))
  result
}

plot_marginals <- function(curves, odds_ratios = FALSE) {
  if (odds_ratios) {
    is_odds_ratio <- grepl("^OR\\(", curves$parameter)
    odds_curves <- curves[is_odds_ratio, ]
    groups <- interaction(odds_curves$parameter, odds_curves$method, drop = TRUE)
    boundary_rows <- lapply(split(odds_curves, groups), function(group) {
      group <- group[order(group$value), ]
      data.frame(parameter = group$parameter[1], method = group$method[1],
                 value = c(0, 2.5),
                 density = c(0, approx(group$value, group$density, xout = 2.5,
                                       rule = 2, ties = "ordered")$y))
    })
    curves <- rbind(curves[!is_odds_ratio, ],
                    odds_curves[odds_curves$value > 0 & odds_curves$value < 2.5, ],
                    do.call(rbind, boundary_rows))
  }
  eta_bounds <- data.frame(
    parameter = factor("eta", levels = levels(curves$parameter)),
    value = c(0, 1), density = 0
  )
  odds_ratio_bounds <- curves[FALSE, c("parameter", "method", "value", "density"), drop = FALSE]
  raw_order <- if (odds_ratios) {
    c("(Intercept)", "OR(age)", "OR(race)", "OR(treatment)", "OR(cd4)", "eta")
  } else {
    c("(Intercept)", "age", "race", "treatment", "cd4", "eta")
  }
  panel_labels <- ifelse(raw_order == "eta", "bold(eta)", paste0("'", raw_order, "'"))
  panel_levels <- panel_labels
  curves$panel <- factor(panel_labels[match(as.character(curves$parameter), raw_order)],
                         levels = panel_levels)
  eta_bounds$panel <- factor("bold(eta)", levels = panel_levels)
  odds_ratio_bounds$panel <- factor(character(), levels = panel_levels)
  plot <- ggplot(curves, aes(value, density, color = method, fill = method)) +
    geom_area(alpha = 0.25, position = "identity", stat = "identity") +
    geom_line(linewidth = 0.65) +
    geom_blank(data = eta_bounds, aes(value, density), inherit.aes = FALSE) +
    geom_blank(data = odds_ratio_bounds, aes(value, density), inherit.aes = FALSE) +
    facet_wrap(~ panel, scales = "free", ncol = 2, dir = "h",
               labeller = label_parsed) +
    scale_color_manual(values = method_colors) +
    scale_fill_manual(values = method_colors) +
    scale_x_continuous(expand = expansion(mult = 0)) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
    coord_cartesian(clip = "off") +
    labs(x = NULL, y = "Density", color = NULL, fill = NULL) +
    theme_minimal(base_size = 11) +
    theme(legend.position = "bottom", strip.text = element_text(size = 12, face = "bold"),
          panel.grid.minor = element_blank(), plot.margin = margin(5.5, 14, 5.5, 5.5))
  if (odds_ratios) {
    reference <- data.frame(
      panel = panel_labels[match(unique(as.character(
        curves$parameter[grepl("^OR\\(", curves$parameter)])), raw_order)],
      xintercept = 1
    )
    reference$panel <- factor(reference$panel, levels = panel_levels)
    plot <- plot + geom_vline(data = reference, aes(xintercept = xintercept),
                             inherit.aes = FALSE, linetype = "dashed",
                             color = "black", linewidth = 0.7)
  }
  plot
}

plot_bivariates <- function(results) {
  mcmc <- results$mcmc
  mcmc$eta <- qlogis(mcmc$eta)
  names(mcmc)[names(mcmc) == "eta"] <- "logit_eta"
  fit <- results$fit
  panel_limits <- function(parameter) {
    marginal <- vnpp_marginal(fit, parameter)
    range(mcmc[[parameter]], marginal["mean"] + c(-4.5, 4.5) * marginal["sd"])
  }
  diagonal_panel <- function(data, mapping, ...) {
    parameter <- rlang::as_name(rlang::get_expr(mapping$x))
    limits <- panel_limits(parameter)
    estimate <- density(data[[parameter]], from = limits[1], to = limits[2], n = 1024)
    curves <- data.frame(
      value = rep(estimate$x, 2L), method = rep(names(method_colors), each = 1024),
      density = c(vnpp_density(estimate$x, fit, parameter), pmax(estimate$y, 0))
    )
    ggplot(curves, aes(value, density, color = method)) + geom_line(linewidth = 0.5) +
      scale_color_manual(values = method_colors) + theme_minimal()
  }
  contour_panel <- function(data, mapping, ...) {
    x_parameter <- rlang::as_name(rlang::get_expr(mapping$x))
    y_parameter <- rlang::as_name(rlang::get_expr(mapping$y))
    x_limits <- panel_limits(x_parameter)
    y_limits <- panel_limits(y_parameter)
    estimate <- MASS::kde2d(data[[x_parameter]], data[[y_parameter]], n = 100,
                            lims = c(x_limits, y_limits))
    grid <- expand.grid(x = estimate$x, y = estimate$y)
    exact_density <- vnpp_bivariate_density(grid, fit, c(x_parameter, y_parameter))
    curves <- rbind(
      transform(grid, density = exact_density, method = "VNPP"),
      transform(grid, density = as.vector(estimate$z), method = "Approx. MCMC")
    )
    ggplot(curves, aes(x, y, z = density, color = method)) +
      geom_contour(linewidth = 0.5) + scale_color_manual(values = method_colors) + theme_minimal()
  }
  plot <- ggpairs(
    mcmc, columns = fit$param_names,
    upper = list(continuous = contour_panel), lower = list(continuous = "blank"),
    diag = list(continuous = diagonal_panel), legend = c(1, 1), progress = FALSE,
    columnLabels = replace(fit$param_names, fit$param_names == "logit_eta", "logit(eta)")
  ) + theme(legend.position = "bottom", legend.title = element_blank(),
            strip.text = element_text(size = 12, face = "bold"),
            axis.text = element_blank(), axis.ticks = element_blank())
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  GGally::ggmatrix_gtable(plot)
}

save_figure <- function(plot, name, width, height) {
  dir.create("figures/logistic_regression", showWarnings = FALSE)
  for (extension in c("png", "pdf")) {
    ggsave(file.path("figures/logistic_regression", paste0(name, ".", extension)), plot,
           width = width, height = height, dpi = 300)
  }
}


logistic <- align_logistic_scales(read_model_results())
save_figure(plot_marginals(marginal_curves(logistic)),
            "logistic_regression_marginals", 10, 6)
save_figure(plot_marginals(marginal_curves(logistic, odds_ratios = TRUE), odds_ratios = TRUE),
            "logistic_regression_odds_ratio", 10, 6)
save_figure(plot_bivariates(logistic), "logistic_regression_bivariates", 10, 10)
