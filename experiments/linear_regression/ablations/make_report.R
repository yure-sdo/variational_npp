# Figures and summary for one ablation: Rscript make_report.R normaliser|family
suppressPackageStartupMessages(library(ggplot2))
source("experiments/linear_regression/ablations/settings.R")

experiment <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(experiment) || !experiment %in% c("normaliser", "family")) {
  stop("Usage: Rscript make_report.R normaliser|family")
}

results <- readRDS(file.path(ablation_dir, paste0(experiment, "_fits.rds")))
fits <- results$fits
scores <- results$scores
data <- load_ablation_data()
posterior <- load_exact_posterior(data)

configurations <- unique(fits$configuration)
# The same styles in every figure: the colour is the estimator of
# d log(c0) / d eta and the line type the variational family (solid:
# factorised, dashed: joint), so that the Langevin and Exact fits of the
# normaliser experiment look like Factorised (VNPP) and Factorised (Exact) of
# the family experiment. The posterior is the black reference.
# Langevin and Exact take the colours of VNPP and Exact VNPP in the other
# figures of the paper (src/plot_colours.R); MALA and Laplace continue the
# same (ColorBrewer Set1) palette.
source("src/plot_colours.R")
estimator_colours <- c(Langevin = method_colours[["VNPP"]],
  Exact = method_colours[["Exact VNPP"]], MALA = "#FF7F00", Laplace = "#A65628")
family_linetypes <- c(Factorised = "solid", Joint = "dashed")
styles <- data.frame(
  configuration = c("Langevin", "Exact", "MALA", "Laplace", "Factorised (VNPP)",
    "Factorised (Exact)", "Joint (VNPP)", "Joint (Exact)"),
  estimator = c("Langevin", "Exact", "MALA", "Laplace", "Langevin", "Exact", "Langevin", "Exact"),
  family = c(rep("Factorised", 6), "Joint", "Joint")
)
styles <- styles[match(configurations, styles$configuration), ]
colours <- c(setNames(estimator_colours[styles$estimator], configurations),
  "Posterior" = "black")
linetypes <- c(setNames(family_linetypes[styles$family], configurations),
  "Posterior" = "dotted")

# Font sizes as in the other figures of the paper (10 inches wide).
plot_theme <- theme_minimal(base_size = 12) +
  theme(legend.position = "bottom", panel.grid.minor = element_blank(),
    strip.text = element_text(size = 12, face = "bold"))

dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
save_plot <- function(plot, name, width, height) {
  for (extension in c("png", "pdf")) {
    ggsave(file.path(figure_dir, paste0(scenario, "_", experiment, "_", name, ".", extension)), plot,
      width = width, height = height, dpi = 300)
  }
}

failed <- scores[is.na(scores$kl), c("configuration", "seed")]
if (nrow(failed) > 0) {
  message("Failed fits, left out of the figures and summary:")
  print(failed)
}
scores <- scores[!is.na(scores$kl), ]

# Marginals of the first seed -------------------------------------------------

marginal_parameters <- c("(Intercept)", "X1", "log_sigma", "logit_eta")
marginal_labels <- c("Intercept", "beta[1]", "sigma^2", "eta")

original_scale <- function(z, parameter) {
  switch(parameter, log_sigma = exp(2 * z), logit_eta = plogis(z), z)
}
density_jacobian <- function(z, parameter) {
  switch(parameter,
    log_sigma = 1 / (2 * exp(2 * z)),
    logit_eta = 1 / (plogis(z) * plogis(-z)),
    rep(1, length(z))
  )
}

first_seed <- fits[fits$seed == 1, ]
curves <- list()
for (index in seq_along(marginal_parameters)) {
  parameter <- marginal_parameters[index]
  quantiles <- posterior$quantiles$values[[parameter]]
  gaussians <- lapply(first_seed$fit, function(fit) {
    position <- match(parameter, fit$param_names)
    c(mean = fit$loc[position], sd = sqrt(fit$covariance_matrix[position, position]))
  })
  limits <- range(quantiles[c(20, length(quantiles) - 19)],
    unlist(lapply(gaussians, function(g) g["mean"] + c(-3.5, 3.5) * g["sd"])))
  z <- seq(limits[1], limits[2], length.out = 1001)
  densities <- c(
    list("Posterior" = exact_density(posterior, parameter, z)),
    setNames(lapply(gaussians, function(g) dnorm(z, g["mean"], g["sd"])),
      first_seed$configuration)
  )
  for (method in names(densities)) {
    curves[[length(curves) + 1]] <- data.frame(
      parameter = marginal_labels[index], method = method,
      value = original_scale(z, parameter),
      density = densities[[method]] * density_jacobian(z, parameter)
    )
  }
}
curves <- do.call(rbind, curves)
# Clip each panel at 4 times the peak of the exact posterior, so that a fit
# that collapses (e.g. eta near 1) shows as a cut-off spike without
# flattening the others.
for (label in unique(curves$parameter)) {
  rows <- curves$parameter == label
  cap <- 4 * max(curves$density[rows & curves$method == "Posterior"])
  curves$density[rows] <- pmin(curves$density[rows], cap)
}
curves$parameter <- factor(curves$parameter, levels = marginal_labels)
curves$method <- factor(curves$method, levels = names(colours))

marginal_plot <- ggplot(curves, aes(value, density, colour = method, linetype = method)) +
  geom_line(linewidth = 0.7) +
  facet_wrap(~parameter, nrow = 1, scales = "free", labeller = label_parsed) +
  scale_colour_manual(values = colours) +
  scale_linetype_manual(values = linetypes) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
  labs(x = NULL, y = "Density", colour = NULL, linetype = NULL) +
  plot_theme
save_plot(marginal_plot, "marginals", width = 10, height = 3.6)

# ELBO against Langevin steps per estimate (family experiment only) ----------

# Per family, the ELBO (with the exact log(c0)) of the fits of family_steps.R
# against the number of Langevin steps per estimate (points: seeds; lines:
# means), with the family's fit with the exact derivative as a horizontal
# line, in the styles of the marginal plots, with one panel per scenario.
steps_frames <- function(scenario_dir) {
  sweep <- readRDS(file.path(scenario_dir, "family_steps.rds"))$scores
  sweep <- sweep[!is.na(sweep$elbo), ]
  exact_fits <- readRDS(file.path(scenario_dir, "family_fits.rds"))$scores
  exact_fits <- exact_fits[exact_fits$configuration %in% c("Factorised (Exact)", "Joint (Exact)") &
    !is.na(exact_fits$elbo), ]
  exact_fits$family <- sub(" \\(Exact\\)", "", exact_fits$configuration)
  list(
    sweep = cbind(sweep[c("family", "steps", "seed", "elbo")], estimator = "Langevin"),
    means = cbind(aggregate(elbo ~ family + steps, sweep, mean), estimator = "Langevin"),
    exact = cbind(aggregate(elbo ~ family, exact_fits, mean), estimator = "Exact")
  )
}
steps_plot <- function(frames) {
  ggplot(frames$sweep, aes(steps, elbo, colour = estimator, linetype = family)) +
    geom_hline(data = frames$exact, aes(yintercept = elbo, colour = estimator,
      linetype = family), linewidth = 0.7) +
    geom_line(data = frames$means, linewidth = 0.7) +
    geom_point(size = 2) +
    scale_x_log10(breaks = sort(unique(frames$sweep$steps))) +
    scale_colour_manual(values = estimator_colours[c("Langevin", "Exact")],
      breaks = c("Langevin", "Exact")) +
    scale_linetype_manual(values = family_linetypes) +
    labs(x = "Langevin steps per estimate", y = "ELBO", colour = NULL, linetype = NULL) +
    plot_theme +
    theme(legend.key.width = unit(2, "lines"))
}
if (experiment == "family" && file.exists(file.path(ablation_dir, "family_steps.rds"))) {
  scenario_dirs <- file.path(dirname(ablation_dir), names(scenario_labels))
  available <- file.exists(file.path(scenario_dirs, "family_steps.rds")) &
    file.exists(file.path(scenario_dirs, "family_fits.rds"))
  frames <- lapply(which(available), function(index) {
    label <- paste0(toupper(substring(scenario_labels[[index]], 1, 1)),
      substring(scenario_labels[[index]], 2))
    lapply(steps_frames(scenario_dirs[index]), cbind, scenario = label)
  })
  frames <- lapply(c(sweep = "sweep", means = "means", exact = "exact"), function(name) {
    frame <- do.call(rbind, lapply(frames, `[[`, name))
    frame$scenario <- factor(frame$scenario, levels = unique(frame$scenario))
    frame
  })
  combined <- steps_plot(frames) + facet_wrap(~scenario, nrow = 1, scales = "free_y")
  for (extension in c("png", "pdf")) {
    ggsave(file.path(dirname(figure_dir), paste0("family_steps.", extension)), combined,
      width = 10, height = 3.6, dpi = 300)
  }
}

# Summary: mean (SD) over seeds, printed to the log ---------------------------

summary_cell <- function(values, digits) {
  if (length(values) < 2) {
    return(sprintf(paste0("%.", digits, "f"), values))
  }
  sprintf(paste0("%.", digits, "f (%.", digits, "f)"), mean(values), sd(values))
}
table <- do.call(rbind, lapply(configurations, function(configuration) {
  rows <- scores[scores$configuration == configuration, ]
  data.frame(
    Method = configuration, Fits = nrow(rows),
    KL = summary_cell(rows$kl, 3),
    W2_coefficients = summary_cell(rows$w2_coefficients, 4),
    W2_log_sigma = summary_cell(rows$w2_log_sigma, 4),
    W2_logit_eta = summary_cell(rows$w2_logit_eta, 3),
    Time = summary_cell(rows$time, 1)
  )
}))
print(table)
