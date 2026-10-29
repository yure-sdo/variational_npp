library(arrow)
library(dplyr)
library(ggplot2)
library(purrr)
library(tidyr)
source("src/variational_density.R")
source("src/plot_colours.R")
source("src/chain_trace.R")
source("src/boundary_kde.R")
source("experiments/linear_regression/sim_study/settings.R")

input_dir <- output_dir
# The method order and colours of the other linear regression figures.
colours <- method_colours[c("VNPP", "Exact VNPP", "Approx. MCMC", "Exact MCMC")]

vnpp_fits <- list(
  "VNPP" = readRDS(file.path(input_dir, "fit_variational.rds")),
  "Exact VNPP" = readRDS(file.path(input_dir, "fit_variational_exact.rds"))
)
exact_mcmc <- read_parquet(file.path(input_dir, "results_exact_mcmc.parquet"))

# Marginals of the first three replicates, with the approximate MCMC results in approx_file.
plot_marginals <- function(approx_file, name) {
  mcmc_results <- list(
    "Approx. MCMC" = read_parquet(file.path(input_dir, approx_file)),
    "Exact MCMC" = exact_mcmc
  )
  # The first three replicates that every method fitted (see failed_variational*.csv).
  plot_replicates <- head(Reduce(intersect, c(
    list(replicates),
    map(vnpp_fits, \(fits) as.integer(names(fits))),
    map(mcmc_results, \(results) results$replicate)
  )), 3)
  targets <- c("intercept", "x1", "sigma", "eta")
  target_labels <- c(intercept = "beta[0]", x1 = "beta[1]", sigma = "sigma", eta = "eta")
  # The MCMC samples sigma^2; its square root is taken below.
  mcmc_parameters <- c(intercept = "(Intercept)", x1 = "X1", sigma = "sigmasq", eta = "eta")
  vnpp_parameters <- c(intercept = "(Intercept)", x1 = "X1", sigma = "log_sigma", eta = "logit_eta")
  vnpp_transforms <- c(intercept = "identity", x1 = "identity", sigma = "exp", eta = "logistic")

  mcmc <- imap(mcmc_results, function(results, method) {
    results <- filter(results, replicate %in% plot_replicates)
    map2(results$replicate, results$samples, function(replicate_id, samples) {
      samples |>
        filter(parameter %in% mcmc_parameters) |>
        mutate(
          method = method,
          replicate = replicate_id,
          target = names(mcmc_parameters)[match(parameter, mcmc_parameters)],
          value = replace(value, target == "sigma", sqrt(value[target == "sigma"]))
        )
    }) |>
      list_rbind()
  }) |>
    list_rbind()

  # VNPP marginal quantiles on the plotted scale, used to set the panel range.
  vnpp_range <- function(fit, target_id) {
    marginal <- vnpp_marginal(fit, vnpp_parameters[[target_id]])
    latent <- marginal["mean"] + c(-4, 4) * marginal["sd"]
    switch(vnpp_transforms[[target_id]],
      exp = exp(latent),
      logistic = plogis(latent),
      latent
    )
  }

  curves <- list()
  for (replicate_id in plot_replicates) {
    replicate_fits <- map(vnpp_fits, \(fits) fits[[as.character(replicate_id)]])
    for (target_id in targets) {
      panel_samples <- filter(mcmc, replicate == replicate_id, target == target_id)
      limits <- if (target_id == "eta") {
        c(0, 1)
      } else {
        range(
          panel_samples$value, map(replicate_fits, \(fit) vnpp_range(fit, target_id)) |> unlist(),
          finite = TRUE
        )
      }
      grid <- seq(limits[1], limits[2], length.out = 2048)

      vnpp_curves <- imap(replicate_fits, function(fit, method) {
        tibble(
          method = method, value = grid,
          density = vnpp_density(
            grid, fit, vnpp_parameters[[target_id]], vnpp_transforms[[target_id]]
          )
        )
      })
      mcmc_curves <- map(names(mcmc_results), function(method) {
        values <- panel_samples$value[panel_samples$method == method]
        # Twice the default bandwidth, to smooth the MCMC sampling noise.
        bandwidth <- 2 * bw.nrd0(values)
        density <- if (target_id == "eta") {
          boundary_kde(values, grid, bw = bandwidth)
        } else {
          density(values, bw = bandwidth, from = limits[1], to = limits[2], n = length(grid))$y
        }
        tibble(method = method, value = grid, density = density)
      })
      curves[[length(curves) + 1L]] <- c(vnpp_curves, mcmc_curves) |>
        list_rbind() |>
        mutate(replicate = replicate_id, target = target_id)
    }
  }

  # Parsed labels ignore strip.text face, so the replicate is set in bold here.
  replicate_labels <- setNames(paste0('bold("Replicate ', plot_replicates, '")'), plot_replicates)
  curves <- bind_rows(curves) |>
    mutate(
      target = factor(target, targets, target_labels[targets]),
      replicate = factor(replicate_labels[as.character(replicate)], replicate_labels),
      method = factor(method, names(colours))
    )

  # Different line types, so that overlapping curves stay visible.
  plot <- ggplot(curves, aes(value, density, colour = method, linetype = method)) +
    geom_line(linewidth = 0.7) +
    # One row per replicate; every panel gets its own axes.
    facet_wrap(vars(replicate, target),
      ncol = length(targets), scales = "free",
      labeller = label_parsed
    ) +
    scale_colour_manual(values = colours, drop = FALSE) +
    scale_linetype_manual(
      values = c("solid", "dashed", "dotdash", "longdash"),
      drop = FALSE
    ) +
    scale_x_continuous(n.breaks = 4) +
    labs(x = NULL, y = "Density", colour = NULL, linetype = NULL) +
    theme_minimal(base_size = 12) +
    theme(
      legend.position = "bottom", panel.grid.minor = element_blank(),
      strip.text = element_text(face = "bold")
    )

  dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
  for (extension in c("png", "pdf")) {
    ggsave(
      file.path(figure_dir, paste0("linear_regression_sim_", scenario, "_", name, ".", extension)),
      plot,
      width = 10, height = 6.5, units = "in", dpi = 300
    )
  }
}

plot_marginals("results_approx_mcmc.parquet", "marginals")
if (file.exists(file.path(input_dir, "results_approx_mcmc_linear_grid.parquet"))) {
  plot_marginals("results_approx_mcmc_linear_grid.parquet", "linear_marginals")
}

# The Langevin chain's estimate of d log(c0) / d eta along the VNPP fits of
# the first three replicates, with its exact value.
save_chain_trace(
  readRDS(file.path(input_dir, "chain_trace.rds")), figure_dir,
  paste0("linear_regression_sim_", scenario, "_chain_trace")
)
