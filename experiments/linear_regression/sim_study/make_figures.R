library(arrow)
library(dplyr)
library(ggplot2)
library(purrr)
library(tidyr)
source("src/variational_density.R")
source("src/plot_colors.R")

input_dir <- "data/linear_regression/sim_study"
replicates <- 1:3
targets <- c("intercept", "x0", "sigmasq", "eta")
target_labels <- c(intercept = "Intercept", x0 = "x0 (X1)",
                   sigmasq = "sigma^2", eta = "bold(eta)")
target_parameters <- c(intercept = "(Intercept)", x0 = "X1",
                       sigmasq = "log_sigma", eta = "logit_eta")

read_mcmc <- function(path, method) {
  results <- read_parquet(path)
  map_dfr(seq_len(nrow(results)), function(index) {
    results$samples[[index]] %>%
      filter(parameter %in% c("(Intercept)", "X1", "sigmasq", "eta")) %>%
      mutate(
        replicate = results$replicate[index],
        method = method,
        target = recode(parameter, `(Intercept)` = "intercept",
                        X1 = "x0", sigmasq = "sigmasq", eta = "eta")
      )
  })
}

mcmc <- bind_rows(
  read_mcmc(file.path(input_dir, "results_approx_mcmc.parquet"), "Approx. MCMC"),
  read_mcmc(file.path(input_dir, "results_exact_mcmc.parquet"), "Exact MCMC")
) %>% filter(replicate %in% replicates)

fits <- list(
  "VNPP" = readRDS(file.path(input_dir, "fit_variational.rds")),
  "Exact VNPP" = readRDS(file.path(input_dir, "fit_variational_exact.rds"))
)

curves <- list()
for (replicate_id in replicates) {
  for (target in targets) {
    mcmc_panel <- mcmc %>% filter(replicate == replicate_id, target == !!target)
    values <- mcmc_panel$value
    var_limits <- map_dbl(fits, function(result) {
      fit <- result[[as.character(replicate_id)]]
      marginal <- vnpp_marginal(fit, target_parameters[[target]])
      transformed <- switch(
        target,
        sigmasq = exp(2 * (marginal["mean"] + c(-4, 4) * marginal["sd"])),
        eta = plogis(marginal["mean"] + c(-4, 4) * marginal["sd"]),
        marginal["mean"] + c(-4, 4) * marginal["sd"]
      )
      range(transformed)
    })
    limits <- range(values, var_limits, finite = TRUE)
    if (target == "eta") limits <- c(0, 1)
    grid <- seq(limits[1], limits[2], length.out = 2048)

    for (method in unique(mcmc_panel$method)) {
      estimate <- density(values[mcmc_panel$method == method], from = limits[1],
                          to = limits[2], n = length(grid))
      curves[[length(curves) + 1L]] <- tibble(
        replicate = paste("Replicate", replicate_id), target = target,
        method = method, value = estimate$x, density = estimate$y
      )
    }
    for (method in names(fits)) {
      fit <- fits[[method]][[as.character(replicate_id)]]
      transform <- switch(target, sigmasq = "variance", eta = "logistic", "identity")
      curves[[length(curves) + 1L]] <- tibble(
        replicate = paste("Replicate", replicate_id), target = target,
        method = method, value = grid,
        density = vnpp_density(grid, fit, target_parameters[[target]], transform)
      )
    }
  }
}

curves <- bind_rows(curves) %>%
  mutate(
    target = factor(target, levels = targets),
    replicate = factor(replicate, levels = paste("Replicate", replicates)),
    method = factor(method, levels = c("VNPP", "Exact VNPP",
                                       "Approx. MCMC", "Exact MCMC"))
  )

plot <- ggplot(curves, aes(value, density, colour = method, linetype = method)) +
  geom_line(linewidth = 0.7) +
  facet_grid(target ~ replicate, scales = "free",
             labeller = labeller(target = label_parsed)) +
  scale_colour_manual(values = method_colors[c("VNPP", "Exact VNPP",
                                                "Approx. MCMC", "Exact MCMC")]) +
  scale_linetype_manual(values = c("VNPP" = "solid",
                                   "Exact VNPP" = "solid",
                                   "Approx. MCMC" = "dashed",
                                   "Exact MCMC" = "dotted")) +
  labs(title = "VNPP marginals versus MCMC",
       subtitle = "First three simulation replicates",
       x = NULL, y = "Density", colour = NULL, linetype = NULL) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom", strip.text = element_text(face = "bold"))

dir.create("figures/linear_regression/sim_study", recursive = TRUE, showWarnings = FALSE)
for (extension in c("png", "pdf")) {
  ggsave(file.path("figures/linear_regression/sim_study",
                   paste0("linear_regression_sim_marginals.", extension)),
         plot, width = 11, height = 9, units = "in", dpi = 300)
}
