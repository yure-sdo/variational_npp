suppressPackageStartupMessages({
  library(arrow)
  library(knitr)
  library(kableExtra)
  library(posterior)
})
source("src/mcmc_settings.R")

input_dir <- "data/linear_regression"
output_file <- "tables/linear_regression/lin_reg_pred_table.tex"
# The variational approximations take as many (independent) draws as the MCMC
# samplers (four chains), so that Monte Carlo errors are comparable.
n_predictive_draws <- 4 * linear_mcmc_iter_sampling

approx <- read_parquet(file.path(input_dir, "results_approx_mcmc.parquet"))
exact <- read_parquet(file.path(input_dir, "results_exact_mcmc.parquet"))
variational <- readRDS(file.path(input_dir, "fit_variational.rds"))
exact_variational <- readRDS(file.path(input_dir, "fit_variational_exact.rds"))

dimensions <- sort(unique(approx$dim))

mcmc_matrix <- function(samples, parameters) {
  columns <- lapply(parameters, function(parameter) {
    rows <- samples[samples$parameter == parameter, , drop = FALSE]
    rows <- rows[order(rows$.chain, rows$.draw), , drop = FALSE]
    rows$value
  })
  result <- do.call(cbind, columns)
  colnames(result) <- parameters
  result
}

summarise_predictive <- function(values, method, dimension, mcmc_draws = NULL) {
  mcse <- if (is.null(mcmc_draws)) {
    sd(values) / sqrt(length(values))
  } else {
    posterior::mcse_mean(posterior::as_draws_array(mcmc_draws))[[1L]]
  }

  data.frame(
    Dimension = dimension,
    Method = method,
    `2.5%` = unname(quantile(values, 0.025)),
    Median = median(values),
    `97.5%` = unname(quantile(values, 0.975)),
    Mean = mean(values),
    SD = sd(values),
    MCSE = mcse,
    check.names = FALSE
  )
}

predictive_from_mcmc <- function(result, dimension, method) {
  row <- match(dimension, result$dim)

  beta_names <- c("(Intercept)", paste0("x_", 0:(dimension - 1)))
  samples <- mcmc_matrix(result$samples[[row]], c(beta_names, "log_sigma"))

  values <- rowSums(samples[, beta_names, drop = FALSE]) +
    rnorm(nrow(samples), sd = exp(samples[, "log_sigma"]))

  n_chains <- length(unique(result$samples[[row]]$.chain))
  n_iterations <- nrow(samples) / n_chains

  predictive_draws <- array(
    values,
    dim = c(as.integer(n_iterations), n_chains, 1L)
  )

  summarise_predictive(
    values, method, dimension,
    mcmc_draws = predictive_draws
  )
}

predictive_from_variational <- function(fit, dimension, method) {
  beta_names <- c("(Intercept)", paste0("x_", 0:(dimension - 1L)))
  beta_indices <- match(beta_names, fit$param_names)
  sigma_index <- match("log_sigma", fit$param_names)

  noise <- matrix(rnorm(n_predictive_draws * length(fit$loc)), nrow = n_predictive_draws)
  draws <- sweep(noise %*% t(fit$scale_tril), 2L, fit$loc, "+")
  values <- rowSums(draws[, beta_indices, drop = FALSE]) +
    rnorm(n_predictive_draws, sd = exp(draws[, sigma_index]))

  summarise_predictive(values, method, dimension)
}

set.seed(0)
rows <- lapply(dimensions, function(dimension) {
  rbind(
    predictive_from_mcmc(approx, dimension, "Approx. MCMC"),
    predictive_from_mcmc(exact, dimension, "Exact MCMC"),
    predictive_from_variational(
      variational[[as.character(dimension)]], dimension, "VNPP"
    ),
    predictive_from_variational(
      exact_variational[[as.character(dimension)]], dimension, "Exact VNPP"
    )
  )
})
table <- do.call(rbind, rows)

table[c("2.5%", "Median", "97.5%", "Mean", "SD")] <- lapply(
  table[c("2.5%", "Median", "97.5%", "Mean", "SD")],
  function(x) sprintf("%.3f", x)
)
table$MCSE <- sprintf("$%.2f$", 1000 * table$MCSE)

dir.create(dirname(output_file), recursive = TRUE, showWarnings = FALSE)
latex <- kable(
  table,
  format = "latex",
  booktabs = TRUE,
  escape = FALSE,
  row.names = FALSE,
  col.names = c(
    "Dimension", "Method", "2.5\\%", "Median", "97.5\\%",
    "Mean", "SD", "MCSE ($\\times 10^{-3}$)"
  ),
  align = "llrrrrrc"
) |>
  collapse_rows(columns = 1, valign = "top", latex_hline = "major")

caption <- paste0(
  "Comparison of summaries of the posterior predictive distribution for ",
  "$x = (1,\\dots,1)$ across inference methods. All methods use ",
  format(n_predictive_draws, big.mark = ","), " draws: ",
  format(linear_mcmc_iter_sampling, big.mark = ","), " from each of four chains for ",
  "approximate and exact MCMC, and independent draws for the variational approximations."
)
writeLines(c(
  "\\begin{table}[H]",
  "",
  "\\centering",
  latex,
  "",
  paste0("\\caption{\\label{tab:pred_summaries}", caption, "}"),
  "\\end{table}"
), output_file)
