# Shared settings for the VNPP ablations: the c0 estimators (normaliser_*.R)
# and the variational families (family_*.R). The data are replicate 1 of the
# linear regression simulation study (experiments/linear_regression/sim_study),
# in the scenario set by the environment variable SIM_SCENARIO ("incompat" or
# "compat"), with the prior and optimisation of its VNPP fits. Each
# configuration is fitted with n_seeds seeds and scored against the exact NPP
# posterior.

suppressPackageStartupMessages({
  library(future)
  library(furrr)
})
source("src/workers.R")

scenario <- Sys.getenv("SIM_SCENARIO", "incompat")
if (!scenario %in% c("incompat", "compat")) {
  stop("SIM_SCENARIO must be \"incompat\" or \"compat\"")
}
scenario_labels <- c(incompat = "incompatible historical data", compat = "compatible historical data")
replicate_id <- 1L
# The data files keep the names of the repository that generated them.
data_path <- sprintf(
  "data/linear_regression/sim_study/sim_data_%s_neutral_varying_beta_p10_n0_ge_n.csv",
  c(incompat = "no_cong", compat = "high_cong")[[scenario]]
)
ablation_dir <- file.path("data/linear_regression/ablations", scenario)
figure_dir <- file.path("figures/linear_regression/ablations", scenario)

# Fits per configuration, with seeds 1, ..., n_seeds; set VNPP_ABLATION_SEEDS.
n_seeds <- as.integer(Sys.getenv("VNPP_ABLATION_SEEDS", "1"))
if (is.na(n_seeds) || n_seeds < 1L) stop("VNPP_ABLATION_SEEDS must be a positive integer")

features <- paste0("X", 1:9)
dimension <- length(features)
param_names <- c("(Intercept)", features, "log_sigma", "logit_eta")

# beta | sigma^2 ~ N(0, 100 sigma^2 I), sigma^2 ~ InvGamma(2.1, 1.1), eta ~ Beta(1, 1).
prior <- list(
  mu0 = rep(0, dimension + 1), V0 = 100 * diag(dimension + 1),
  a = 2.1, b = 1.1, eta = c(1, 1)
)

# The VNPP procedure of the simulation study (sim_study/variational.R), the
# same for every configuration: q(theta) and the chain start at the
# historical MLE, the chain is burnt in at eta = 0.5, 80,000 iterations of
# Adam, then 100,000 of averaged gradient ascent, with m = 4 ELBO samples per
# iteration. The ULA step is that of the simulation study's scenario.
langevin_gamma <- c(incompat = 0.01, compat = 0.001)[[scenario]]
fit_settings <- list(
  warmup_method = "adam", num_warmup = 80000, num_iter = 100000, batch = c(4, 0),
  num_warmup_chain = 1000, delta = c(1e-2, 0.5), gamma = c(langevin_gamma, 0),
  zero_init = FALSE, warmup_eta = 0.5
)

# 20 ULA or MALA steps per estimate of d log(c0) / d eta; MALA step sizes
# tuned at 20 equally spaced values of eta in [0, 1] and interpolated; Laplace
# estimates on a 101-point eta grid (see EstimatorSettings in src/vnpp.cpp
# for the other defaults).
estimator_settings <- list(chain_steps = 20L, mala_grid_size = 20L)

# Current and historical (hist1 and hist2) data of the replicate, with the
# predictors standardised by the current data's moments, as in the
# simulation study.
load_ablation_data <- function() {
  data <- read.csv(data_path)
  data <- data[data$replicate == replicate_id, ]
  current <- as.matrix(data[data$data_id == "current", features])
  centre <- colMeans(current)
  scale <- apply(current, 2, sd)
  groups <- list(current = "current", historical = c("hist1", "hist2"))
  lapply(groups, function(ids) {
    rows <- data[data$data_id %in% ids, ]
    X <- sweep(sweep(as.matrix(rows[, features]), 2, centre), 2, scale, "/")
    list(X = cbind(1, X), y = rows$y)
  })
}

# Fit each configuration (a named list of VNPP() arguments, plus optionally
# `fit`, a list of settings that replace those of fit_settings, and
# `estimator_settings`, entries that replace those of estimator_settings) with
# every seed, in parallel. Returns a data frame with one row per fit and the
# fits as a list.
run_fits <- function(configurations, data) {
  jobs <- expand.grid(
    seed = seq_len(n_seeds), configuration = names(configurations),
    stringsAsFactors = FALSE
  )
  # Forked workers inherit the compiled VNPP code; separate sessions each load
  # it, which can race on the Rcpp cache.
  if (parallelly::supportsMulticore()) {
    plan(multicore, workers = n_workers())
  } else {
    plan(multisession, workers = n_workers())
  }
  on.exit(plan(sequential))
  fits <- future_pmap(jobs, function(seed, configuration) {
    if (!exists("VNPP", mode = "function")) source("src/vnpp.R")
    set.seed(seed)
    settings <- configurations[[configuration]]
    estimators <- modifyList(estimator_settings, as.list(settings$estimator_settings))
    model <- do.call(VNPP, c(list(
      data$current$X, data$current$y, data$historical$X, data$historical$y,
      mu0 = prior$mu0, V0 = prior$V0, a = prior$a, b = prior$b,
      prior_eta = prior$eta, estimator_settings = estimators
    ), settings[setdiff(names(settings), c("fit", "estimator_settings"))]))
    start <- proc.time()[["elapsed"]]
    fit <- modifyList(fit_settings, as.list(settings$fit))
    q <- tryCatch(do.call(model$fit, fit), error = function(error) {
      list(error = conditionMessage(error))
    })
    q$time_seconds <- proc.time()[["elapsed"]] - start
    q$param_names <- param_names
    q
  }, .options = furrr_options(seed = TRUE))
  jobs$fit <- fits
  jobs
}

# Exact posterior ----------------------------------------------------------

# Normal-inverse-gamma update of the prior with data summarised by X'X, X'y,
# y'y and n (a likelihood raised to the power eta enters as eta times each).
# log_z is the log of the integral of the likelihood times the prior.
nig_update <- function(XtX, Xty, yy, n) {
  precision <- solve(prior$V0) + XtX
  cholesky <- chol(precision)
  mean <- backsolve(cholesky, forwardsolve(t(cholesky), Xty))
  shape <- prior$a + n / 2
  rate <- prior$b + 0.5 * (yy - sum(mean * Xty))
  log_z <- -n / 2 * log(2 * pi) - 0.5 * determinant(prior$V0)$modulus -
    sum(log(diag(cholesky))) + prior$a * log(prior$b) -
    shape * log(rate) + lgamma(shape) - lgamma(prior$a)
  list(
    mean = mean, variance = diag(chol2inv(cholesky)), shape = shape, rate = rate,
    log_z = as.numeric(log_z)
  )
}

# The exact posterior, as a mixture over a fine grid of alpha = logit(eta) of
# the normal-inverse-gamma posteriors given eta, and the exact log evidence
# log p(D | D0) on the (beta, log_sigma, alpha) scale of the ELBO.
exact_posterior <- function(data) {
  stats <- lapply(data, function(d) {
    list(XtX = crossprod(d$X), Xty = drop(crossprod(d$X, d$y)), yy = sum(d$y^2), n = length(d$y))
  })
  log_density <- function(alpha) {
    eta <- plogis(alpha)
    vapply(eta, function(e) {
      h <- stats$historical
      d <- stats$current
      nig_update(d$XtX + e * h$XtX, d$Xty + e * h$Xty, d$yy + e * h$yy, d$n + e * h$n)$log_z -
        nig_update(e * h$XtX, e * h$Xty, e * h$yy, e * h$n)$log_z
    }, numeric(1)) + dbeta(eta, prior$eta[1], prior$eta[2], log = TRUE) +
      plogis(alpha, log.p = TRUE) + plogis(-alpha, log.p = TRUE)
  }

  # Locate the posterior mass on a coarse grid, then integrate on a fine one.
  coarse <- seq(-30, 30, length.out = 1201)
  coarse_density <- log_density(coarse)
  support <- range(coarse[coarse_density > max(coarse_density) - 40])
  alpha <- seq(support[1] - 0.1, support[2] + 0.1, length.out = 4000)
  log_weights <- log_density(alpha) + log(diff(alpha[1:2]))
  log_evidence <- max(log_weights) + log(sum(exp(log_weights - max(log_weights))))
  weights <- exp(log_weights - log_evidence)

  # Components carrying all but 1e-10 of the posterior mass of eta.
  by_weight <- order(weights, decreasing = TRUE)
  kept <- sort(by_weight[seq_len(which(cumsum(weights[by_weight]) >= 1 - 1e-10)[1])])
  components <- lapply(plogis(alpha[kept]), function(e) {
    h <- stats$historical
    d <- stats$current
    nig_update(d$XtX + e * h$XtX, d$Xty + e * h$Xty, d$yy + e * h$yy, d$n + e * h$n)
  })
  list(
    alpha = alpha, weights = weights, log_evidence = log_evidence,
    kept_weights = weights[kept] / sum(weights[kept]), components = components
  )
}

# Marginal CDF of one parameter under the exact posterior.
exact_cdf <- function(posterior, parameter, x) {
  if (parameter == "logit_eta") {
    return(approx(posterior$alpha, cumsum(posterior$weights), xout = x,
      yleft = 0, yright = 1, ties = "ordered")$y)
  }
  index <- match(parameter, param_names)
  result <- numeric(length(x))
  for (k in seq_along(posterior$components)) {
    component <- posterior$components[[k]]
    cdf <- if (parameter == "log_sigma") {
      # sigma^2 ~ InvGamma(shape, rate), so 1 / sigma^2 ~ Gamma(shape, rate).
      pgamma(exp(-2 * x), component$shape, rate = component$rate, lower.tail = FALSE)
    } else {
      # beta_j is t with 2 * shape degrees of freedom.
      scale <- sqrt(component$rate / component$shape * component$variance[index])
      pt((x - component$mean[index]) / scale, df = 2 * component$shape)
    }
    result <- result + posterior$kept_weights[k] * cdf
  }
  result
}

exact_density <- function(posterior, parameter, x) {
  if (parameter == "logit_eta") {
    step <- diff(posterior$alpha[1:2])
    return(approx(posterior$alpha, posterior$weights / step, xout = x, yleft = 0, yright = 0)$y)
  }
  step <- diff(x[1:2])
  c(0, diff(exact_cdf(posterior, parameter, x))) / step
}

exact_quantile_grid <- function(posterior, parameter, probabilities) {
  # Bracket the support with the mixture's components, then invert the CDF.
  index <- match(parameter, param_names)
  limits <- if (parameter == "logit_eta") {
    range(posterior$alpha)
  } else if (parameter == "log_sigma") {
    range(vapply(posterior$components, function(component) {
      -0.5 * log(qgamma(c(1 - 1e-9, 1e-9), component$shape, rate = component$rate))
    }, numeric(2)))
  } else {
    range(vapply(posterior$components, function(component) {
      component$mean[index] + c(-1, 1) * 12 *
        sqrt(component$rate / component$shape * component$variance[index])
    }, numeric(2)))
  }
  grid <- seq(limits[1], limits[2], length.out = 2001)
  approx(exact_cdf(posterior, parameter, grid), grid, xout = probabilities,
    ties = "ordered", rule = 2)$y
}

# Precompute the exact quantile functions that the W2 distances need.
exact_quantiles <- function(posterior, probabilities = (seq_len(4000) - 0.5) / 4000) {
  quantiles <- lapply(param_names, exact_quantile_grid, posterior = posterior,
    probabilities = probabilities)
  names(quantiles) <- param_names
  list(probabilities = probabilities, values = quantiles)
}

# W2 distance between the Gaussian marginal of a fit and the exact marginal,
# by the quantile coupling.
marginal_w2 <- function(fit, quantiles, parameter) {
  index <- match(parameter, fit$param_names)
  gaussian <- fit$loc[index] +
    sqrt(fit$covariance_matrix[index, index]) * qnorm(quantiles$probabilities)
  sqrt(mean((quantiles$values[[parameter]] - gaussian)^2))
}

# Metrics of one fit: KL(q || posterior) = log p(D | D0) - ELBO with the exact
# log(c0), mean W2 over the regression coefficients, and W2 for log(sigma)
# and logit(eta).
score_fit <- function(fit, data, posterior, quantiles, n_elbo_samples = 1e6) {
  current <- linear_regression_stats(data$current$X, data$current$y)
  historical <- linear_regression_stats(data$historical$X, data$historical$y)
  elbo <- vnpp_lr_elbo_cpp(current, historical, prior$mu0, prior$V0, prior$a, prior$b,
    prior$eta[1], prior$eta[2], fit$raw_params, n_elbo_samples,
    if (is.null(fit$variational_family)) "independent" else fit$variational_family)
  coefficients <- param_names[seq_len(dimension + 1)]
  data.frame(
    elbo = elbo$value, elbo_se = elbo$se,
    kl = posterior$log_evidence - elbo$value,
    w2_coefficients = mean(vapply(coefficients, marginal_w2, numeric(1),
      fit = fit, quantiles = quantiles)),
    w2_log_sigma = marginal_w2(fit, quantiles, "log_sigma"),
    w2_logit_eta = marginal_w2(fit, quantiles, "logit_eta"),
    time = fit$time_seconds
  )
}

score_fits <- function(fits, data) {
  posterior <- load_exact_posterior(data)
  quantiles <- posterior$quantiles
  scores <- lapply(seq_len(nrow(fits)), function(row) {
    fit <- fits$fit[[row]]
    if (!is.null(fit$error)) {
      return(data.frame(elbo = NA, elbo_se = NA, kl = NA, w2_coefficients = NA,
        w2_log_sigma = NA, w2_logit_eta = NA, time = fit$time_seconds))
    }
    score_fit(fit, data, posterior, quantiles)
  })
  cbind(fits[c("configuration", "seed")], do.call(rbind, scores))
}

# Both experiments share one copy of the exact posterior per scenario,
# recomputed when the data change.
load_exact_posterior <- function(data) {
  path <- file.path(ablation_dir, "exact_posterior.rds")
  if (file.exists(path)) {
    posterior <- readRDS(path)
    if (identical(posterior$data, data)) {
      return(posterior)
    }
  }
  posterior <- exact_posterior(data)
  posterior$quantiles <- exact_quantiles(posterior)
  posterior$data <- data
  dir.create(ablation_dir, recursive = TRUE, showWarnings = FALSE)
  saveRDS(posterior, path)
  posterior
}
