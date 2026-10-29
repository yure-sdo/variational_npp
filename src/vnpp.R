# Keep the compiled Rcpp module in a persistent project-local cache.  The
# cache is invalidated by sourceCpp when vnpp.cpp changes.
Rcpp::sourceCpp("src/vnpp.cpp", cacheDir = "src/.rcpp_cache", rebuild = FALSE)

# Data preparation -----------------------------------------------------------

vnpp_design <- function(X, y) {
  X <- as.matrix(X)
  storage.mode(X) <- "double"
  y <- as.numeric(y)

  if (nrow(X) != length(y) || nrow(X) < 1L || ncol(X) < 1L ||
    any(!is.finite(X)) || any(!is.finite(y))) {
    stop("X and y must be finite, nonempty, and have matching rows")
  }
  list(X = X, y = y)
}

linear_regression_stats <- function(X, y) {
  data <- vnpp_design(X, y)
  list(
    xx = crossprod(data$X),
    xy = drop(crossprod(data$X, data$y)),
    yy = sum(data$y^2),
    n = length(data$y)
  )
}

glm_regression_data <- function(X, y, family, offset = rep(0, length(y))) {
  data <- vnpp_design(X, y)
  if (!family %in% c("logistic", "poisson")) {
    stop("Invalid GLM family")
  }
  if (length(offset) != length(y) || any(!is.finite(offset))) {
    stop("Offsets must be finite and match the response length")
  }
  if (family == "logistic" && any(!data$y %in% c(0, 1))) {
    stop("Logistic responses must be zero or one")
  }
  if (family == "poisson" && any(data$y < 0 | data$y != floor(data$y))) {
    stop("Poisson responses must be nonnegative integers")
  }
  c(data, list(family = family, offset = as.numeric(offset)))
}

# Defaults and validation ----------------------------------------------------

vnpp_fit_defaults <- function(family) {
  switch(family,
    linear = list(
      num_iter = 20000L, num_warmup = 80000L,
      delta = c(1e-4, 0.5), gamma = c(1e-4, 0)
    ),
    logistic = list(
      num_iter = 20000L, num_warmup = 10000L,
      delta = c(1e-3, 0.5), gamma = c(5e-3, 0)
    ),
    poisson = list(
      num_iter = 10000L, num_warmup = 20000L,
      delta = c(1e-3, 0.5), gamma = c(1e-7, 0)
    )
  )
}

vnpp_validate_prior <- function(X_curr, X_hist, mu0, V0, a, b, prior_eta) {
  n_coefficients <- length(mu0)
  if (ncol(X_curr) != n_coefficients || ncol(X_hist) != n_coefficients ||
    !is.matrix(V0) || !identical(dim(V0), c(n_coefficients, n_coefficients)) ||
    any(!is.finite(mu0)) || any(!is.finite(V0)) || !isSymmetric(V0)) {
    stop("Incompatible design or prior dimensions, or invalid prior covariance")
  }
  chol(V0)

  if (length(a) != 1L || length(b) != 1L || length(prior_eta) != 2L ||
    any(!is.finite(c(a, b, prior_eta))) || any(c(a, b, prior_eta) <= 0)) {
    stop("Prior shape parameters and rate must be finite and positive")
  }
  invisible(NULL)
}

vnpp_validate_fit_settings <- function(num_iter, num_warmup, num_warmup_chain,
                                       delta, gamma, batch, chain_steps = 1L) {
  counts <- c(num_iter, num_warmup, num_warmup_chain, chain_steps)
  if (length(counts) != 4L || any(!is.finite(counts)) ||
    any(counts != floor(counts)) || any(counts > .Machine$integer.max) ||
    num_iter < 0 || num_warmup < 0 || num_warmup_chain < 0 || chain_steps < 1) {
    stop("Invalid iteration counts")
  }

  # Each schedule stores an initial value and a power-law exponent.
  schedules <- list(delta, gamma, batch)
  if (any(lengths(schedules) != 2L) || any(!is.finite(unlist(schedules))) ||
    delta[1] <= 0 || gamma[1] <= 0 || batch[1] < 1 ||
    batch[1] != floor(batch[1]) || any(c(delta[2], gamma[2], batch[2]) < 0)) {
    stop("Invalid delta, gamma, or batch schedule")
  }
  invisible(NULL)
}

vnpp_glm_mle <- function(historical) {
  glm_family <- if (historical$family == "logistic") {
    stats::binomial()
  } else {
    stats::poisson()
  }
  mle <- stats::glm.fit(
    x = historical$X,
    y = historical$y,
    offset = historical$offset,
    family = glm_family,
    control = stats::glm.control(maxit = 500L, epsilon = 1e-6)
  )
  if (!mle$converged || mle$rank != ncol(historical$X) ||
    any(!is.finite(mle$coefficients))) {
    stop("Historical GLM MLE did not converge or the design is rank deficient")
  }
  unname(mle$coefficients)
}

# Model interface ------------------------------------------------------------

# variational_family: full-covariance Gaussian q(theta) times an independent
# Gaussian q(logit_eta) ("independent"), the same with a diagonal q(theta)
# ("mean_field"), or a full-covariance Gaussian over (theta, logit_eta) ("joint").
# Matrices must include the intercept column. V0 is a covariance, not an SD.
# normaliser selects the estimator of d log(c0) / d eta: a persistent ULA
# ("langevin") or MALA chain, the exact derivative (linear regression only),
# or the Laplace approximation on an eta grid. MALA step sizes are calibrated on an
# eta grid before fitting. estimator_settings tunes them: mala_grid_size,
# mala_search_iterations, mala_search_steps, mala_initial_step,
# mala_target_acceptance, laplace_grid_size and chain_steps, the chain
# transitions per estimate (see EstimatorSettings in vnpp.cpp).
# Linear regression prior: beta | sigma^2 ~ N(mu0, sigma^2 V0),
# sigma^2 ~ InvGamma(a, b).
VNPP <- function(X_curr, y_curr, X_hist, y_hist,
                 mu0 = rep(0, ncol(X_curr)), V0 = NULL,
                 a = 2.1, b = 1.1, prior_eta = c(1, 1),
                 family = c("linear", "logistic", "poisson"),
                 normaliser = c("langevin", "exact", "mala", "laplace"),
                 variational_family = c("independent", "mean_field", "joint"),
                 estimator_settings = list(),
                 offset_curr = rep(0, length(y_curr)),
                 offset_hist = rep(0, length(y_hist))) {
  family <- match.arg(family)
  normaliser <- match.arg(normaliser)
  variational_family <- match.arg(variational_family)
  if (normaliser == "exact" && family != "linear") {
    stop("The exact normaliser is available only for linear regression")
  }

  n_coefficients <- length(mu0)
  if (is.null(V0)) {
    V0 <- if (family == "linear") {
      100 * diag(n_coefficients)
    } else {
      diag(c(25, rep(1, n_coefficients - 1L)), nrow = n_coefficients)
    }
  }
  vnpp_validate_prior(X_curr, X_hist, mu0, V0, a, b, prior_eta)

  if (family == "linear") {
    if (any(offset_curr != 0) || any(offset_hist != 0)) {
      stop("Linear regression does not support offsets")
    }
    current <- linear_regression_stats(X_curr, y_curr)
    historical <- linear_regression_stats(X_hist, y_hist)
  } else {
    current <- glm_regression_data(X_curr, y_curr, family, offset_curr)
    historical <- glm_regression_data(X_hist, y_hist, family, offset_hist)
  }

  defaults <- vnpp_fit_defaults(family)
  model <- new.env(parent = emptyenv())
  model$family <- family
  model$normaliser <- normaliser
  model$variational_family <- variational_family
  # With trace = TRUE (estimated normalisers only), the result also holds
  # chain_trace: per optimiser iteration (warmup first), the batch means of eta,
  # of the estimate of d log(c0) / d eta and, for linear regression, of its
  # exact value (NA otherwise). Tracing uses no random numbers, so the fit is
  # unchanged. chain_steps, if given, replaces estimator_settings$chain_steps:
  # the number of Langevin (or MALA) steps at each draw of eta, each with step
  # size gamma, before the chain's estimate is read.
  model$fit <- function(num_iter = defaults$num_iter,
                        num_warmup = defaults$num_warmup,
                        num_warmup_chain = 1000L,
                        delta = defaults$delta,
                        gamma = defaults$gamma,
                        batch = c(1, 0),
                        warmup_method = c("adam", "sgd"),
                        zero_init = FALSE, warmup_eta = 0.5,
                        learning_rate = 1e-3, trace = FALSE, chain_steps = NULL) {
    warmup_method <- match.arg(warmup_method)
    if (trace && normaliser == "exact") {
      stop("Tracing needs an estimated normaliser")
    }
    if (!is.null(chain_steps)) {
      estimator_settings$chain_steps <- chain_steps
    }
    vnpp_validate_fit_settings(
      num_iter, num_warmup, num_warmup_chain, delta, gamma, batch,
      if (is.null(estimator_settings$chain_steps)) 1L else estimator_settings$chain_steps
    )

    # num_iter = 0 fits by the warmup optimiser alone. zero_init starts q(theta)
    # and the chain at zero rather than the historical MLE (linear regression);
    # warmup_eta = NA burns the chain in at an eta drawn from the initial q;
    # learning_rate is that of the Adam warmup (linear regression). With
    # trace = TRUE the result also holds chain_trace: per optimiser iteration
    # (warmup first), the batch means of eta, of the estimate of
    # d log(c0) / d eta and of its exact value. Tracing uses no random
    # numbers, so the fit is unchanged.
    if (family == "linear") {
      # The C++ linear entry point computes the historical MLE from statistics.
      model$q <- vnpp_lr_fit_cpp(
        current = current, historical = historical,
        mu0 = mu0, V0 = V0, a = a, b = b,
        eta_a = prior_eta[1], eta_b = prior_eta[2],
        num_iter = num_iter, num_warmup = num_warmup,
        num_warmup_chain = num_warmup_chain,
        delta = delta, gamma = gamma, batch = batch,
        normaliser = normaliser, warmup_method = warmup_method,
        variational_family = variational_family,
        estimator_settings = estimator_settings,
        zero_init = zero_init, warmup_eta = as.numeric(warmup_eta),
        learning_rate = learning_rate, trace = trace
      )
    } else {
      # Initialise both the variational mean and particle at the historical MLE.
      model$q <- vnpp_glm_fit_cpp(
        current = current, historical = historical,
        mu0 = mu0, V0 = V0,
        eta_a = prior_eta[1], eta_b = prior_eta[2],
        initial = vnpp_glm_mle(historical),
        num_iter = num_iter, num_warmup = num_warmup,
        num_warmup_chain = num_warmup_chain,
        delta = delta, gamma = gamma, batch = batch, warmup_method = warmup_method,
        normaliser = normaliser, variational_family = variational_family,
        estimator_settings = estimator_settings, trace = trace
      )
    }
    model$q$loc <- drop(model$q$loc)
    model$q$warmup_method <- warmup_method
    model$q$variational_family <- variational_family
    model$q
  }
  class(model) <- "VNPP"
  model
}

# Draw on the fitted unconstrained scale and transform only logit_eta.
vnpp_samples <- function(q, n = 40000L) {
  if (length(n) != 1L || !is.finite(n) || n < 1 || n != floor(n)) {
    stop("n must be a positive integer")
  }
  noise <- matrix(rnorm(n * length(q$loc)), nrow = n)
  draws <- sweep(noise %*% t(q$scale_tril), 2L, q$loc, "+")
  draws[, ncol(draws)] <- plogis(draws[, ncol(draws)])
  draws
}
