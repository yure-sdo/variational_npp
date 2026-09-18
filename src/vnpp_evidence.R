logistic_log_c0_laplace <- function(eta, historical, prior_sd) {
  if (eta == 0) return(0)
  
  precision <- 1 / prior_sd^2
  dimension <- length(prior_sd)
  log_prior <- function(theta) sum(dnorm(theta, 0, prior_sd, log = TRUE))
  
  objective <- function(theta) {
    -(eta * vnpp_glm_likelihood_cpp(historical, theta)$value + log_prior(theta))
  }
  
  gradient <- function(theta) {
    -eta * drop(vnpp_glm_likelihood_cpp(historical, theta)$gradient) + precision * theta
  }
  
  optimum <- optim(rep(0, dimension), objective, gradient, method = "BFGS",
                   control = list(maxit = 500L, reltol = 1e-10))
  
  if (optimum$convergence != 0L) stop("Laplace mode optimization failed at eta = ", eta)
  
  predictor <- drop(historical$X %*% optimum$par + historical$offset)
  probability <- plogis(predictor)
  active <- probability >= 1e-9 & probability <= 1 - 1e-9
  weights <- eta * probability * (1 - probability) * active
  information <- crossprod(historical$X, historical$X * weights) + diag(precision, dimension)
  
  -optimum$value + dimension * log(2 * pi) / 2 - sum(log(diag(chol(information))))
}

logistic_fit_evidence <- function(fit, current, historical, prior_sd,
                                  n_samples = 1000, n_grid = 20) {
  eta_grid <- seq(0, 1, length.out = n_grid)
  
  normalizers <- vapply(eta_grid, logistic_log_c0_laplace, numeric(1),
                        historical = historical, prior_sd = prior_sd)
  
  log_c0 <- splinefun(eta_grid, normalizers, method = "fmm")
  
  # Temporary draws estimate the ELBO; no posterior samples are saved.
  noise <- matrix(rnorm(n_samples * length(fit$loc)), nrow = n_samples)
  draws <- sweep(noise %*% t(fit$scale_tril), 2, fit$loc, "+")
  dimension <- length(prior_sd)
  theta <- draws[, seq_len(dimension), drop = FALSE]
  alpha <- draws[, dimension + 1]
  eta <- plogis(alpha)
  
  log_likelihood <- function(data) {
    vapply(seq_len(n_samples), function(index) {
      vnpp_glm_likelihood_cpp(data, theta[index, ])$value
    }, numeric(1))
  }
  
  log_prior <- rowSums(vapply(seq_len(dimension), function(index) {
    dnorm(theta[, index], 0, prior_sd[index], log = TRUE)
  }, numeric(n_samples)))
  
  softplus <- function(x) pmax(x, 0) + log1p(exp(-abs(x)))
  
  terms <- log_likelihood(current) + eta * log_likelihood(historical) + log_prior -
    log_c0(eta) - softplus(alpha) - softplus(-alpha)
  
  entropy <- length(fit$loc) * (1 + log(2 * pi)) / 2 + sum(log(diag(fit$scale_tril)))
  
  list(elbo = mean(terms) + entropy, log_c0_at_one = tail(normalizers, 1),
       n_samples = n_samples, eta_grid = eta_grid, log_c0_grid = normalizers)
}
