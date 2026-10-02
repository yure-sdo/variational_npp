lm_npp_lognc <- function(mod,
                         formula,
                         histdata,
                         a0,
                         sigmasq_shape = 2.1,
                         sigmasq_scale = 1.1,
                         beta_sd = 10,
                         bridge_args = NULL,
                         iter_warmup = 1000,
                         iter_sampling = 1000,
                         chains = 4,
                         ...) {
  y0 <- model.response(model.frame(formula, histdata))
  n0 <- length(y0)
  X0 <- model.matrix(formula, histdata)
  p <- ncol(X0)

  if (length(a0) != 1 || a0 < 0 || a0 > 1) {
    stop("a0 must be a scalar in [0,1]")
  }

  beta_mean <- rep(0, p)
  beta_sd <- rep_len(beta_sd, p)
  beta_cov <- diag(beta_sd^2, p)
  # Lower-triangular Cholesky factor, matching Stan's cholesky_decompose.
  L_beta_cov <- t(chol(beta_cov))

  standat <- list(
    n0 = n0,
    p = p,
    y0 = y0,
    X0 = X0,
    mean_beta = beta_mean,
    cov_beta = beta_cov,
    sigmasq_shape = sigmasq_shape,
    sigmasq_scale = sigmasq_scale,
    a0 = a0
  )

  fit <- mod$sample(
    data = standat,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    chains = chains,
    ...
  )

  draws <- fit$draws(format = "draws_matrix")
  draws_summary <- posterior::summarise_draws(draws)

  # Log unnormalised posterior, matching the Stan program on the sampled scale.
  log_density <- function(pars, data) {
    beta_raw <- pars[paste0("beta_raw[", 1:data$p, "]")]
    sigmasq <- pars["sigmasq"]

    beta <- data$mean_beta + sqrt(sigmasq) * as.vector(data$L_beta_cov %*% beta_raw)

    sigmasq_lp <- invgamma::dinvgamma(
      sigmasq,
      # invgamma's `rate` is the inverse-gamma scale, matching Stan's
      # inv_gamma_lpdf second argument; its `scale` is the reciprocal.
      shape = data$sigmasq_shape, rate = data$sigmasq_scale, log = TRUE
    )
    prior_lp <- sum(dnorm(beta_raw, mean = 0, sd = 1, log = TRUE)) + sigmasq_lp

    mu <- drop(data$X0 %*% beta)
    log_lik <- sum(dnorm(data$y0, mu, sqrt(sigmasq), log = TRUE))

    prior_lp + data$a0 * log_lik
  }

  standat$L_beta_cov <- L_beta_cov

  # Keep only the sampled parameters: beta_raw[1:p] and sigmasq.
  keep_cols <- c(paste0("beta_raw[", 1:p, "]"), "sigmasq")
  post_samples <- draws |>
    posterior::subset_draws(variable = keep_cols) |>
    posterior::as_draws_matrix()

  lb <- c(rep(-Inf, p), 0)
  ub <- rep(Inf, p + 1)
  names(lb) <- names(ub) <- colnames(post_samples)

  bridge_args$silent <- TRUE

  bridge <- do.call(
    bridgesampling::bridge_sampler,
    append(
      list(
        samples = post_samples,
        log_posterior = log_density,
        data = standat,
        lb = lb,
        ub = ub
      ),
      bridge_args
    )
  )

  c(
    a0 = a0,
    lognc = bridge$logml,
    min_ess_bulk = min(draws_summary$ess_bulk),
    max_Rhat = max(draws_summary$rhat)
  )
}
