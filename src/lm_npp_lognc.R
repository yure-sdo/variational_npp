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
                         rhat_threshold = NULL,
                         ess_threshold = NULL,
                         max_iter_sampling = 32000,
                         centred_from = 0.01,
                         ...) {
  y0 <- model.response(model.frame(formula, histdata))
  n0 <- length(y0)
  X0 <- model.matrix(formula, histdata)
  p <- ncol(X0)

  if (length(a0) != 1 || a0 < 0 || a0 > 1) {
    stop("a0 must be a scalar in [0,1]")
  }

  # At a0 = 0 the power prior is the normalised initial prior.
  if (a0 == 0) {
    return(c(a0 = 0, lognc = 0, min_ess_bulk = NA, max_Rhat = NA, iter_sampling = 0))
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
    a0 = a0,
    # Centred coefficients from a0 = centred_from, where the historical data
    # dominate the prior; non-centred below.
    centred = as.integer(a0 >= centred_from)
  )

  fit <- mod$sample(
    data = standat,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    chains = chains,
    ...
  )

  draws <- fit$draws(format = "draws_array")
  draws_summary <- posterior::summarise_draws(draws)

  # With thresholds, keep sampling until max R-hat < rhat_threshold and min
  # bulk ESS > ess_threshold, doubling the draws each time. The chains continue
  # from their last draws with the step size and metric adapted in warmup, so
  # warmup runs once.
  converged <- function(summary) {
    (is.null(rhat_threshold) || max(summary$rhat) < rhat_threshold) &&
      (is.null(ess_threshold) || min(summary$ess_bulk) > ess_threshold)
  }
  if (!is.null(rhat_threshold) || !is.null(ess_threshold)) {
    step_size <- fit$metadata()$step_size_adaptation
    metric_files <- vapply(fit$inv_metric(matrix = FALSE), function(inv_metric) {
      file <- tempfile(fileext = ".json")
      jsonlite::write_json(list(inv_metric = inv_metric), file, digits = NA)
      file
    }, character(1))
    on.exit(unlink(metric_files), add = TRUE)
    sampled <- c(paste0("beta_free[", 1:p, "]"), "sigmasq")

    while (!converged(draws_summary) && posterior::niterations(draws) < max_iter_sampling) {
      last <- draws[posterior::niterations(draws), , sampled, drop = FALSE]
      init <- lapply(seq_len(chains), function(chain) {
        values <- as.vector(last[1, chain, ])
        list(beta_free = values[1:p], sigmasq = values[p + 1])
      })
      fit <- mod$sample(
        data = standat,
        iter_warmup = 0,
        iter_sampling = min(posterior::niterations(draws),
                            max_iter_sampling - posterior::niterations(draws)),
        chains = chains,
        adapt_engaged = FALSE,
        step_size = step_size,
        metric_file = metric_files,
        init = init,
        ...
      )
      draws <- posterior::bind_draws(draws, fit$draws(format = "draws_array"),
                                     along = "iteration")
      draws_summary <- posterior::summarise_draws(draws)
    }
    if (!converged(draws_summary)) {
      warning("Convergence thresholds not met for a0 = ", signif(a0, 4),
              " after ", posterior::niterations(draws), " sampling iterations")
    }
  }
  n_iterations <- posterior::niterations(draws)
  draws <- posterior::as_draws_matrix(draws)

  # Log unnormalised posterior, matching the Stan program on the sampled scale.
  log_density <- function(pars, data) {
    beta_free <- pars[paste0("beta_free[", 1:data$p, "]")]
    sigmasq <- pars["sigmasq"]

    if (data$centred == 1) {
      # beta | sigmasq ~ N(mean_beta, sigmasq * L L').
      beta <- beta_free
      z <- forwardsolve(data$L_beta_cov, beta - data$mean_beta)
      beta_lp <- -0.5 * data$p * log(2 * pi * sigmasq) - sum(log(diag(data$L_beta_cov))) -
        0.5 * sum(z^2) / sigmasq
    } else {
      beta <- data$mean_beta + sqrt(sigmasq) * as.vector(data$L_beta_cov %*% beta_free)
      beta_lp <- sum(dnorm(beta_free, mean = 0, sd = 1, log = TRUE))
    }

    sigmasq_lp <- invgamma::dinvgamma(
      sigmasq,
      # invgamma's `rate` is the inverse-gamma scale, matching Stan's
      # inv_gamma_lpdf second argument; its `scale` is the reciprocal.
      shape = data$sigmasq_shape, rate = data$sigmasq_scale, log = TRUE
    )
    prior_lp <- beta_lp + sigmasq_lp

    mu <- drop(data$X0 %*% beta)
    log_lik <- sum(dnorm(data$y0, mu, sqrt(sigmasq), log = TRUE))

    prior_lp + data$a0 * log_lik
  }

  standat$L_beta_cov <- L_beta_cov

  # Keep only the sampled parameters: beta_free[1:p] and sigmasq.
  keep_cols <- c(paste0("beta_free[", 1:p, "]"), "sigmasq")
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
    max_Rhat = max(draws_summary$rhat),
    iter_sampling = n_iterations
  )
}
