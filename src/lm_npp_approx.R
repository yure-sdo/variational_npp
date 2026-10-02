lm_npp_approx <- function(mod,
                          formula,
                          data_list,
                          a0_lognc,
                          lognc,
                          beta_mean = NULL,
                          beta_sd = NULL,
                          sigmasq_shape = 2.1,
                          sigmasq_scale = 1.1,
                          a0_shape1 = 1,
                          a0_shape2 = 1,
                          iter_warmup = 1000,
                          iter_sampling = 1000,
                          chains = 4,
                          evaluation_callback = NULL,
                          ...) {
  hdbayes:::data.checks(formula, gaussian("identity"), data_list, NULL)

  stacked <- hdbayes:::stack.data(formula = formula, data.list = data_list)
  y <- stacked$y
  X <- stacked$X
  start_index <- stacked$start.index
  end_index <- stacked$end.index
  num_obs <- 1 + end_index - start_index
  p <- ncol(X)

  # Default coefficient prior: N(0, sigmasq * 10^2)
  beta_mean <- hdbayes:::to.vector(param = beta_mean, default.value = 0, len = p)
  beta_sd <- hdbayes:::to.vector(param = beta_sd, default.value = 10, len = p)
  beta_cov <- diag(beta_sd^2, nrow = p, ncol = p)

  standat <- list(
    p = p,
    n = num_obs[1], # current data sample size
    n0 = num_obs[2],
    y = y[start_index[1]:end_index[1]], # current data outcome
    X = X[start_index[1]:end_index[1], ], # current data design matrix
    y0 = y[start_index[2]:end_index[2]],
    X0 = X[start_index[2]:end_index[2], ],
    mean_beta = beta_mean,
    cov_beta = beta_cov,
    sigmasq_shape = sigmasq_shape,
    sigmasq_scale = sigmasq_scale,
    a0_shape1 = a0_shape1,
    a0_shape2 = a0_shape2,
    a0_lognc = a0_lognc,
    lognc = as.numeric(lognc),
    s = length(lognc)
  )

  fit <- mod$sample(
    data = standat,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    chains = chains,
    ...
  )
  if (!is.null(evaluation_callback)) evaluation_callback(fit, "posterior")

  old_names <- paste0("beta[", 1:p, "]")
  new_names <- colnames(X)
  draws <- hdbayes:::rename.params(fit = fit, oldnames = old_names, newnames = new_names)
  attr(draws, "data") <- standat
  attr(draws, "model") <- "lm_npp_approx"
  draws
}
