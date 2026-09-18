lm.npp.lognc = function(
    mod,
    formula,
    histdata,
    a0,
    beta.mean     = NULL,
    beta.sd       = NULL,
    sigmasq.shape = 2.1,
    sigmasq.scale = 1.1,
    bridge.args   = NULL,
    iter_warmup   = 1000,
    iter_sampling = 1000,
    chains        = 4,
    ...
) {
  
  ## --- Data prep ---
  y0 = model.response(model.frame(formula, histdata))
  n0 = length(y0)
  X0 = model.matrix(formula, histdata)
  p  = ncol(X0)
  
  if (length(a0) != 1 || a0 < 0 || a0 > 1)
    stop("a0 must be a scalar in [0,1]")
  
  beta.mean = rep(0, p)
  beta.sd   = rep(10, p)
  beta.cov  = diag(beta.sd^2, p)
  L_beta_cov = t(chol(beta.cov))  # lower-triangular Cholesky, matches Stan's cholesky_decompose
  
  standat = list(
    n0 = n0,
    p  = p,
    y0 = y0,
    X0 = X0,
    mean_beta = beta.mean,
    cov_beta  = beta.cov,
    sigmasq_shape = sigmasq.shape,
    sigmasq_scale = sigmasq.scale,
    a0 = a0
  )
  
  ## --- Fit power-prior posterior ---
  
  fit = mod$sample(
    data = standat,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    chains = chains,
    ...
  )
  
  draws = fit$draws(format = "draws_matrix")
  summ  = posterior::summarise_draws(draws)
  
  ## --- Log unnormalized posterior (exact match to Stan, in terms of sampled params) ---
  log_density = function(pars, data) {
    
    beta_raw = pars[paste0("beta_raw[", 1:data$p, "]")]
    sigmasq  = pars["sigmasq"]
    
    beta = data$mean_beta + sqrt(sigmasq) * as.vector(data$L_beta_cov %*% beta_raw)
    
    prior_lp =
      sum(dnorm(beta_raw, mean = 0, sd = 1, log = TRUE)) +
      dinvgamma(sigmasq, shape = data$sigmasq_shape, scale = data$sigmasq_scale, log = TRUE)
    
    mu = drop(data$X0 %*% beta)
    ll = sum(dnorm(data$y0, mu, sqrt(sigmasq), log = TRUE))
    
    prior_lp + data$a0 * ll
  }
  
  standat$L_beta_cov = L_beta_cov  # needed inside log_density
  
  ## select only the sampled parameters: beta_raw[1:p] and sigmasq
  keep_cols = c(paste0("beta_raw[", 1:p, "]"), "sigmasq")
  post_samples <- draws |>
    posterior::subset_draws(variable = keep_cols) |>
    posterior::as_draws_matrix()
  
  lb = c(rep(-Inf, p), 0)
  ub = rep(Inf, p + 1)
  names(lb) = names(ub) = colnames(post_samples)
  
  bridge.args$silent <- TRUE
  
  bs = do.call(
    bridgesampling::bridge_sampler,
    append(
      list(
        samples = post_samples,
        log_posterior = log_density,
        data = standat,
        lb = lb,
        ub = ub
      ),
      bridge.args
    )
  )
  
  c(
    a0 = a0,
    lognc = bs$logml,
    min_ess_bulk = min(summ$ess_bulk),
    max_Rhat = max(summ$rhat)
  )
}
