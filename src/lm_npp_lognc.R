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
  
  ## --- Log unnormalized posterior (exact match to Stan) ---
  log_density = function(pars, data) {
    
    beta    = pars[paste0("beta[", 1:data$p, "]")]
    sigmasq = pars["sigmasq"]
    
    prior_lp =
      dmvnorm(beta, mean = data$mean_beta, sigma = data$cov_beta * sigmasq, log = TRUE) +
      dinvgamma(sigmasq, shape = data$sigmasq_shape, scale = data$sigmasq_scale, log = TRUE)
    
    mu = drop(data$X0 %*% beta)
    ll = sum(dnorm(data$y0, mu, sqrt(sigmasq), log = TRUE))
    
    prior_lp + data$a0 * ll
  }
  
  post_samples = as.matrix(draws[, -1, drop = FALSE])
  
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
