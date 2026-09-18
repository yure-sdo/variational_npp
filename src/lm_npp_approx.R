lm.npp.approx = function(
    mod,
    formula,
    data.list,
    a0.lognc,
    lognc,
    beta.mean         = NULL,
    beta.sd           = NULL,
    sigmasq.shape     = 2.1,
    sigmasq.scale     = 1.1,
    a0.shape1         = 1,
    a0.shape2         = 1,
    iter_warmup       = 1000,
    iter_sampling     = 1000,
    chains            = 4,
    evaluation_callback = NULL,
    ...
) {
  
  hdbayes:::data.checks(formula, gaussian('identity'), data.list, NULL)
  
  res          = hdbayes:::stack.data(formula = formula,
                            data.list = data.list)
  y            = res$y
  X            = res$X
  start.index  = res$start.index
  end.index    = res$end.index
  num.obs      = 1 + end.index - start.index
  p            = ncol(X)
  N            = length(y)
  
  ## Default prior on regression coefficients given sigmasq is N(0, sigmasq * 10^2)
  beta.mean = hdbayes:::to.vector(param = beta.mean, default.value = 0, len = p)
  beta.sd = hdbayes:::to.vector(param = beta.sd, default.value = 10, len = p)
  beta.cov = diag(beta.sd^2, nrow = p, ncol = p)
  
  standat = list(
    'p'               = p,
    'n'               = num.obs[1], # current data sample size
    'n0'              = num.obs[2],
    'y'               = y[start.index[1]:end.index[1]], # current data outcome after adjusting for offsets
    'X'               = X[start.index[1]:end.index[1], ], # current data design matrix
    'y0'              = y[start.index[2]:end.index[2]],
    'X0'              = X[start.index[2]:end.index[2], ],
    'mean_beta'       = beta.mean,
    'cov_beta'        = beta.cov,
    'sigmasq_shape'   = sigmasq.shape,
    'sigmasq_scale'   = sigmasq.scale,
    'a0_shape1'       = a0.shape1,
    'a0_shape2'       = a0.shape2,
    'a0_lognc'        = a0.lognc,
    'lognc'           = as.numeric(lognc),
    's'               = length(lognc)
  )
  
  ## fit model in cmdstanr
  fit = mod$sample(data = standat,
                   iter_warmup = iter_warmup, iter_sampling = iter_sampling, chains = chains,
                   ...)
  if (!is.null(evaluation_callback)) evaluation_callback(fit, "posterior")
  d   = fit$draws(format = 'draws_df')
  
  ## rename parameters
  oldnames = paste0("beta[", 1:p, "]")
  newnames = colnames(X)
  d = hdbayes:::rename.params(fit = fit, oldnames = oldnames, newnames = newnames)
  ## add data used for the variables specified in the data block of the Stan program as an attribute
  attr(x = d, which = 'data') = standat
  ## add model name as an attribute
  attr(x = d, which = 'model') = "lm_npp_approx"
  return(d)
}
