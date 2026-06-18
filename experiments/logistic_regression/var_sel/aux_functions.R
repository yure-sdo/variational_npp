# function to compute power set
powerset <- function(x) {
  sets <- lapply(1:(length(x)), function(i) combn(x, i, simplify = F))
  unlist(sets, recursive = F)
}

# function to create formula
create_formula <- function(x, outcome) {
  as.formula(paste(paste(outcome, "~", sep = " "), paste(x, collapse = "+")))
}

# function to get covariates from models
get_covariates <- function(x) {
  paste(x, collapse = ", ")
}

# function to elicit beta prior parameters from mean and variance or cv
elicit_beta_mean_cv <- function(m0, v0 = NULL, cv = 1) {
  if (!is.null(v0)) {
    a <- -(m0 * v0 + m0 ^ 3 - m0 ^ 2) / v0
    b <- ((m0 - 1) * v0 + m0 ^ 3 - 2 * m0 ^ 2 + m0) / v0
  } else{
    a <- -(m0 * (cv * m0) ^ 2 + m0 ^ 3 - m0 ^ 2) / (cv * m0) ^ 2
    b <- ((m0 - 1) * (cv * m0) ^ 2 + m0 ^ 3 - 2 * m0 ^ 2 + m0) / (cv * m0) ^
      2
  }
  if (a < 0 || b < 0) {
    warning("Warning: at least one of the obtained parameters is not valid")
  }
  return(list(a = a, b = b))
}

# function to compute prior model probabilities
logp0 <- function(formula,
                  ...) {
  n_pred <- length(attr(terms(formula), "term.labels"))
  beta_sd <- c(5, rep(1, n_pred))
  hdbayes::glm.npp.lognc(
    formula = formula,
    beta.sd = beta_sd,
    ...
  )
}

# function to compute log-normalizing constant for a0
logncfun <- function(a0,
                     ...){
  hdbayes::glm.npp.lognc(
    a0 = a0,
    ...
  )
}

# function to compute posterior samples of beta for a given model
post_beta <- function(formula, 
                      c0, 
                      data,
                      family,
                      delta0,
                      lambda0,
                      iter_warmup,
                      iter_sampling) {
  n_pred <- length(attr(terms(formula), "term.labels"))
  a0.lognc <- lapply(a0_seq, 
                     logncfun, 
                     formula = formula, 
                     family = family, 
                     histdata = data[[2]], 
                     iter_warmup = iter_warmup,
                     iter_sampling = iter_sampling, 
                     chains = 4, 
                     refresh = 0,
                     beta.sd = c(5, rep(1, n_pred))
  )
  a0.lognc <- data.frame(do.call(rbind, a0.lognc))
  fit <- hdbayes::glm.npp(formula, 
                          data = data,
                          family = family,
                          a0.lognc = a0.lognc$a0,
                          lognc = matrix(a0.lognc$lognc, ncol = 1),
                          a0.shape1 = delta0,
                          a0.shape2 = lambda0,
                          iter_warmup = iter_warmup,
                          iter_sampling = iter_sampling, 
                          chains = 4, 
                          refresh = 0,
                          beta.sd = c(5, rep(1, n_pred))
  )
}

# function to compute posterior model probabilities
post_models <- function(logp0_models, logml_models) {
  logp0_models <- sapply(logp0_models, function(x) x[2])
  logml_models <- unlist(data.frame(do.call(rbind, logml_models))$logml)
  post_model <- exp(logml_models + logp0_models -
                      logSumExp(logml_models + logp0_models))
}

# function to compute model probabilities
samples_models <- function(data,
                           outcome,
                           family,
                           a0_seq,
                           c0,
                           d0,
                           delta0,
                           lambda0,
                           iter_warmup,
                           iter_sampling,
                           num_cores = 10) {
  
  current_data <- data[[1]]
  hist_data <- data[[2]]
  
  covariates <- colnames(current_data)[colnames(current_data) != outcome]
  pset <- powerset(covariates)
  formulas <- lapply(pset, create_formula, outcome = outcome)
  
  covariates_models <- lapply(pset, get_covariates)
  
  cl <- parallel::makeCluster(num_cores)
  on.exit(parallel::stopCluster(cl))
  parallel::clusterExport(cl, varlist = c('a0_seq',
                                          'family',
                                          'data',
                                          'c0',
                                          'd0',
                                          'delta0',
                                          'lambda0',
                                          'iter_warmup',
                                          'iter_sampling',
                                          'logncfun'),
                          envir = environment()
  )
  
  logp0_models <- parLapply(
    cl = cl,
    X = formulas,
    fun = logp0,
    family = family,
    histdata = hist_data,
    a0 = 1,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    chains = 4,
    refresh = 0
  )
  
  post_betam  <- parLapply(
    cl = cl,
    X = formulas,
    fun = post_beta,
    c0 = c0, 
    data = data,
    family = family,
    delta0 = delta0,
    lambda0 = lambda0,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling
  )
  
  logml_models <- parLapply(
    cl = cl,
    X = post_betam,
    fun = hdbayes::glm.logml.npp
  )
  
  prior_models <- exp(sapply(logp0_models, function(x) x[2]) -
                        logSumExp(sapply(logp0_models, function(x) x[2]))
  )
  
  post_models <- post_models(logp0_models, logml_models)
  
  df_post <- data.frame(model = unlist(covariates_models),
                        prior_model = prior_models,
                        ml = exp(unlist(data.frame(do.call(rbind, logml_models))$logml)),
                        post_model = post_models
  )
  
  df_post_ord <- df_post[order(df_post$post_model, decreasing = TRUE),]
  rownames(df_post_ord) <- 1:nrow(df_post_ord)
  return(list(logp0_models = logp0_models,
              post_betam = post_betam,
              logml_models = logml_models,
              df_post = df_post,
              df_post_ord = df_post_ord))
}
