# All nonempty subsets of x.
powerset <- function(x) {
  sets <- lapply(seq_along(x), function(i) combn(x, i, simplify = FALSE))
  unlist(sets, recursive = FALSE)
}

create_formula <- function(x, outcome) {
  as.formula(paste(outcome, "~", paste(x, collapse = "+")))
}

get_covariates <- function(x) {
  paste(x, collapse = ", ")
}

# Log prior model weight: log-normalising constant of the power prior at a0 = 1.
logp0 <- function(formula, ...) {
  n_pred <- length(attr(terms(formula), "term.labels"))
  hdbayes::glm.npp.lognc(formula = formula, beta.sd = c(5, rep(1, n_pred)), ...)
}

lognc_fun <- function(a0, ...) {
  # At a0 = 0 the power prior is the normalised initial prior.
  if (a0 == 0) {
    return(c(a0 = 0, lognc = 0, min_ess_bulk = NA, max_Rhat = NA))
  }
  hdbayes::glm.npp.lognc(a0 = a0, ...)
}

# Approximate-normaliser NPP posterior for one model.
post_beta <- function(formula,
                      data,
                      family,
                      a0_seq,
                      delta0,
                      lambda0,
                      iter_warmup,
                      iter_sampling) {
  n_pred <- length(attr(terms(formula), "term.labels"))
  a0_lognc <- lapply(
    a0_seq,
    lognc_fun,
    formula = formula,
    family = family,
    histdata = data[[2]],
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    chains = 4,
    refresh = 0,
    beta.sd = c(5, rep(1, n_pred))
  )
  a0_lognc <- data.frame(do.call(rbind, a0_lognc))
  hdbayes::glm.npp(
    formula,
    data = data,
    family = family,
    a0.lognc = a0_lognc$a0,
    lognc = matrix(a0_lognc$lognc, ncol = 1),
    a0.shape1 = delta0,
    a0.shape2 = lambda0,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    chains = 4,
    refresh = 0,
    beta.sd = c(5, rep(1, n_pred))
  )
}

# Normalised posterior model probabilities from log prior weights and log evidences.
post_models <- function(logp0_models, logml_models) {
  logp0_models <- sapply(logp0_models, function(x) x[2])
  logml_models <- unlist(data.frame(do.call(rbind, logml_models))$logml)
  exp(logml_models + logp0_models - matrixStats::logSumExp(logml_models + logp0_models))
}

# Fit every submodel in parallel and compute posterior model probabilities.
# Uses the future plan set by the caller. Each model gets its own RNG stream
# derived from the caller's seed, so results do not depend on the number of workers.
samples_models <- function(data,
                           outcome,
                           family,
                           a0_seq,
                           delta0,
                           lambda0,
                           iter_warmup,
                           iter_sampling) {
  current_data <- data[[1]]
  hist_data <- data[[2]]

  covariates <- colnames(current_data)[colnames(current_data) != outcome]
  pset <- powerset(covariates)
  formulas <- lapply(pset, create_formula, outcome = outcome)

  covariates_models <- lapply(pset, get_covariates)

  seeded <- furrr::furrr_options(seed = TRUE)

  logp0_models <- furrr::future_map(
    formulas,
    logp0,
    family = family,
    histdata = hist_data,
    a0 = 1,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    chains = 4,
    refresh = 0,
    .options = seeded
  )

  post_betam <- furrr::future_map(
    formulas,
    post_beta,
    data = data,
    family = family,
    a0_seq = a0_seq,
    delta0 = delta0,
    lambda0 = lambda0,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    .options = seeded
  )

  logml_models <- furrr::future_map(post_betam, hdbayes::glm.logml.npp, .options = seeded)

  log_prior_weights <- sapply(logp0_models, function(x) x[2])
  prior_models <- exp(log_prior_weights - matrixStats::logSumExp(log_prior_weights))

  df_post <- data.frame(
    model = unlist(covariates_models),
    prior_model = prior_models,
    ml = exp(unlist(data.frame(do.call(rbind, logml_models))$logml)),
    post_model = post_models(logp0_models, logml_models)
  )

  df_post_ord <- df_post[order(df_post$post_model, decreasing = TRUE), ]
  rownames(df_post_ord) <- seq_len(nrow(df_post_ord))
  list(
    logp0_models = logp0_models,
    post_betam = post_betam,
    logml_models = logml_models,
    df_post = df_post,
    df_post_ord = df_post_ord
  )
}
