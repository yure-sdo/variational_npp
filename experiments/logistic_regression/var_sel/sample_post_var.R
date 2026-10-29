source("src/vnpp.R")
source("src/vnpp_evidence.R")
source("src/chain_trace.R")

historical <- read.csv("data/logistic_regression/actg019.csv")
current <- read.csv("data/logistic_regression/actg036.csv")

# Standardise age and cd4 with the current-data (ACTG036) moments.
standardisation <- list()
for (parameter in c("age", "cd4")) {
  centre <- mean(current[[parameter]])
  scale <- sd(current[[parameter]])
  standardisation[[parameter]] <- c(centre = centre, scale = scale)
  historical[[parameter]] <- (historical[[parameter]] - centre) / scale
  current[[parameter]] <- (current[[parameter]] - centre) / scale
}

models <- list(
  M1 = c("age", "treatment", "race", "cd4"),
  M2 = c("age", "treatment", "cd4"),
  M3 = c("treatment", "race", "cd4"),
  M4 = c("treatment", "cd4"),
  M5 = c("age", "race", "cd4"),
  M6 = c("age", "cd4"),
  M7 = c("race", "cd4"),
  M8 = "cd4",
  M9 = c("age", "treatment", "race"),
  M10 = c("age", "treatment"),
  M11 = c("treatment", "race"),
  M12 = c("age", "race"),
  M13 = "treatment",
  M14 = "age",
  M15 = "race"
)

fits <- list()
traces <- list()

for (model_id in names(models)) {
  set.seed(0)

  covariates <- models[[model_id]]
  X_hist <- cbind(1, as.matrix(historical[, covariates, drop = FALSE]))
  X_curr <- cbind(1, as.matrix(current[, covariates, drop = FALSE]))
  prior_sd <- c(5, rep(1, length(covariates)))

  model <- VNPP(X_curr, current$outcome, X_hist, historical$outcome,
    family = "logistic",
    V0 = diag(prior_sd^2), prior_eta = c(1, 1)
  )

  start <- proc.time()[["elapsed"]]

  # The chain settings of experiments/logistic_regression/variational.R.
  fit <- model$fit(
    warmup_method = "sgd",
    num_iter = 30000L, num_warmup = 10000L, num_warmup_chain = 1000L,
    delta = c(1e-3, 0.5), gamma = c(5e-4, 0), batch = c(4, 0), chain_steps = 20, trace = TRUE
  )

  fit$param_names <- c("(Intercept)", covariates, "logit_eta")
  fit$model_id <- model_id
  fit$covariates <- covariates
  fit$family <- "logistic"
  fit$normaliser <- "langevin"
  fit$standardisation <- standardisation
  fit$evidence <- logistic_fit_evidence(
    fit, glm_regression_data(X_curr, current$outcome, "logistic"),
    glm_regression_data(X_hist, historical$outcome, "logistic"), prior_sd
  )
  fit$time_seconds <- proc.time()[["elapsed"]] - start
  taken <- take_chain_trace(
    fit, paste0(model_id, ": ", paste(covariates, collapse = ", ")), num_warmup = 10000
  )
  fits[[model_id]] <- taken$fit
  traces[[model_id]] <- taken$trace
}

output_file <- "data/logistic_regression/var_sel/fits_variational.rds"
dir.create(dirname(output_file), recursive = TRUE, showWarnings = FALSE)
saveRDS(fits, output_file)
saveRDS(do.call(rbind, traces), file.path(dirname(output_file), "chain_trace.rds"))
