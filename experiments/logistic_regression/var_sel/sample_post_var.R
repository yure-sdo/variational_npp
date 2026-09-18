source("src/vnpp.R")
source("src/vnpp_evidence.R")

historical <- read.csv("data/logistic_regression/actg019.csv")
current <- read.csv("data/logistic_regression/actg036.csv")

standardization <- list()
for (parameter in c("age", "cd4")) {
  center <- mean(historical[[parameter]])
  scale <- sd(historical[[parameter]])
  standardization[[parameter]] <- c(center = center, scale = scale)
  historical[[parameter]] <- (historical[[parameter]] - center) / scale
  current[[parameter]] <- (current[[parameter]] - center) / scale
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

for (model_id in names(models)) {
  set.seed(0)
  
  covariates <- models[[model_id]]
  X_hist <- cbind(1, as.matrix(historical[, covariates, drop = FALSE]))
  X_curr <- cbind(1, as.matrix(current[, covariates, drop = FALSE]))
  prior_sd <- c(5, rep(1, length(covariates)))
  
  model <- VNPP(X_curr, current$outcome, X_hist, historical$outcome, family = "logistic",
                V0 = diag(prior_sd^2), prior_eta = c(1, 1))
  
  start <- proc.time()[["elapsed"]]
  
  fit <- model$fit(warmup_method = "sgd", num_iter = 30000L, num_warmup = 10000L, num_warmup_chain = 1000L,
                   delta = c(1e-3, 0.5), gamma = c(5e-3, 0), batch = c(1, 0))
  
  fit$param_names <- c("(Intercept)", covariates, "logit_eta")
  fit$model_id <- model_id
  fit$covariates <- covariates
  fit$family <- "logistic"
  fit$normalizer <- "langevin"
  fit$standardization <- standardization
  fit$evidence <- logistic_fit_evidence(
    fit, glm_regression_data(X_curr, current$outcome, "logistic"),
    glm_regression_data(X_hist, historical$outcome, "logistic"), prior_sd
  )
  fit$time_seconds <- proc.time()[["elapsed"]] - start
  fits[[model_id]] <- fit
}

saveRDS(fits, "data/logistic_regression/var_sel/fits_variational.rds")
