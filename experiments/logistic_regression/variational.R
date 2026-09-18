source("src/vnpp.R")

set.seed(0)

hist_data <- read.csv("data/logistic_regression/actg019.csv")
curr_data <- read.csv("data/logistic_regression/actg036.csv")

standardization <- list()
for (name in c("age", "cd4")) {
  center <- mean(hist_data[[name]])
  scale <- sd(hist_data[[name]])
  standardization[[name]] <- c(center = center, scale = scale)
  hist_data[[name]] <- (hist_data[[name]] - center) / scale
  curr_data[[name]] <- (curr_data[[name]] - center) / scale
}

cols <- c("age", "race", "treatment", "cd4")

X_hist <- cbind(1, as.matrix(hist_data[, cols]))
X_curr <- cbind(1, as.matrix(curr_data[, cols]))

model <- VNPP(X_curr, curr_data$outcome, X_hist, hist_data$outcome,
              family = "logistic", mu0 = rep(0, 5),
              V0 = diag(c(25, 1, 1, 1, 1)), prior_eta = c(1, 1))

start <- proc.time()[["elapsed"]]

q <- model$fit(
  warmup_method = "sgd",
  num_iter = 20000, num_warmup = 10000, num_warmup_chain = 1000,
  delta = c(1e-3, 0.5), gamma = c(5e-3, 0), batch = c(1, 0)
)

q$time_seconds <- proc.time()[["elapsed"]] - start
q$param_names <- c("(Intercept)", cols, "logit_eta")
q$standardization <- standardization
q$family <- "logistic"
q$normalizer <- "langevin"

saveRDS(q, "data/logistic_regression/fit_variational.rds")
