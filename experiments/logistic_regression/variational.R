source("src/vnpp.R")
source("src/chain_trace.R")

set.seed(0)

hist_data <- read.csv("data/logistic_regression/actg019.csv")
curr_data <- read.csv("data/logistic_regression/actg036.csv")

# Standardise age and cd4 with the current-data (ACTG036) moments.
standardisation <- list()
for (name in c("age", "cd4")) {
  centre <- mean(curr_data[[name]])
  scale <- sd(curr_data[[name]])
  standardisation[[name]] <- c(centre = centre, scale = scale)
  hist_data[[name]] <- (hist_data[[name]] - centre) / scale
  curr_data[[name]] <- (curr_data[[name]] - centre) / scale
}

cols <- c("age", "race", "treatment", "cd4")

X_hist <- cbind(1, as.matrix(hist_data[, cols]))
X_curr <- cbind(1, as.matrix(curr_data[, cols]))

model <- VNPP(X_curr, curr_data$outcome, X_hist, hist_data$outcome,
  family = "logistic", mu0 = rep(0, 5),
  V0 = diag(c(25, 1, 1, 1, 1)), prior_eta = c(1, 1)
)

start <- proc.time()[["elapsed"]]

# d log(c0) / d eta is nearly flat in eta here, so q(eta) is sensitive to any
# error of the chain that changes with eta: lag (too few steps) or step-size
# bias (too large a step). Several draws per iteration keep the optimiser noise low.
q <- model$fit(
  warmup_method = "sgd",
  num_iter = 20000, num_warmup = 10000, num_warmup_chain = 1000,
  delta = c(1e-3, 0.5), gamma = c(5e-4, 0), batch = c(4, 0), chain_steps = 20, trace = TRUE
)

q$time_seconds <- proc.time()[["elapsed"]] - start
q$param_names <- c("(Intercept)", cols, "logit_eta")
q$standardisation <- standardisation
q$family <- "logistic"
q$normaliser <- "langevin"
taken <- take_chain_trace(q, "Logistic regression", num_warmup = 10000)
q <- taken$fit

saveRDS(q, "data/logistic_regression/fit_variational.rds")
saveRDS(taken$trace, "data/logistic_regression/chain_trace.rds")
