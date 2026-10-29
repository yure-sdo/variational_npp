source("src/vnpp.R")
source("src/chain_trace.R")

set.seed(0)

hist_data <- read.csv("data/poisson_regression/E1684_pseudo.csv")
curr_data <- read.csv("data/poisson_regression/E1690_pseudo.csv")

interval_levels <- sort(unique(c(hist_data$interval, curr_data$interval)), method = "radix")

covariates <- c("treatment", "sex", "cage", "node_bin")

build_design <- function(data) {
  indicators <- vapply(
    interval_levels[-1],
    function(level) as.numeric(data$interval == level),
    numeric(nrow(data))
  )
  cbind(1, indicators, as.matrix(data[, covariates]))
}

X_hist <- build_design(hist_data)
X_curr <- build_design(curr_data)

model <- VNPP(X_curr, curr_data$failcens, X_hist, hist_data$failcens,
  family = "poisson", offset_curr = curr_data$log_exposure,
  offset_hist = hist_data$log_exposure, mu0 = rep(0, 9),
  V0 = diag(c(25, rep(1, 8))), prior_eta = c(1, 1)
)

start <- proc.time()[["elapsed"]]

# Several draws of eta per iteration: with one, the noisy early gradients drive
# eta to about 0.05, where its gradient vanishes. The chain's step size is
# bounded by stability at eta near 1 (about 0.005).
q <- model$fit(
  warmup_method = "sgd",
  num_iter = 20000, num_warmup = 20000, num_warmup_chain = 1000,
  delta = c(1e-3, 0.5), gamma = c(4e-3, 0), batch = c(4, 0), chain_steps = 20, trace = TRUE
)

q$time_seconds <- proc.time()[["elapsed"]] - start
cols <- c("(Intercept)", paste0("interval", interval_levels[-1]), covariates)
q$param_names <- c(cols, "logit_eta")
q$family <- "poisson"
q$normaliser <- "langevin"
taken <- take_chain_trace(q, "Poisson regression", num_warmup = 20000)
q <- taken$fit

saveRDS(q, "data/poisson_regression/fit_variational.rds")
saveRDS(taken$trace, "data/poisson_regression/chain_trace.rds")
