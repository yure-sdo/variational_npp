library(arrow)
source("src/vnpp.R")
source("src/chain_trace.R")

df_all <- read_parquet("data/linear_regression/all_data.parquet")
results <- vector("list", 10)
# The Langevin chain is traced for these dimensions.
traced_dimensions <- c(10, 50, 100)
traces <- list()

for (dim in seq(10, 100, by = 10)) {
  set.seed(0)

  df_curr <- df_all[df_all$dim == dim & df_all$dataset == "current", ]
  df_hist <- df_all[df_all$dim == dim & df_all$dataset == "historical", ]
  feature_cols <- paste0("x_", 0:(dim - 1))
  X_curr <- cbind(1, as.matrix(df_curr[, feature_cols]))
  X_hist <- cbind(1, as.matrix(df_hist[, feature_cols]))

  model <- VNPP(X_curr, df_curr$y, X_hist, df_hist$y,
    mu0 = rep(0, dim + 1), V0 = 100 * diag(dim + 1),
    a = 2.1, b = 1.1, prior_eta = c(1, 1)
  )

  start <- proc.time()[["elapsed"]]

  q <- model$fit(
    warmup_method = "adam",
    num_iter = 20000,
    num_warmup = 80000,
    num_warmup_chain = 1000,
    delta = c(3e-5, 0.5),
    gamma = c(0.09 / dim, 0),
    batch = c(4, 0.0),
    trace = dim %in% traced_dimensions
  )

  q$dim <- dim
  q$time_seconds <- proc.time()[["elapsed"]] - start
  q$param_names <- c("(Intercept)", feature_cols, "log_sigma", "logit_eta")
  q$family <- "linear"
  q$normaliser <- "langevin"
  if (dim %in% traced_dimensions) {
    taken <- take_chain_trace(q, paste("p =", dim), num_warmup = 80000)
    q <- taken$fit
    traces[[length(traces) + 1]] <- taken$trace
  }

  results[[dim %/% 10]] <- q
}

names(results) <- as.character(seq(10, 100, by = 10))
saveRDS(results, "data/linear_regression/fit_variational.rds")
saveRDS(do.call(rbind, traces), "data/linear_regression/chain_trace.rds")
