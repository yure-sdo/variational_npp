library(arrow)
source("src/vnpp.R")

input_file <- "data/linear_regression/sim_study/sim_data.parquet"
output_file <- "data/linear_regression/sim_study/fit_variational.rds"
data <- read_parquet(input_file)
replicates <- sort(unique(data$replicate))
feature_cols <- paste0("X", 1:49)
p <- length(feature_cols)

fit_one <- function(replicate_id) {
  historical <- data[data$replicate == replicate_id &
                        data$data_id %in% c("hist1", "hist2"), ]
  current <- data[data$replicate == replicate_id & data$data_id == "current", ]
  X_current <- cbind(1, as.matrix(current[, feature_cols]))
  X_historical <- cbind(1, as.matrix(historical[, feature_cols]))

  model <- VNPP(
    X_current, current$y, X_historical, historical$y,
    mu0 = rep(0, p + 1), V0 = 100 * diag(p + 1),
    a = 2.1, b = 1.1, prior_eta = c(1, 1),
    family = "linear", normalizer = "langevin"
  )

  set.seed(1000 + replicate_id)
  started <- proc.time()[["elapsed"]]
  q <- model$fit(
    warmup_method = "adam",
    num_iter = 20000,
    num_warmup = 80000,
    num_warmup_chain = 1000,
    delta = c(3e-5, 0.5),
    gamma = c(0.09 / p, 0),
    batch = c(4, 0)
  )

  q$replicate <- replicate_id
  q$time_seconds <- proc.time()[["elapsed"]] - started
  q$param_names <- c("(Intercept)", feature_cols, "log_sigma", "logit_eta")
  q$family <- "linear"
  q$normalizer <- "langevin"
  q
}

fits <- lapply(replicates, function(replicate_id) {
  message("Approximate VNPP replicate ", replicate_id)
  fit_one(replicate_id)
})
names(fits) <- as.character(replicates)
saveRDS(fits, output_file)
