library(furrr)
library(future)
source("src/vnpp.R")
source("src/workers.R")
source("src/chain_trace.R")
source("experiments/linear_regression/sim_study/settings.R")

set.seed(0)

plan(multisession, workers = n_workers())

# The Langevin chain is traced for the first three replicates.
traced_replicates <- replicates[1:3]

# Multisession workers do not inherit the compiled Rcpp module, and workers
# that load it at the same time can read the shared cache while another
# writes it, so loading is retried. The pause uses no random numbers.
source_vnpp <- function(attempts = 20L) {
  for (attempt in seq_len(attempts)) {
    loaded <- tryCatch(
      {
        source("src/vnpp.R")
        TRUE
      },
      error = function(e) FALSE
    )
    if (loaded) {
      return(invisible(NULL))
    }
    Sys.sleep(0.2 * attempt + (Sys.getpid() %% 10) / 10)
  }
  stop("Could not load src/vnpp.R")
}

fit_one <- function(replicate_id) {
  source_vnpp()

  data <- replicate_data(replicate_id)
  X_curr <- cbind(1, as.matrix(data$current[, feature_cols]))
  X_hist <- cbind(1, as.matrix(data$historical[, feature_cols]))

  model <- VNPP(X_curr, data$current$y, X_hist, data$historical$y,
    mu0 = rep(0, ncol(V0)), V0 = V0, a = sigmasq_shape, b = sigmasq_scale,
    prior_eta = prior_eta, family = "linear", normaliser = "langevin"
  )

  start <- proc.time()[["elapsed"]]

  q <- tryCatch(
    model$fit(
      warmup_method = "adam",
      num_iter = 100000,
      num_warmup = 80000,
      num_warmup_chain = 1000,
      delta = c(1e-2, 0.5),
      gamma = c(langevin_gamma, 0),
      batch = c(4, 0),
      chain_steps = 20,
      trace = replicate_id %in% traced_replicates
    ),
    error = function(e) list(error = conditionMessage(e))
  )
  if (!is.null(q$error)) {
    return(list(replicate = replicate_id, error = q$error))
  }

  q$replicate <- replicate_id
  q$time_seconds <- proc.time()[["elapsed"]] - start
  q$param_names <- c("(Intercept)", feature_cols, "log_sigma", "logit_eta")
  q$family <- "linear"
  q$normaliser <- "langevin"
  q
}

results <- future_map(replicates, fit_one, .options = furrr_options(seed = TRUE))
failed <- vapply(results, function(result) !is.null(result$error), logical(1))
fits <- results[!failed]
names(fits) <- vapply(fits, function(fit) as.character(fit$replicate), character(1))
traces <- list()
for (name in names(fits)) {
  if (is.null(fits[[name]]$chain_trace)) next
  taken <- take_chain_trace(fits[[name]], paste("Replicate", name), num_warmup = 80000)
  fits[[name]] <- taken$fit
  traces[[length(traces) + 1]] <- taken$trace
}
failures <- data.frame(
  replicate = vapply(results[failed], function(result) result$replicate, integer(1)),
  error = vapply(results[failed], function(result) result$error, character(1))
)
message(length(fits), " replicates fitted, ", nrow(failures), " failed")

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
saveRDS(fits, file.path(output_dir, "fit_variational.rds"))
saveRDS(do.call(rbind, traces), file.path(output_dir, "chain_trace.rds"))
write.csv(failures, file.path(output_dir, "failed_variational.csv"), row.names = FALSE)
