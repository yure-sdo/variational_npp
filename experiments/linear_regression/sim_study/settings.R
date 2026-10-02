sim_data <- arrow::read_csv_arrow(
  "data/linear_regression/sim_study/sim_data_no_cong_varying_beta_p10_n0_ge_n.csv"
)
feature_cols <- paste0("X", 1:9)
replicates <- sort(unique(sim_data$replicate))

V0 <- 100 * diag(length(feature_cols) + 1)
sigmasq_shape <- 2.1
sigmasq_scale <- 1.1
prior_eta <- c(1, 1)

# True current-data parameters on the raw scale: beta[[2]] holds the intercept
# and the 9 slopes.
true_params <- new.env()
load("data/linear_regression/sim_study/true_params.RData", envir = true_params)
true_beta <- true_params$beta[[2]]
true_sigma <- true_params$sigma

# Current-data mean and standard deviation of the predictors of one replicate.
current_moments <- function(replicate_id) {
  rows <- sim_data[sim_data$replicate == replicate_id & sim_data$data_id == "current", ]
  X <- as.matrix(rows[, feature_cols])
  list(centre = colMeans(X), scale = apply(X, 2, sd))
}

# Current and historical data (hist1 and hist2) of one replicate, with
# predictors standardised by the current data's moments.
replicate_data <- function(replicate_id) {
  rows <- sim_data[sim_data$replicate == replicate_id, c("y", feature_cols, "data_id")]
  moments <- current_moments(replicate_id)
  standardise <- function(data) {
    X <- as.matrix(data[, feature_cols])
    data[, feature_cols] <- sweep(sweep(X, 2, moments$centre), 2, moments$scale, "/")
    data
  }
  list(
    current = standardise(rows[rows$data_id == "current", c("y", feature_cols)]),
    historical = standardise(rows[rows$data_id %in% c("hist1", "hist2"), c("y", feature_cols)])
  )
}

# True intercept, X1 slope and sigma on the standardised scale of one replicate:
# y = b0 + sum_j b_j x_j = (b0 + sum_j b_j m_j) + sum_j (b_j s_j) (x_j - m_j) / s_j.
true_values <- function(replicate_id) {
  moments <- current_moments(replicate_id)
  slopes <- true_beta[-1]
  c(
    intercept = true_beta[1] + sum(slopes * moments$centre),
    x1 = slopes[1] * moments$scale[[1]],
    sigma = true_sigma
  )
}
