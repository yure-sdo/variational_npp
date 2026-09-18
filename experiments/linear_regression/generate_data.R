generate_linear_data <- function(dimensions = seq(10, 100, by = 10), seed = 0) {
  all_features <- paste0("x_", seq_len(max(dimensions)) - 1)
  datasets <- list()
  
  for (dimension in dimensions) {
    set.seed(seed)
    
    n <- 10 * dimension
    
    for (dataset in c("current", "historical")) {
      X <- matrix(rnorm(n * dimension), nrow = n, ncol = dimension)
      intercept <- if (dataset == "historical") 1 else 0
      y <- intercept + rowSums(X) + rnorm(n)
      predictors <- matrix(NA_real_, nrow = n, ncol = length(all_features),
                           dimnames = list(NULL, all_features))
      predictors[, seq_len(dimension)] <- X
      datasets[[length(datasets) + 1]] <- data.frame(
        y = y, predictors, dim = dimension, dataset = dataset, check.names = FALSE
      )
    }
  }
  
  result <- do.call(rbind, datasets)
  result[, c("y", head(all_features, min(dimensions)), "dim", "dataset",
             setdiff(all_features, head(all_features, min(dimensions))))]
}

output <- "data/linear_regression/all_data.parquet"
dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
arrow::write_parquet(generate_linear_data(), output)
message("Saved ", output)
