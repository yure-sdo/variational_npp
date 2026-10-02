validate_variational_fit <- function(fit) {
  dimension <- length(fit$loc)
  if (dimension < 1L || length(fit$param_names) != dimension ||
    anyDuplicated(fit$param_names) || !is.matrix(fit$covariance_matrix) ||
    !identical(dim(fit$covariance_matrix), c(dimension, dimension)) ||
    any(!is.finite(fit$loc)) || any(!is.finite(fit$covariance_matrix)) ||
    !isSymmetric(fit$covariance_matrix)) {
    stop("Invalid variational fit")
  }
  chol(fit$covariance_matrix)
  invisible(fit)
}

vnpp_marginal <- function(fit, parameter) {
  name <- if (parameter == "eta") "logit_eta" else parameter
  index <- match(name, fit$param_names)
  if (is.na(index)) stop("Unknown variational parameter: ", parameter)
  c(mean = fit$loc[index], sd = sqrt(fit$covariance_matrix[index, index]))
}

vnpp_density <- function(x, fit, parameter,
                         transform = if (parameter == "eta") "logistic" else "identity") {
  marginal <- vnpp_marginal(fit, parameter)
  if (transform == "identity") {
    return(dnorm(x, marginal["mean"], marginal["sd"]))
  }
  result <- numeric(length(x))
  if (transform == "logistic") {
    inside <- x > 0 & x < 1
    latent <- qlogis(x[inside])
    log_jacobian <- -log(x[inside]) - log1p(-x[inside])
  } else if (transform %in% c("exp", "variance")) {
    inside <- x > 0
    multiplier <- if (transform == "variance") 2 else 1
    latent <- log(x[inside]) / multiplier
    log_jacobian <- -log(multiplier) - log(x[inside])
  } else {
    stop("Unknown density transformation")
  }
  result[inside] <- exp(dnorm(latent, marginal["mean"], marginal["sd"], log = TRUE) + log_jacobian)
  result
}

vnpp_bivariate_density <- function(grid, fit, parameters) {
  indices <- match(parameters, fit$param_names)
  if (length(indices) != 2L || anyNA(indices) || ncol(grid) != 2L) {
    stop("Bivariate density requires two named parameters and a two-column grid")
  }
  covariance <- fit$covariance_matrix[indices, indices, drop = FALSE]
  cholesky <- chol(covariance)
  centred <- sweep(as.matrix(grid), 2L, fit$loc[indices], "-")
  standardised <- backsolve(cholesky, t(centred), transpose = TRUE)
  exp(-log(2 * pi) - sum(log(diag(cholesky))) - colSums(standardised^2) / 2)
}
