library(tidyverse)
library(arrow)
library(hdbayes)

all_data <- read_parquet("data/linear_regression/all_data.parquet")

runs <- list(
  list(chains = 4, iter_warmup = 5000, iter_sampling = 10000, out_file = "data/linear_regression/results_exact_mcmc.parquet"),
  list(chains = 4, iter_warmup = 50000, iter_sampling = 250000, out_file = "data/linear_regression/results_exact_mcmc_long.parquet")
)

for(run in runs) {
  ch <- run$chains
  iter_warm <- run$iter_warmup
  iter_samp <- run$iter_sampling
  out_file <- run$out_file
  
  results_exact <- list()
  
  for(d in seq(10, 100, by = 10)) {
    set.seed(0)
    
    x_vars <- paste0("x_", 0:(d-1))
    
    hist_data <- all_data %>%
      filter(dim == d, dataset == "historical") %>%
      select(y, all_of(x_vars))
    
    curr_data <- all_data %>%
      filter(dim == d, dataset == "current") %>%
      select(y, all_of(x_vars))
    
    data.list <- list(curr_data, hist_data)
    
    rhs <- paste(x_vars, collapse = " + ")
    formula <- as.formula(paste("y ~", rhs))

    # draw posterior samples --------------------------------------------------
    
    time_exact <- system.time({
      fit.exact <- lm.npp(
        formula = formula,
        data.list = data.list,
        iter_warmup = iter_warm,
        iter_sampling = iter_samp,
        chains = ch,
        parallel_chains = ch,
        refresh = 0
      )
    })
    
    posterior_exact <- as.data.frame(fit.exact)
    samples_exact <- posterior_exact[, c("(Intercept)", x_vars)]
    
    mean_exact <- colMeans(samples_exact)
    cov_exact <- cov(samples_exact)
    
    # sample from the predictive at (1,...,1) ---------------------------------
    
    x_new <- rep(1, d+1)
    sigma_draws_exact <- sqrt(fit.exact$sigmasq)
    y_samples_exact <- as.numeric(as.matrix(samples_exact) %*% x_new) +
      rnorm(nrow(samples_exact), 0, sigma_draws_exact)
    
    results_exact[[length(results_exact)+1]] <- list(
      dim = d,
      time_seconds = time_exact["elapsed"],
      mean = mean_exact,
      cov = cov_exact,
      y_samples = y_samples_exact
    )
  }
  
  df_exact <- bind_rows(
    lapply(results_exact, function(x) {
      tibble(
        dim = x$dim,
        time_seconds = x$time_seconds,
        mean = list(x$mean),
        cov = list(x$cov),
        y_samples = list(x$y_samples)
      )
    })
  )
  
  write_parquet(df_exact, out_file)
}