library(tidyverse)
library(arrow)
library(hdbayes)

all_data <- read_parquet("data/linear_regression/all_data.parquet")
results <- list()

for (d in seq(10, 100, by = 10)) {
  set.seed(0)
  
  x_vars <- paste0("x_", 0:(d - 1))
  hist_data <- all_data %>% filter(dim == d, dataset == "historical") %>% select(y, all_of(x_vars))
  curr_data <- all_data %>% filter(dim == d, dataset == "current") %>% select(y, all_of(x_vars))
  formula <- as.formula(paste("y ~", paste(x_vars, collapse = " + ")))

  time_exact <- system.time({
    fit.exact <- lm.npp(
      formula = formula, data.list = list(curr_data, hist_data),
      iter_warmup = 50000, iter_sampling = 250000,
      chains = 4, parallel_chains = 4, refresh = 0,
      show_messages = FALSE, show_exceptions = FALSE
    )
  })

  posterior <- fit.exact %>%
    as_tibble() %>%
    select(`(Intercept)`, all_of(x_vars), sigmasq)
  
  beta <- posterior[, c("(Intercept)", x_vars)]
  
  y_samples <- as.numeric(as.matrix(beta) %*% rep(1, d + 1)) +
    rnorm(nrow(beta), 0, sqrt(posterior$sigmasq))
  
  results[[length(results) + 1]] <- tibble(
    dim = d, time_seconds = unname(time_exact["elapsed"]),
    mean = list(colMeans(beta)), cov = list(cov(beta)),
    y_samples = list(y_samples)
  )
  
  rm(fit.exact, posterior, beta, y_samples)
  gc(verbose = FALSE)
}

write_parquet(bind_rows(results),
              "data/linear_regression/results_exact_mcmc_long.parquet")
