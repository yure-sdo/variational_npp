library(tidyverse)
library(arrow)
library(hdbayes)

all_data <- read_parquet("data/linear_regression/all_data.parquet")

iter_warm <- 10000
iter_samp <- 10000
out_file <- "data/linear_regression/results_exact_mcmc.parquet"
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
        chains = 4,
        parallel_chains = 4,
        refresh = 0,
        show_messages = FALSE,
        show_exceptions = FALSE
      )
    })
    
    results_exact[[length(results_exact)+1]] <- list(
        dim = d,
        time_seconds = time_exact["elapsed"],
        samples = fit.exact %>%
          as_tibble() %>%
          select(-starts_with("z")) %>%
          rename(eta = a0_hist_1) %>%
          mutate(logit_eta = qlogis(eta), log_sigma = 0.5 * log(sigmasq))
    )
}

results_exact_long <- lapply(results_exact, function(x) {
  x$samples <- x$samples %>%
    pivot_longer(
      cols = -c(.chain, .iteration, .draw),
      names_to = "parameter",
      values_to = "value"
    )
  x
})

results_tbl <- tibble(
  dim = map_dbl(results_exact_long, "dim"),
  time_seconds = map_dbl(results_exact_long, ~ .x$time_seconds[["elapsed"]]),
  samples = map(results_exact_long, "samples")
)

write_parquet(results_tbl, out_file)
