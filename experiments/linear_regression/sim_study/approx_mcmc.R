library(arrow)
library(cmdstanr)
library(hdbayes)
library(mvtnorm)
library(invgamma)
library(bridgesampling)
library(tidyverse)
library(furrr)
library(future)

set.seed(0)

total_cores <- availableCores()
outer_workers <- max(1, floor((total_cores - 1) / 4))

message(sprintf("Running on %d outer workers, each spawning 4 Stan chains (%d total threads)", 
                outer_workers, outer_workers * 4))

plan(multisession, workers = outer_workers)

source("src/lm_npp_lognc.R")
source("src/lm_npp_approx.R")
mod_prior <- cmdstan_model("src/lm_npp_prior.stan")
mod_posterior <- cmdstan_model("src/lm_npp_approx.stan")

data <- read_parquet("data/linear_regression/sim_study/sim_data.parquet")

x_vars <- paste0("X", 1:49)
rhs <- paste(x_vars, collapse = " + ")
formula <- as.formula(paste("y ~", rhs))
a0 <- seq(0, 1, length.out = 20)

all_draws <- list()

all_draws_df <- future_map_dfr(1:200, function(rep) {
  
  histdata <- data %>%
    filter(data_id %in% c("hist1", "hist2"), replicate == rep) |>
    select(y, all_of(x_vars))
  
  currdata <- data %>%
    filter(data_id == "current", replicate == rep) |>
    select(y, all_of(x_vars))
  
  data.list <- list(currdata, histdata)
  
  logncfun <- function(a0, ...){
    lm.npp.lognc(
      mod = mod_prior, formula = formula, histdata = histdata, a0 = a0, ...
    )
  }
  
  a0.lognc <- lapply(
    X = a0,
    FUN = logncfun,
    iter_warmup = 1000,
    iter_sampling = 2000,
    chains = 4,
    parallel_chains = 4,
    refresh = 0,
    show_messages = FALSE,
    show_exceptions = FALSE
  )
  
  a0.lognc <- data.frame(do.call(rbind, a0.lognc))
  
  fit.approx <- lm.npp.approx(
    mod = mod_posterior,
    formula = formula,
    data.list = data.list,
    a0.lognc = a0.lognc$a0,
    lognc = matrix(a0.lognc$lognc, ncol = 1),
    iter_warmup = 1000,
    iter_sampling = 2000,
    chains = 4,
    parallel_chains = 4,
    refresh = 0,
    show_messages = FALSE,
    show_exceptions = FALSE
  )
  
  draws_mat <- as.matrix(fit.approx)[, c("(Intercept)", x_vars, "sigmasq")]
  
  as_tibble(draws_mat) |>
    mutate(
      replicate = rep,
      iteration = row_number()
    ) |>
    select(replicate, iteration, everything())
  
}, .options = furrr_options(seed = TRUE, globals = TRUE))

write_parquet(all_draws_df, "data/linear_regression/sim_study/mcmc_draws.parquet")
