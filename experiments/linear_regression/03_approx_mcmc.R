library(arrow)
library(cmdstanr)
library(hdbayes)
library(mvtnorm)
library(invgamma)
library(bridgesampling)
library(tidyverse)

source("src/lm_npp_lognc.R")
source("src/lm_npp_approx.R")

all_data <- read_parquet("data/linear_regression/all_data.parquet")

mod_prior <- cmdstan_model("src/lm_npp_prior.stan")
mod_posterior <- cmdstan_model("src/lm_npp_approx.stan")

results_approx <- list()

set.seed(0)

for(d in seq(10, 100, by = 10)) {
  x_vars <- paste0("x_", 0:(d-1))
  
  histdata <- all_data %>%
    filter(dim == d, dataset == "historical") %>%
    select(y, all_of(x_vars))
  
  currdata <- all_data %>%
    filter(dim == d, dataset == "current") %>%
    select(y, all_of(x_vars))
  
  data.list <- list(currdata, histdata)
  rhs <- paste(x_vars, collapse = " + ")
  formula <- as.formula(paste("y ~", rhs))
  
  
  # draw posterior samples --------------------------------------------------
  
  a0 <- seq(0, 1, length.out = 20)
  
  logncfun <- function(a0, ...){
    lm.npp.lognc(
      mod = mod_prior, formula = formula, histdata = histdata, a0 = a0, ...
    )
  }
  
  time_approx <- system.time({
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
      iter_warmup = 5000,
      iter_sampling = 10000,
      chains = 4,
      parallel_chains = 4,
      refresh = 0,
      show_messages = FALSE,
      show_exceptions = FALSE
    )
  })
  
  posterior_approx <- as.data.frame(fit.approx)
  samples_approx <- posterior_approx[, c("(Intercept)", x_vars)]
  
  mean_approx <- colMeans(samples_approx)
  cov_approx <- cov(samples_approx)
  
  # sample from the predictive at (1,...,1) ---------------------------------
  
  cat("dim", d, ": ", time_approx["elapsed"])
  
  x_new <- rep(1, d+1)
  sigma_draws_approx <- sqrt(fit.approx$sigmasq)
  y_samples_approx <- as.numeric(as.matrix(samples_approx) %*% x_new) +
    rnorm(nrow(samples_approx), 0, sigma_draws_approx)
  
  results_approx[[length(results_approx)+1]] <- list(
    dim = d,
    time_seconds = time_approx["elapsed"],
    mean = mean_approx,
    cov = cov_approx,
    y_samples = y_samples_approx
  )
}

df_approx <- bind_rows(
  lapply(results_approx, function(x) {
    tibble(
      dim = x$dim,
      time_seconds = x$time_seconds,
      mean = list(x$mean),
      cov = list(x$cov),
      y_samples = list(x$y_samples)
    )
  })
)

write_parquet(df_approx, "data/linear_regression/results_approx_mcmc.parquet")
