library(arrow)
library(hdbayes)
library(tidyverse)
source("src/mcmc_settings.R")

set.seed(0)

data(actg019)
data(actg036)

# Standardise age and cd4 with the current-data moments.
age_stats <- with(actg036, c(mean = mean(age), sd = sd(age)))
cd4_stats <- with(actg036, c(mean = mean(cd4), sd = sd(cd4)))
actg036$age <- (actg036$age - age_stats["mean"]) / age_stats["sd"]
actg019$age <- (actg019$age - age_stats["mean"]) / age_stats["sd"]
actg036$cd4 <- (actg036$cd4 - cd4_stats["mean"]) / cd4_stats["sd"]
actg019$cd4 <- (actg019$cd4 - cd4_stats["mean"]) / cd4_stats["sd"]

data_list <- list(actg036, actg019)
hist_data <- data_list[[2]]

formula <- outcome ~ age + race + treatment + cd4
family <- binomial("logit")
beta_sd <- c(5, 1, 1, 1, 1)

lognc_fun <- function(a0, ...) {
  # At a0 = 0 the power prior is the normalised initial prior.
  if (a0 == 0) {
    return(c(a0 = 0, lognc = 0, min_ess_bulk = NA, max_Rhat = NA))
  }
  glm.npp.lognc(
    formula = formula, family = family, histdata = hist_data, a0 = a0,
    beta.sd = beta_sd, ...
  )
}

a0_lognc <- lapply(
  X = a0_grid,
  FUN = lognc_fun,
  iter_warmup = mcmc_iter_warmup,
  iter_sampling = mcmc_iter_sampling,
  chains = 4,
  parallel_chains = 4,
  refresh = 0,
  show_messages = FALSE,
  show_exceptions = FALSE
)

a0_lognc <- data.frame(do.call(rbind, a0_lognc))

fit_npp <- glm.npp(
  formula = formula,
  family = family,
  beta.sd = beta_sd,
  data.list = data_list,
  a0.lognc = a0_lognc$a0,
  lognc = matrix(a0_lognc$lognc, ncol = 1),
  iter_warmup = 10000,
  iter_sampling = 10000,
  chains = 4,
  parallel_chains = 4,
  refresh = 0
)

samples <- fit_npp |>
  as.data.frame() |>
  rename(eta = a0_hist_1) |>
  select(-lp__, -"logit_a0s[1]", -starts_with("."))

write_parquet(samples, "data/logistic_regression/samples_approx_mcmc.parquet")
