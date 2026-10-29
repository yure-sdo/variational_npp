library(arrow)
library(hdbayes)
library(survival)
library(tidyverse)
source("src/mcmc_settings.R")

set.seed(0)

hist_data <- E1684
curr_data <- E1690

# Replace zero failure times with half a day (1 historical and 10 current subjects).
hist_data <- hist_data |>
  mutate(failtime = if_else(failtime == 0, 0.50 / 365.25, failtime))
curr_data <- curr_data |>
  mutate(failtime = if_else(failtime == 0, 0.50 / 365.25, failtime))

# Centre and scale age within each study.
hist_data$cage <- as.numeric(scale(hist_data$age))
curr_data$cage <- as.numeric(scale(curr_data$age))

# Interval breaks at the quintiles of the current-study event times.
n_breaks <- 5
probs <- 1:n_breaks / n_breaks
breaks <- curr_data |>
  filter(failcens == 1) |>
  reframe(quant = quantile(failtime, probs = probs)) |>
  unlist()
breaks <- as.numeric(breaks[-n_breaks])

split_formula <- Surv(failtime, failcens) ~ treatment + sex + cage + node_bin
hist_pseudo <- survSplit(
  formula = split_formula, data = hist_data, cut = breaks,
  episode = "interval", start = "start"
)
curr_pseudo <- survSplit(
  formula = split_formula, data = curr_data, cut = breaks,
  episode = "interval", start = "start"
)

interval_labels <- paste0("(", c(0, round(breaks, 2)), ", ", c(round(breaks, 2), "inf"), "]")

add_exposure <- function(pseudo) {
  pseudo |>
    mutate(
      exposure = failtime - start,
      log_exposure = log(exposure),
      interval = factor(interval, levels = seq_len(n_breaks), labels = interval_labels)
    )
}
hist_pseudo <- add_exposure(hist_pseudo)
curr_pseudo <- add_exposure(curr_pseudo)

formula <- failcens ~ interval + treatment + sex + cage + node_bin
family <- poisson(link = "log")
beta_sd <- c(5, 1, 1, 1, 1, 1, 1, 1, 1)

lognc_fun <- function(a0, ...) {
  # At a0 = 0 the power prior is the normalised initial prior.
  if (a0 == 0) {
    return(c(a0 = 0, lognc = 0, min_ess_bulk = NA, max_Rhat = NA))
  }
  glm.npp.lognc(
    formula = formula, family = family, histdata = hist_pseudo, a0 = a0,
    offset0 = hist_pseudo$log_exposure, beta.sd = beta_sd, ...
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
  data.list = list(curr_pseudo, hist_pseudo),
  offset.list = list(curr_pseudo$log_exposure, hist_pseudo$log_exposure),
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

write_parquet(samples, "data/poisson_regression/samples_approx_mcmc.parquet")
