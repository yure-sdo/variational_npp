library(tidyverse)
library(hdbayes)
library(arrow)
library(posterior)

set.seed(0)

data(actg019)
data(actg036)

age_stats <- with(actg036, c('mean' = mean(age), 'sd' = sd(age)))
cd4_stats <- with(actg036, c('mean' = mean(cd4), 'sd' = sd(cd4)))
actg036$age <- ( actg036$age - age_stats['mean'] ) / age_stats['sd']
actg019$age <- ( actg019$age - age_stats['mean'] ) / age_stats['sd']
actg036$cd4 <- ( actg036$cd4 - cd4_stats['mean'] ) / cd4_stats['sd']
actg019$cd4 <- ( actg019$cd4 - cd4_stats['mean'] ) / cd4_stats['sd']

data.list <- list(actg036, actg019)
histdata <- data.list[[2]]

formula <- outcome ~ age + race + treatment + cd4
family <- binomial("logit")

a0 <- seq(0, 1, length.out = 20)

logncfun <- function(a0, ...){
  hdbayes::glm.npp.lognc(
    formula = formula, family = family, histdata = histdata, a0 = a0,
    beta.sd = c(5,1,1,1,1), ...
  )
}

a0.lognc <- lapply(
  X = a0,
  FUN = logncfun,
  iter_warmup = 2000,
  iter_sampling = 2000,
  chains = 4,
  parallel_chains = 4,
  refresh = 0,
  show_messages = FALSE,
  show_exceptions = FALSE
)

a0.lognc <- data.frame( do.call(rbind, a0.lognc) )

fit.npp <- glm.npp(
  formula = formula,
  family = family,
  beta.sd = c(5,1,1,1,1),
  data.list = data.list,
  a0.lognc = a0.lognc$a0,
  lognc = matrix(a0.lognc$lognc, ncol = 1),
  iter_warmup = 10000,
  iter_sampling = 10000,
  chains = 4,
  parallel_chains = 4,
  refresh = 0
)

fit.npp <- fit.npp |> 
  as.data.frame() |> 
  rename(eta = a0_hist_1)  |> 
  select(-lp__, -"logit_a0s[1]", -starts_with("."))

write_parquet(fit.npp, "data/logistic_regression/samples_approx_mcmc.parquet")
