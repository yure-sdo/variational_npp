library(tidyverse)
library(survival)
library(hdbayes)
library(posterior)
library(arrow)

set.seed(0)

hist <- E1684
curr <- E1690

## replace 0 failure times with 0.50 days
hist <- hist %>% mutate(failtime = if_else(failtime == 0, 0.50/365.25, failtime)) # 1 subject w/ failtime = 0
curr <- curr %>% mutate(failtime = if_else(failtime == 0, 0.50/365.25, failtime)) # 10 subjects w/ failtime = 0

## Center and scale age
hist$cage <- as.numeric( scale(hist$age, center = T, scale = T) )
curr$cage <- as.numeric( scale(curr$age, center = T, scale = T) )

nbreaks <- 5
probs   <- 1:nbreaks / nbreaks
breaks  <- curr |> 
  filter(failcens == 1) |> 
  reframe(quant = quantile(failtime, probs = probs)) |> 
  unlist()

breaks <- as.numeric(breaks[-nbreaks])
round(breaks, 3)

split_fmla  <- Surv(failtime, failcens) ~ treatment + sex + cage + node_bin
hist_pseudo <- survival::survSplit(formula = split_fmla, data = hist, cut = breaks,
                                   episode = "interval", start = "start")
curr_pseudo <- survival::survSplit(formula = split_fmla, data = curr, cut = breaks,
                                   episode = "interval", start = "start")

breaks_labs <- paste("(", c(0, round(breaks, 2)), ", ", c(round(breaks, 2), "inf"), "]", sep="")
levels_interval <- factor(seq_len(nbreaks), labels = breaks_labs)
ninterval   <- length(unique(curr_pseudo$interval))

hist_pseudo <- hist_pseudo |>  
  mutate(exposure    = failtime - start,
         log_exposure = log(exposure),
         interval    = factor(interval, levels = seq_along(levels_interval), labels = breaks_labs))

curr_pseudo <- curr_pseudo |>  
  mutate(exposure    = failtime - start,
         log_exposure = log(exposure),
         interval    = factor(interval, levels = seq_along(levels_interval), labels = breaks_labs))

fit.curr <- glm(failcens ~ interval + treatment + sex + cage + node_bin + offset(log_exposure),
                data = curr_pseudo, family = poisson(link = "log"))

data.list   <- list(curr_pseudo, hist_pseudo)
offset.list <- list(curr_pseudo$log_exposure, hist_pseudo$log_exposure)
fmla   <- failcens ~ interval + treatment + sex + cage + node_bin
family <- poisson(link = "log")
pars   <- names(coefficients(fit.curr))
beta.sd <- c(5, 1, 1, 1, 1, 1, 1, 1, 1)

a0 <- seq(0, 1, length.out = 20)

logncfun <- function(a0, ...){
  hdbayes::glm.npp.lognc(
    formula = fmla, family = family, histdata = hist_pseudo, a0 = a0, 
    beta.sd = beta.sd, ...
  )
}

a0.lognc = lapply(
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
  formula = fmla,
  family = family,
  beta.sd = beta.sd,
  data.list = data.list,
  offset.list = offset.list,
  a0.lognc = a0.lognc$a0,
  lognc = matrix(a0.lognc$lognc, ncol = 1),
  iter_warmup = 10000,
  iter_sampling = 10000,
  chains = 4,
  parallel_chains = 4,
  refresh = 0,
)

fit.npp <- fit.npp |> 
  as.data.frame() |> 
  rename(eta = a0_hist_1)  |> 
  select(-lp__, -"logit_a0s[1]", -starts_with("."))

write_parquet(fit.npp, "data/poisson_regression/samples_approx_mcmc.parquet")
