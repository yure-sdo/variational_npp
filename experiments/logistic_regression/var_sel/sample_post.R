#-------------------------------------------------------------------------------
# Generate posterior model probabilities and ATE estimates
#-------------------------------------------------------------------------------

# load libraries
library(hdbayes)
library(parallel)
library(matrixStats)
library(MCMCpack)

# load auxiliary functions
source("experiments/logistic_regression/var_sel/aux_functions.R")

# define data
current_data <- actg036
hist_data <- actg019

# normalize data
current_data$age <- (current_data$age - mean(current_data$age)) /
  (sd(current_data$age))
current_data$cd4 <- (current_data$cd4 - mean(current_data$cd4)) /
  (sd(current_data$cd4))
hist_data$age <- (hist_data$age - mean(hist_data$age)) /
  (sd(hist_data$age))
hist_data$cd4 <- (hist_data$cd4 - mean(hist_data$cd4)) /
  (sd(hist_data$cd4))

# set parameters
delta0 <- 1
lambda0 <- 1
a0_seq <- seq(0, 1, length.out = 21)
data <- list(current_data, hist_data)
family <- binomial(link = "logit")
c0 <- 10
d0 <- 10
iter_warmup <- 1000
iter_sampling <- 2500

# run complete model
post_samples <- samples_models(data = data,
                               outcome = "outcome",
                               family = family,
                               a0_seq = a0_seq,
                               c0 = c0,
                               d0 = d0,
                               delta0 = delta0,
                               lambda0 = lambda0,
                               iter_warmup = iter_warmup,
                               iter_sampling = iter_sampling,
                               num_cores = 14)

map_models <- post_samples$df_post_ord %>% 
  mutate(model_id = paste0("M", row_number())) %>%
  dplyr::select(model_id, model)

# save results
save(post_samples, file = "data/logistic_regression/var_sel/samples_mcmc.RData")
