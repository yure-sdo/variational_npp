library(arrow)
library(matrixStats)

load("data/logistic_regression/var_sel/samples_mcmc.RData")
source("experiments/logistic_regression/var_sel/aux_functions.R")

samples_var_M1 <- read_feather("data/logistic_regression/var_sel/samples_variational_M1.feather")
samples_var_M2 <- read_feather("data/logistic_regression/var_sel/samples_variational_M2.feather")
samples_var_M3 <- read_feather("data/logistic_regression/var_sel/samples_variational_M3.feather")
samples_var_M4 <- read_feather("data/logistic_regression/var_sel/samples_variational_M4.feather")
samples_var_M5 <- read_feather("data/logistic_regression/var_sel/samples_variational_M5.feather")
samples_var_M6 <- read_feather("data/logistic_regression/var_sel/samples_variational_M6.feather")
samples_var_M7 <- read_feather("data/logistic_regression/var_sel/samples_variational_M7.feather")
samples_var_M8 <- read_feather("data/logistic_regression/var_sel/samples_variational_M8.feather")
samples_var_M9 <- read_feather("data/logistic_regression/var_sel/samples_variational_M9.feather")
samples_var_M10 <- read_feather("data/logistic_regression/var_sel/samples_variational_M10.feather")
samples_var_M11 <- read_feather("data/logistic_regression/var_sel/samples_variational_M11.feather")
samples_var_M12 <- read_feather("data/logistic_regression/var_sel/samples_variational_M12.feather")
samples_var_M13 <- read_feather("data/logistic_regression/var_sel/samples_variational_M13.feather")
samples_var_M14 <- read_feather("data/logistic_regression/var_sel/samples_variational_M14.feather")
samples_var_M15 <- read_feather("data/logistic_regression/var_sel/samples_variational_M15.feather")

post_par_var_M1 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M1.feather")
post_par_var_M2 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M2.feather")
post_par_var_M3 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M3.feather")
post_par_var_M4 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M4.feather")
post_par_var_M5 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M5.feather")
post_par_var_M6 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M6.feather")
post_par_var_M7 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M7.feather")
post_par_var_M8 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M8.feather")
post_par_var_M9 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M9.feather")
post_par_var_M10 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M10.feather")
post_par_var_M11 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M11.feather")
post_par_var_M12 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M12.feather")
post_par_var_M13 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M13.feather")
post_par_var_M14 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M14.feather")
post_par_var_M15 <- read_feather("data/logistic_regression/var_sel/post_par_variational_M15.feather")

p <- ncol(post_par_var_M3) - 1
exp(p/2 * log(2*pi) + 0.5 * log(det(as.matrix(post_par_var_M3[2:(p+1)]))))

arguments <- list(
  list(
    samples = samples_var_M1,
    post_par = post_par_var_M1
  ),
  list(
    samples = samples_var_M2,
    post_par = post_par_var_M2
  ),
  list(
    samples = samples_var_M3,
    post_par = post_par_var_M3
  ),
  list(
    samples = samples_var_M4,
    post_par = post_par_var_M4
  ),
  list(
    samples = samples_var_M5,
    post_par = post_par_var_M5
  ),
  list(
    samples = samples_var_M6,
    post_par = post_par_var_M6
  ),
  list(
    samples = samples_var_M7,
    post_par = post_par_var_M7
  ),
  list(
    samples = samples_var_M8,
    post_par = post_par_var_M8
  ),
  list(
    samples = samples_var_M9,
    post_par = post_par_var_M9
  ),
  list(
    samples = samples_var_M10,
    post_par = post_par_var_M10
  ),
  list(
    samples = samples_var_M11,
    post_par = post_par_var_M11
  ),
  list(
    samples = samples_var_M12,
    post_par = post_par_var_M12
  ),
  list(
    samples = samples_var_M13,
    post_par = post_par_var_M13
  ),
  list(
    samples = samples_var_M14,
    post_par = post_par_var_M14
  ),
  list(
    samples = samples_var_M15,
    post_par = post_par_var_M15
  )
)

fn <- function(arg) {
  logistic.logml.npp(
    post.samples = arg$samples,
    post.par = arg$post_par
  )
}


prior_models <- post_samples$df_post_ord$prior_model
logml_models <- lapply(arguments, fn)
logml_models <- unlist(data.frame(do.call(rbind, logml_models))$logml)

post_models <- exp(log(prior_models) + logml_models - logSumExp(log(prior_models) + logml_models))

df_post <- data.frame(model = post_samples$df_post_ord$model,
                      prior_model = prior_models,
                      ml = exp(logml_models),
                      post_model = post_models
)
df_post_ord <- df_post[order(df_post$post_model, decreasing = TRUE),]
rownames(df_post_ord) <- 1:nrow(df_post_ord)
df_post_ord
