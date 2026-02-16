library(arrow)
library(matrixStats)

load("data/logistic_regression/var_sel/samples_mcmc.RData")

elbo_models <- read_feather("data/logistic_regression/var_sel/elbo_models.feather")

prior_models <- exp(elbo_models$logc0 - logSumExp(elbo_models$logc0))
logml_models <- elbo_models$elbo
post_models <- exp(log(prior_models) + logml_models - logSumExp(log(prior_models) + logml_models))
df_post <- data.frame(model = post_samples$df_post_ord$model,
                      prior_model = prior_models,
                      ml = exp(logml_models),
                      post_model = post_models
)
df_post_ord <- df_post[order(df_post$post_model, decreasing = TRUE),]
rownames(df_post_ord) <- 1:nrow(df_post_ord)
df_post_ord
post_samples$df_post_ord
