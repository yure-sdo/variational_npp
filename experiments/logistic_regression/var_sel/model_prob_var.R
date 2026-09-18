library(dplyr)
library(knitr)
library(kableExtra)

load("data/logistic_regression/var_sel/samples_mcmc.RData")
fits <- readRDS("data/logistic_regression/var_sel/fits_variational.rds")

model_key <- function(covariates) paste(sort(trimws(covariates)), collapse = ", ")
fit_keys <- vapply(fits, function(fit) model_key(fit$covariates), character(1))
mcmc_keys <- vapply(strsplit(post_samples$df_post_ord$model, ","), model_key, character(1))
indices <- match(fit_keys, mcmc_keys)

normalize_log_weights <- function(x) {
  weights <- exp(x - max(x))
  weights / sum(weights)
}

log_prior <- vapply(fits, function(fit) fit$evidence$log_c0_at_one, numeric(1))
log_marginal <- vapply(fits, function(fit) fit$evidence$elbo, numeric(1))
map_models <- data.frame(model_id = names(fits), model = post_samples$df_post_ord$model[indices])

df_var <- data.frame(
  map_models, prior_model = normalize_log_weights(log_prior), ml = exp(log_marginal),
  post_model = normalize_log_weights(log_prior + log_marginal)
)
df_mcmc <- post_samples$df_post_ord[indices, ]
df_mcmc$model_id <- names(fits)

tab <- df_mcmc %>%
  select(
    model_id,
    model,
    post_mcmc = post_model
  ) %>%
  left_join(
    df_var %>%
      select(
        model_id,
        post_var = post_model
      ),
    by = "model_id"
  ) %>%
  mutate(
    model_num = as.integer(sub("M", "", model_id))
  ) %>%
  arrange(model_num)

# Formatting function
fmt_prob <- function(x) {
  ifelse(
    x < 1e-4,
    sprintf("$%.2f\\times 10^{%d}$",
            x / 10^floor(log10(x)),
            floor(log10(x))),
    sprintf("%.4f", x)
  )
}

left <- tab %>%
  slice(1:8) %>%
  transmute(
    Covariates = model,
    MCMC = fmt_prob(post_mcmc),
    VI = fmt_prob(post_var)
  )

right <- tab %>%
  slice(9:15) %>%
  transmute(
    Covariates = model,
    MCMC = fmt_prob(post_mcmc),
    VI = fmt_prob(post_var)
  )

right <- bind_rows(
  right,
  tibble(
    Covariates = "",
    MCMC = "",
    VI = ""
  )
)

tab_tex <- bind_cols(left, right)

names(tab_tex) <- c(
  "Covariates", "MCMC", "VNPP",
  "Covariates", "MCMC", "VNPP"
)

kable(
  tab_tex,
  format = "latex",
  booktabs = TRUE,
  linesep = "",
  escape = FALSE,
  align = c("l", "c", "c",
            "l", "c", "c"),
) %>%
  column_spec(3, border_right = TRUE) %>%
  kable_styling(
    latex_options = c("hold_position", "scale_down"),
  )
