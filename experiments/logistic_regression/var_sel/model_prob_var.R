library(dplyr)
library(kableExtra)
library(knitr)

input_dir <- "data/logistic_regression/var_sel"
table_file <- "tables/logistic_regression/var_sel/logistic_regression_var_sel_model_prob.tex"

post_samples <- readRDS(file.path(input_dir, "samples_mcmc.rds"))
fits <- readRDS(file.path(input_dir, "fits_variational.rds"))

model_key <- function(covariates) paste(sort(trimws(covariates)), collapse = ", ")
fit_keys <- vapply(fits, function(fit) model_key(fit$covariates), character(1))
mcmc_keys <- vapply(strsplit(post_samples$df_post_ord$model, ","), model_key, character(1))
indices <- match(fit_keys, mcmc_keys)

normalise_log_weights <- function(x) {
  weights <- exp(x - max(x))
  weights / sum(weights)
}

log_prior <- vapply(fits, function(fit) fit$evidence$log_c0_at_one, numeric(1))
log_marginal <- vapply(fits, function(fit) fit$evidence$elbo, numeric(1))
map_models <- data.frame(
  model_id = names(fits),
  model = post_samples$df_post_ord$model[indices]
)

df_var <- data.frame(
  map_models,
  prior_model = normalise_log_weights(log_prior),
  ml = exp(log_marginal),
  post_model = normalise_log_weights(log_prior + log_marginal)
)
df_mcmc <- post_samples$df_post_ord[indices, ]
df_mcmc$model_id <- names(fits)

saveRDS(
  list(df_mcmc = df_mcmc, df_var = df_var, map_models = map_models),
  file.path(input_dir, "model_probs.rds")
)

tab <- df_mcmc |>
  select(model_id, model, post_mcmc = post_model) |>
  left_join(
    df_var |> select(model_id, post_var = post_model),
    by = "model_id"
  ) |>
  mutate(model_num = as.integer(sub("M", "", model_id))) |>
  arrange(model_num)

fmt_prob <- function(x) {
  ifelse(
    x < 1e-4,
    sprintf("$%.2f\\times 10^{%d}$", x / 10^floor(log10(x)), floor(log10(x))),
    sprintf("%.4f", x)
  )
}

format_rows <- function(rows) {
  tab |>
    slice(rows) |>
    transmute(
      Covariates = model,
      MCMC = fmt_prob(post_mcmc),
      VNPP = fmt_prob(post_var)
    )
}

left <- format_rows(1:8)
right <- bind_rows(
  format_rows(9:15),
  tibble(Covariates = "", MCMC = "", VNPP = "")
)

tab_tex <- bind_cols(left, right, .name_repair = "minimal")
names(tab_tex) <- c("Covariates", "MCMC", "VNPP", "Covariates", "MCMC", "VNPP")

latex <- kable(
  tab_tex,
  format = "latex",
  booktabs = TRUE,
  linesep = "",
  escape = FALSE,
  align = c("l", "c", "c", "l", "c", "c")
) |>
  column_spec(3, border_right = TRUE)

caption <- paste0(
  "\\textbf{Comparison between bridge sampling and variational approximation ",
  "for the posterior model probabilities.}"
)
dir.create(dirname(table_file), recursive = TRUE, showWarnings = FALSE)
writeLines(c(
  "\\begin{table}[H]",
  "\\centering",
  "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{",
  paste0(trimws(latex), "}"),
  paste0("\\caption{", caption, "}"),
  "\\label{tab:logistic_regression_var_sel_model_prob}",
  "\\end{table}"
), table_file)
print(latex)
