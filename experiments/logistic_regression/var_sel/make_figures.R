library(patchwork)
library(tidyverse)
source("src/chain_trace.R")

model_probs <- readRDS("data/logistic_regression/var_sel/model_probs.rds")
model_levels <- model_probs$map_models$model_id
method_labels <- c(
  post_model.x = "Bridge Sampling",
  post_model.y = "VNPP"
)
method_fills <- c("Bridge Sampling" = "#66A8D0", "VNPP" = "#D08E66")

# Posterior model probabilities in long format, one row per model and method.
df_post <- model_probs$df_mcmc |>
  left_join(model_probs$df_var, by = "model_id") |>
  select(model_id, post_model.x, post_model.y) |>
  pivot_longer(
    cols = c(post_model.x, post_model.y),
    names_to = "type",
    values_to = "value"
  ) |>
  mutate(
    model_id = factor(model_id, levels = model_levels),
    type = factor(method_labels[type], levels = method_labels)
  )

# Bayes factors relative to the full model M1.
df_bf <- df_post |>
  group_by(type) |>
  mutate(value = value / value[model_id == "M1"]) |>
  ungroup()

bar_theme <- function(legend_position) {
  list(
    scale_fill_manual(name = NULL, values = method_fills),
    theme_bw(),
    theme(
      legend.position = legend_position,
      legend.justification = c("right", "top"),
      legend.box.just = "right",
      legend.margin = margin(6, 6, 6, 6),
      legend.background = element_rect(fill = "white", colour = "black"),
      panel.background = element_rect(fill = "white", colour = NA),
      plot.background = element_rect(fill = "white", colour = NA),
      text = element_text(size = 16),
      axis.title = element_text(size = 18),
      axis.text = element_text(size = 16),
      legend.title = element_text(size = 18),
      legend.text = element_text(size = 16)
    )
  )
}

plot_bf <- ggplot(df_bf, aes(x = model_id, y = value, fill = type)) +
  geom_col(position = "dodge") +
  labs(x = "", y = "Bayes Factor") +
  bar_theme("none") +
  theme(axis.text.x = element_blank()) +
  scale_y_continuous(labels = scales::label_scientific(digits = 2))

plot_post <- ggplot(df_post, aes(x = model_id, y = value, fill = type)) +
  geom_col(position = "dodge") +
  labs(x = "Model", y = "Posterior Probability", fill = "") +
  bar_theme(c(0.95, 0.95))

plot <- plot_bf / plot_post

output_dir <- "figures/logistic_regression/var_sel"
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
for (extension in c("png", "pdf")) {
  ggsave(
    file.path(output_dir, paste0("logistic_regression_var_sel_model_prob.", extension)),
    plot,
    width = 10, height = 8, dpi = 300
  )
}

# The Langevin chain's estimate of d log(c0) / d eta along the VNPP fit of
# each model.
save_chain_trace(
  readRDS("data/logistic_regression/var_sel/chain_trace.rds"),
  output_dir, "logistic_regression_var_sel_chain_trace"
)
