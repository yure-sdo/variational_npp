library(tidyverse)
library(patchwork)

source("experiments/logistic_regression/var_sel/model_prob_var.R")

df_bf <- df_mcmc %>%
  left_join(df_var, by = "model_id") %>%
  dplyr::select(model_id, post_model.x, post_model.y) %>%
  pivot_longer(
    cols = c(post_model.x, post_model.y),
    names_to = "type",
    values_to = "post_model"
  ) %>%
  group_by(type) %>%
  mutate(value = post_model / post_model[model_id == "M1"]) %>% 
  ungroup() %>%
  mutate(model_id = factor(model_id, levels = map_models$model_id))

df_bf$type <- recode(df_bf$type,
                     post_model.x = "Bridge Sampling",
                     post_model.y = "Variational Inference")
df_bf$type <- factor(df_bf$type, levels = c("Bridge Sampling", "Variational Inference"))

plot_bf <- ggplot(df_bf, aes(x = model_id, y = value, fill = type)) +
  geom_col(position = "dodge") +
  labs(x = "", y = "Bayes Factor") +
  scale_fill_manual(name = NULL,
                    values = c("Bridge Sampling" = "#66A8D0", "Variational Inference" = "#D08E66")) +
  theme_bw() +
  theme(legend.position = "none",
        legend.justification = c("right", "top"),
        legend.box.just = "right",
        legend.margin = margin(6, 6, 6, 6),
        legend.background = element_rect(fill = "white", color = "black"),
        panel.background = element_rect(fill = "white", color = NA),
        plot.background = element_rect(fill = "white", color = NA)
  ) +
  theme(text = element_text(size = 16),        # Base text size
        axis.title = element_text(size = 18),  # Axis titles
        axis.text = element_text(size = 16),   # Axis tick labels
        legend.title = element_text(size = 18),
        legend.text = element_text(size = 16)) +
  theme(axis.text.x = element_blank()) +
  scale_y_continuous(labels = scales::label_scientific(digits = 2))

df_post <- df_mcmc %>%
  left_join(df_var, by = "model_id") %>%
  dplyr::select(model_id, post_model.x, post_model.y) %>%
  pivot_longer(
    cols = c(post_model.x, post_model.y),
    names_to = "type",
    values_to = "value"
  ) %>%
  mutate(model_id = factor(model_id, levels = map_models$model_id)) 

df_post$type <- recode(df_post$type,
                       post_model.x = "Bridge Sampling",
                       post_model.y = "Variational Inference")
df_post$type <- factor(df_post$type, levels = c("Bridge Sampling", "Variational Inference"))


plot_post <- ggplot(df_post, aes(x = model_id, y = value, fill = type)) +
  geom_col(position = "dodge") + # side-by-side
  labs(x = "Model", y = "Posterior Probability", fill = "") +
  scale_fill_manual(name = NULL,
                    values = c("Bridge Sampling" = "#66A8D0", "Variational Inference" = "#D08E66")) +
  theme_bw() +
  theme(legend.position = c(.95, .95),
        legend.justification = c("right", "top"),
        legend.box.just = "right",
        legend.margin = margin(6, 6, 6, 6),
        legend.background = element_rect(fill = "white", color = "black"),
        panel.background = element_rect(fill = "white", color = NA),
        plot.background = element_rect(fill = "white", color = NA)
  ) +
  theme(text = element_text(size = 16),        # Base text size
        axis.title = element_text(size = 18),  # Axis titles
        axis.text = element_text(size = 16),   # Axis tick labels
        legend.title = element_text(size = 18),
        legend.text = element_text(size = 16))

# 5. Combine and Save Plot
plot <- plot_bf / plot_post
plot

ggsave("figures/logistic_regression_var_sel_model_prob.png", plot, width = 10, height = 8)