# Trace plots of VNPP's Langevin chain, from the chain_trace of model$fit(trace = TRUE).

source("src/plot_colours.R")
# Taken now, since some figure scripts later replace method_colours.
chain_trace_colours <- c("Langevin" = method_colours[["VNPP"]], "Exact" = method_colours[["Exact"]])

# Moves a fit's chain trace into a separate data frame, with the panel label and
# warmup length, so that the saved fit keeps its usual size.
# Returns list(fit, trace).
take_chain_trace <- function(fit, panel, num_warmup) {
  trace <- fit$chain_trace
  fit$chain_trace <- NULL
  trace$panel <- panel
  trace$num_warmup <- num_warmup
  list(fit = fit, trace = trace)
}

# The chain's estimate of d log(c0) / d eta (batch mean per iteration) along
# the fit, with its exact value when available (linear regression), one panel
# per value of `panel` in the order of `panels`, in `ncol` columns. About 400
# iterations per panel are shown, evenly spaced. The dotted line ends the
# optimiser warmup.
plot_chain_trace <- function(trace, panels = unique(trace$panel), ncol = 1) {
  trace <- do.call(rbind, lapply(split(trace, trace$panel), function(rows) {
    thin <- max(1, round(nrow(rows) / 400))
    rows[rows$iteration %% thin == 0, ]
  }))
  series <- data.frame(trace[c("panel", "iteration")], value = trace$estimate, method = "Langevin")
  if (any(!is.na(trace$exact))) {
    series <- rbind(series, data.frame(
      trace[c("panel", "iteration")],
      value = trace$exact, method = "Exact"
    ))
  }
  series$method <- factor(series$method, levels = c("Langevin", "Exact"))
  series$panel <- factor(series$panel, levels = panels)
  warmup <- unique(trace[c("panel", "num_warmup")])
  warmup$panel <- factor(warmup$panel, levels = panels)

  ggplot2::ggplot(series, ggplot2::aes(iteration, value, colour = method)) +
    ggplot2::geom_line(linewidth = 0.4) +
    ggplot2::geom_vline(
      data = warmup, ggplot2::aes(xintercept = num_warmup), linetype = "dotted"
    ) +
    ggplot2::facet_wrap(~panel, ncol = ncol, scales = "free_y") +
    ggplot2::scale_colour_manual(values = chain_trace_colours, name = NULL) +
    ggplot2::labs(x = "Iteration", y = expression(d ~ log ~ c[0](eta) / d ~ eta)) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(legend.position = "top", panel.grid.minor = ggplot2::element_blank())
}

# Saves the trace plot as <name>.pdf and <name>.png in output_dir: one column
# for up to five panels, otherwise three.
save_chain_trace <- function(trace, output_dir, name, panels = unique(trace$panel)) {
  ncol <- if (length(panels) <= 5) 1 else 3
  plot <- plot_chain_trace(trace, panels, ncol)
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  for (extension in c("pdf", "png")) {
    ggplot2::ggsave(file.path(output_dir, paste0(name, ".", extension)), plot,
      width = if (ncol == 1) 8 else 12, height = 1 + 2.2 * ceiling(length(panels) / ncol),
      dpi = 300
    )
  }
}
