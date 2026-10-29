# VNPP with different estimators of d log(c0) / d eta, all with the default
# variational family (full-rank q(theta), independent q(logit eta)) and the
# optimisation settings of settings.R. The Langevin fit is the Factorised
# (VNPP) fit of family_fits.R.
#
# Rscript normaliser_fits.R [configuration ...] refits only the named
# configurations (e.g. MALA) and replaces them in the saved results.
source("experiments/linear_regression/ablations/settings.R")
source("src/vnpp.R")

configurations <- list(
  "Langevin" = list(normaliser = "langevin"),
  "Exact" = list(normaliser = "exact"),
  "MALA" = list(normaliser = "mala"),
  "Laplace" = list(normaliser = "laplace")
)

output <- file.path(ablation_dir, "normaliser_fits.rds")
selected <- commandArgs(trailingOnly = TRUE)
if (length(selected) > 0) {
  unknown <- setdiff(selected, names(configurations))
  if (length(unknown) > 0) stop("Unknown configurations: ", paste(unknown, collapse = ", "))
  if (!file.exists(output)) stop("Run without arguments first to fit every configuration")
}

data <- load_ablation_data()
fitted <- if (length(selected) > 0) configurations[selected] else configurations
fits <- run_fits(fitted, data)
scores <- score_fits(fits, data)

if (length(selected) > 0) {
  previous <- readRDS(output)
  keep <- !previous$fits$configuration %in% selected
  fits <- rbind(previous$fits[keep, ], fits)
  scores <- rbind(previous$scores[keep, ], scores)
  order <- order(match(fits$configuration, names(configurations)), fits$seed)
  fits <- fits[order, ]
  scores <- scores[order, ]
}
print(scores, digits = 4)

dir.create(ablation_dir, recursive = TRUE, showWarnings = FALSE)
saveRDS(list(fits = fits, scores = scores), output)
