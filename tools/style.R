# Format all R code with styler (tidyverse style) and report lintr issues.
# Usage: Rscript tools/style.R [--check]
# With --check, fail instead of rewriting files when styling is needed.

library(styler)
library(lintr)

paths <- c("src", "experiments", "tools")
check_only <- "--check" %in% commandArgs(trailingOnly = TRUE)

for (path in paths) {
  # Skip the generated Rcpp wrapper in src/.rcpp_cache.
  style_dir(path, exclude_dirs = ".rcpp_cache", dry = if (check_only) "fail" else "off")
}

# Lint from the repository root so that .lintr is picked up.
lints <- lint_dir(".")
print(lints)
if (length(lints) > 0L) quit(status = 1L)
