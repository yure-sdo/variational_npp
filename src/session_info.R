output_file <- "logs/session_info.txt"
dir.create(dirname(output_file), recursive = TRUE, showWarnings = FALSE)

cmdstan_version <- tryCatch(
  cmdstanr::cmdstan_version(),
  error = function(e) "not found"
)

key_packages <- c(
  "Rcpp", "RcppArmadillo", "cmdstanr", "hdbayes", "bridgesampling",
  "posterior", "future", "furrr", "arrow", "tidyverse"
)
package_versions <- vapply(
  key_packages,
  function(package) as.character(utils::packageVersion(package)),
  character(1)
)

writeLines(
  c(
    paste("Date:", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
    paste("CmdStan:", cmdstan_version),
    paste("CPU cores:", parallel::detectCores()),
    "",
    "Key packages:",
    paste0("  ", key_packages, " ", package_versions),
    "",
    capture.output(sessionInfo())
  ),
  output_file
)
message("Wrote ", output_file)
