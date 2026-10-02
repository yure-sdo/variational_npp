# Number of parallel workers for scripts that fit many models at once.
# Set the environment variable VNPP_WORKERS to override the default, which
# leaves one core free and accounts for jobs that use several cores each
# (e.g. four parallel Stan chains). Results do not depend on this value.
n_workers <- function(per_job = 1L) {
  requested <- Sys.getenv("VNPP_WORKERS")
  if (nzchar(requested)) {
    workers <- as.integer(requested)
    if (is.na(workers) || workers < 1L) {
      stop("VNPP_WORKERS must be a positive integer")
    }
    return(workers)
  }
  max(1L, (future::availableCores() - 1L) %/% per_job)
}
