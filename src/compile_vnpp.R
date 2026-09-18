dir.create("src/.rcpp_cache", recursive = TRUE, showWarnings = FALSE)
Rcpp::sourceCpp(
  "src/vnpp.cpp",
  cacheDir = "src/.rcpp_cache",
  rebuild = FALSE
)
message("VNPP Rcpp cache is ready.")
