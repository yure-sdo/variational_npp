# Kernel density estimate of draws on [lower, upper], corrected for the
# boundaries by reflection: the draws are mirrored about each bound, so the
# kernel mass that a plain KDE loses past a bound is folded back inside. Used
# for the MCMC marginals of eta on [0, 1]. Returns the density at `at`, with
# the bandwidth `bw` of the unreflected draws.
boundary_kde <- function(x, at, bw = bw.nrd0(x), lower = 0, upper = 1) {
  estimate <- density(
    c(x, 2 * lower - x, 2 * upper - x),
    bw = bw, from = lower, to = upper, n = 4096
  )
  # density() divides by the 3n reflected draws; the estimate is for the n draws.
  values <- approx(estimate$x, 3 * estimate$y, xout = at, rule = 2)$y
  values[at < lower | at > upper] <- 0
  pmax(values, 0)
}
