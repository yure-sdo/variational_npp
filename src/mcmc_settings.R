# MCMC settings shared by every experiment.

# Warmup and sampling iterations per chain, for every Stan fit: exact MCMC,
# approximate MCMC, and the fits at each grid point.
mcmc_iter_warmup <- 1000
mcmc_iter_sampling <- 1000

# Sampling iterations per chain for the final exact- and approximate-MCMC fits
# of `linear`: with these, their average marginal W2 distance to the exact
# posterior is about that of VNPP (with 1,000 they are more accurate).
linear_mcmc_iter_sampling <- 500

# Values of a0 (eta) at which approximate MCMC estimates log c0: 0, 10
# geometrically spaced points from 1e-4 up to (but excluding) 0.1, the 9
# equally spaced points 0.1, 0.2, ..., 0.9, and 1. The geometric points make
# the grid denser at small a0, where log c0 bends most. At a0 = 0 the power
# prior is the normalised initial prior, so log c0 = 0 and needs no MCMC; the
# other 20 points are estimated by bridge sampling.
a0_grid <- c(0, 10^seq(-4, -1, length.out = 11)[-11], seq(0.1, 0.9, by = 0.1), 1)
