// adapted from hdbayes package

functions {
  // find index of x, j, such that x0 is closest to x[j] without
  // going over. Uses binary search algorithm
  int findClosestIndex(real x0, vector x) {
    int K = rows(x);
    int i = 1;
    int j = K;
    int mid;
    // check corner cases
    if ( x0 < x[2] )
      return 1;
    if ( x0 == x[K] ) {
      return K;
    }
    // conduct binary search
    while ( i <= j ) {
      mid = (i + j) %/% 2;
      // if x0 < x[mid], index must lie in left half
      if ( x0 < x[mid] ) {
        // if x0 is larger than x[mid-1], return mid-1; else update j
        if ( mid > 2 &&  x0 > x[mid - 1] )
          return mid - 1;
        j = mid;
      }
      // otherwise, index must lie in right half
      else {
        // if x0 is less than x[mid + 1], return mid; else update i
        if ( mid < K && x0 < x[mid + 1] )
          return mid;
        i = mid + 1;
      }
    }
    reject("Error in finding midpoint");
    return(0); // never reached
  }
  
  real pp_lognc(real a0, vector a0vec, vector lognca0) {
    // find index of a0vec closest to a0
    int i = findClosestIndex(a0, a0vec);
    // if not exact match, use linear interpolation to get estimated lognc
    if ( a0 != a0vec[i] ) {
      real x1 = a0vec[i];
      real x2 = a0vec[i + 1];
      real y1 = lognca0[i];
      real y2 = lognca0[i + 1];
      return y1 + (y2 - y1) * (a0 - x1) / (x2 - x1);
    }
    return lognca0[i];
  }
  
  real logit_beta_lpdf(real x, real shape1, real shape2) {
    return
    -lbeta(shape1, shape2) - shape2 * x - (shape1 + shape2) * log1p_exp(-x);
  }
  
}
data {
  int<lower=0> p;
  int<lower=0> n;
  int<lower=0> n0;
  vector[n] y;
  matrix[n,p] X;
  vector[n0] y0;
  matrix[n0,p] X0;
  vector[p] mean_beta;
  cov_matrix[p] cov_beta;
  real sigmasq_shape;
  real<lower=0> sigmasq_scale;
  int<lower=0> s;
  vector<lower=0,upper=1>[s] a0_lognc;
  vector[s] lognc;
  real<lower=0> a0_shape1;
  real<lower=0> a0_shape2;
}
transformed data {
  matrix[p,p] L_cov_beta = cholesky_decompose(cov_beta);
}
parameters {
  vector[p] z; 
  real<lower=0> sigmasq;
  real logit_a0;
}
transformed parameters {
  real<lower=0,upper=1> a0 = inv_logit(logit_a0);
  vector[p] beta = mean_beta + (L_cov_beta * z) * sqrt(sigmasq);
}
model {
  vector[n]  mu  = X  * beta;
  vector[n0] mu0 = X0 * beta;
  
  // priors
  sigmasq ~ inv_gamma(sigmasq_shape, sigmasq_scale);
  logit_a0 ~ logit_beta(a0_shape1, a0_shape2);
  
  // Efficient standard normal prior on z (implied prior on beta is correct)
  z ~ std_normal(); 
  
  // Likelihoods
  target += normal_lpdf(y | mu, sqrt(sigmasq));
  
  // Weighted historical likelihood
  target += a0 * normal_lpdf(y0 | mu0, sqrt(sigmasq));
  
  // Normalizing constant correction
  target += -pp_lognc(a0, a0_lognc, lognc);
}
