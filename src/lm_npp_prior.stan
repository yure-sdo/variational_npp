// Power prior for the normal linear model, for bridge sampling of log c0(a0).
// With centred = 1 the sampled coefficients are beta itself; with centred = 0
// they are beta_raw, with beta = mean_beta + sigma * L * beta_raw. The centred
// form mixes better when the historical data dominate (large a0), the
// non-centred one when the prior does (small a0).
data {
  int<lower=0>          n0;
  int<lower=0>          p;
  vector[n0]            y0;
  matrix[n0,p]          X0;
  vector[p]             mean_beta;
  cov_matrix[p]         cov_beta;
  real<lower=0>         sigmasq_shape;
  real<lower=0>         sigmasq_scale;
  real<lower=0,upper=1> a0;
  int<lower=0,upper=1>  centred;
}
transformed data {
  matrix[p,p] L_cov_beta = cholesky_decompose(cov_beta);
}
parameters {
  vector[p] beta_free;
  real<lower=0> sigmasq;
}
transformed parameters {
  vector[p] beta = centred
    ? beta_free
    : mean_beta + sqrt(sigmasq) * (L_cov_beta * beta_free);
}
model {
  vector[n0] mu0 = X0 * beta;
  real sigma = sqrt(sigmasq);
  target += inv_gamma_lpdf(sigmasq | sigmasq_shape, sigmasq_scale);
  if (centred) {
    target += multi_normal_cholesky_lpdf(beta_free | mean_beta, sigma * L_cov_beta);
  } else {
    target += std_normal_lpdf(beta_free);
  }
  target += a0 * normal_lpdf(y0 | mu0, sigma);
}
