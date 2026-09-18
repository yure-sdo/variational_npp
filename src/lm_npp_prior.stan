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
}
transformed data {
  matrix[p,p] L_cov_beta = cholesky_decompose(cov_beta);
}
parameters {
  vector[p] beta_raw;
  real<lower=0> sigmasq;
}
transformed parameters {
  vector[p] beta = mean_beta + sqrt(sigmasq) * (L_cov_beta * beta_raw);
}
model {
  vector[n0] mu0 = X0 * beta;
  target += inv_gamma_lpdf(sigmasq | sigmasq_shape, sigmasq_scale);
  target += std_normal_lpdf(beta_raw);
  target += a0 * normal_lpdf(y0 | mu0, sqrt(sigmasq));
}