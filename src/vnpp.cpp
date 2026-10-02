// VNPP for linear, logistic, and Poisson regression.
// [[Rcpp::depends(RcppArmadillo)]]
#define ARMA_DONT_USE_OPENMP
#include <RcppArmadillo.h>
#include <cmath>

using arma::mat;
using arma::vec;

namespace {

const double LOG_2PI = std::log(2.0 * arma::datum::pi);
const double MIN_VARIANCE = 1e-12;
const double MIN_PROBABILITY = 1e-9;

// These forms remain finite for very large positive or negative arguments.
double sigmoid(double value) {
  return value >= 0.0
    ? 1.0 / (1.0 + std::exp(-value))
    : std::exp(value) / (1.0 + std::exp(value));
}

double softplus(double value) {
  return std::max(value, 0.0) + std::log1p(std::exp(-std::abs(value)));
}

vec standard_normal_noise(unsigned size) {
  vec noise(size);
  for (unsigned index = 0; index < size; ++index) {
    noise[index] = R::rnorm(0.0, 1.0);
  }
  return noise;
}

// Linear models only need sufficient statistics. GLMs also need the design
// matrix to evaluate the nonlinear part of the likelihood at each observation.
struct RegressionData {
  std::string family;
  mat design, xtx;
  vec response, offset, xty;
  double yty = 0.0;
  double n_observations = 0.0;
  double response_offset_sum = 0.0;

  explicit RegressionData(const Rcpp::List& data) {
    if (data.containsElementNamed("xx")) {
      family = "linear";
      xtx = Rcpp::as<mat>(data["xx"]);
      xty = Rcpp::as<vec>(data["xy"]);
      yty = Rcpp::as<double>(data["yy"]);
      n_observations = Rcpp::as<double>(data["n"]);

      if (xtx.n_rows != xty.n_elem || xtx.n_cols != xty.n_elem ||
          xty.is_empty() || !xtx.is_finite() || !xty.is_finite() ||
          !std::isfinite(yty) || !(n_observations > 0)) {
        Rcpp::stop("Invalid linear sufficient statistics");
      }
    } else {
      family = Rcpp::as<std::string>(data["family"]);
      design = Rcpp::as<mat>(data["X"]);
      response = Rcpp::as<vec>(data["y"]);
      offset = Rcpp::as<vec>(data["offset"]);
      n_observations = response.n_elem;

      if ((family != "logistic" && family != "poisson") ||
          design.n_rows != response.n_elem || offset.n_elem != response.n_elem ||
          design.n_cols == 0 || n_observations == 0 || !design.is_finite() ||
          !response.is_finite() || !offset.is_finite()) {
        Rcpp::stop("Invalid GLM data");
      }
      xty = design.t() * response;
      response_offset_sum = arma::dot(offset, response);
    }
  }

  // Return the log likelihood and write its derivative with respect to theta.
  double log_likelihood(const vec& theta, vec& gradient) const {
    if (family == "linear") {
      return linear_log_likelihood(theta, gradient);
    }
    if (family == "poisson") {
      return poisson_log_likelihood(theta, gradient);
    }
    return logistic_log_likelihood(theta, gradient);
  }

private:
  double linear_log_likelihood(const vec& theta, vec& gradient) const {
    const unsigned n_coefficients = xty.n_elem;
    vec beta = theta.head(n_coefficients);
    vec residual_score = xty - xtx * beta;
    double log_sigma = theta[n_coefficients];
    double residual_sum_squares = yty - 2.0 * arma::dot(beta, xty)
      + arma::dot(beta, xtx * beta);
    double precision = std::exp(-2.0 * log_sigma);

    gradient.set_size(n_coefficients + 1);
    gradient.head(n_coefficients) = precision * residual_score;
    gradient[n_coefficients] = precision * residual_sum_squares - n_observations;

    return -0.5 * precision * residual_sum_squares - n_observations * log_sigma
      - 0.5 * n_observations * LOG_2PI;
  }

  double poisson_log_likelihood(const vec& theta, vec& gradient) const {
    vec predictor = design * theta + offset;
    vec rate = arma::exp(predictor);
    gradient = xty - design.t() * rate;
    return arma::dot(xty, theta) + response_offset_sum - arma::sum(rate);
  }

  double logistic_log_likelihood(const vec& theta, vec& gradient) const {
    vec predictor = design * theta + offset;
    vec residual(response.n_elem);
    double log_likelihood = 0.0;
    const double logit_limit = std::log((1.0 - MIN_PROBABILITY) / MIN_PROBABILITY);

    for (unsigned row = 0; row < response.n_elem; ++row) {
      // Preserve the probability clamp and its zero derivative outside bounds.
      double logit = std::max(-logit_limit, std::min(logit_limit, predictor[row]));
      double probability = sigmoid(logit);
      log_likelihood += response[row] * logit - std::max(logit, 0.0)
        - std::log1p(std::exp(-std::abs(logit)));
      residual[row] = std::abs(predictor[row]) <= logit_limit
        ? response[row] - probability : 0.0;
    }
    gradient = design.t() * residual;
    return log_likelihood;
  }
};

class VNPP {
public:
  RegressionData current, historical;
  vec prior_mean, particle, raw_params;
  mat prior_precision;
  double prior_shape, prior_rate, eta_shape1, eta_shape2, prior_log_determinant;
  bool use_exact_normaliser;
  unsigned n_coefficients, dim_theta, n_params;

  // Packed parameters, in order:
  //   mean_theta | lower triangle of L_theta, row by row | mean_alpha | log_sd_alpha
  // Diagonal entries in the packed Cholesky factor are stored on the log scale.
  unsigned alpha_mean_index, alpha_log_sd_index;

  VNPP(const Rcpp::List& current_data, const Rcpp::List& historical_data,
       const vec& mu0, const mat& V0, double a, double b,
       double eta_a, double eta_b, bool exact = false)
    : current(current_data), historical(historical_data), prior_mean(mu0),
      prior_shape(a), prior_rate(b), eta_shape1(eta_a), eta_shape2(eta_b),
      use_exact_normaliser(exact) {
    n_coefficients = mu0.n_elem;
    if (current.family != historical.family || current.xty.n_elem != n_coefficients ||
        historical.xty.n_elem != n_coefficients || V0.n_rows != n_coefficients ||
        V0.n_cols != n_coefficients || !mu0.is_finite() || !V0.is_finite() ||
        !V0.is_symmetric() || !(a > 0) || !(b > 0) || !(eta_a > 0) || !(eta_b > 0)) {
      Rcpp::stop("Invalid data or prior dimensions/parameters");
    }
    if (use_exact_normaliser && current.family != "linear") {
      Rcpp::stop("Exact normaliser requires linear regression");
    }

    dim_theta = n_coefficients + (current.family == "linear" ? 1 : 0);
    n_params = dim_theta + dim_theta * (dim_theta + 1) / 2 + 2;
    alpha_mean_index = n_params - 2;
    alpha_log_sd_index = n_params - 1;
    prior_precision = arma::inv_sympd(V0);
    double determinant_sign;
    arma::log_det(prior_log_determinant, determinant_sign, V0);
    raw_params.zeros(n_params);
    particle.zeros(dim_theta);

    if (use_exact_normaliser) {
      prepare_exact_normaliser(V0);
    }
  }

  void initialise_linear_mle() {
    vec beta;
    if (!arma::solve(beta, historical.xtx, historical.xty, arma::solve_opts::no_approx)) {
      Rcpp::stop("Historical design is rank deficient");
    }
    double residual_sum_squares = historical.yty - 2 * arma::dot(beta, historical.xty)
      + arma::as_scalar(beta.t() * historical.xtx * beta);
    if (!(residual_sum_squares > 0)) {
      Rcpp::stop("Historical residual variance must be positive");
    }
    raw_params.head(n_coefficients) = beta;
    raw_params[n_coefficients] = 0.5 * std::log(residual_sum_squares / historical.n_observations);
    particle = raw_params.head(dim_theta);
  }

  double log_c0(double eta, double& derivative) const {
    if (!use_exact_normaliser || !std::isfinite(eta) || eta < 0 || eta > 1) {
      Rcpp::stop("Exact linear normaliser requires eta in [0,1]");
    }
    vec posterior_precision = 1.0 + eta * gram_eigenvalues;
    vec posterior_mean = eta * rotated_hist_score / posterior_precision;
    double residual_sum_squares = hist_residual_at_prior_mean
      - 2 * arma::dot(posterior_mean, rotated_hist_score)
      + arma::dot(gram_eigenvalues, arma::square(posterior_mean));
    double posterior_shape = prior_shape + 0.5 * eta * historical.n_observations;
    double posterior_rate = prior_rate
      + 0.5 * (eta * residual_sum_squares + arma::dot(posterior_mean, posterior_mean));
    if (!(posterior_rate > 0) || !std::isfinite(posterior_rate)) {
      Rcpp::stop("Invalid normaliser scale");
    }

    // Envelope theorem: d b_eta / d eta = residual sum of squares / 2.
    derivative = -0.5 * historical.n_observations * LOG_2PI
      - 0.5 * arma::sum(gram_eigenvalues / posterior_precision)
      + 0.5 * historical.n_observations * (R::digamma(posterior_shape) - std::log(posterior_rate))
      - 0.5 * posterior_shape * residual_sum_squares / posterior_rate;

    return -0.5 * eta * historical.n_observations * LOG_2PI
      - 0.5 * arma::sum(arma::log1p(eta * gram_eigenvalues))
      + prior_shape * std::log(prior_rate) - posterior_shape * std::log(posterior_rate)
      + std::lgamma(posterior_shape) - std::lgamma(prior_shape);
  }

  double log_prior(const vec& theta, vec& gradient) const {
    if (current.family == "linear") {
      return normal_inverse_gamma_log_prior(theta, gradient);
    }
    return coefficient_log_prior(theta, gradient);
  }

  mat theta_cholesky(const vec& params) const {
    mat cholesky(dim_theta, dim_theta, arma::fill::zeros);
    unsigned index = dim_theta;
    for (unsigned row = 0; row < dim_theta; ++row) {
      for (unsigned column = 0; column <= row; ++column, ++index) {
        cholesky(row, column) = row == column ? std::exp(params[index]) : params[index];
      }
    }
    return cholesky;
  }

  // Advance the persistent chain targeting p(theta) L_hist(theta)^eta.
  // Its final log likelihood estimates d log(c0) / d eta.
  double advance_chain(double eta, double step_size, int num_steps = 1) {
    vec likelihood_gradient, prior_gradient;
    for (int iteration = 0; iteration < num_steps; ++iteration) {
      historical.log_likelihood(particle, likelihood_gradient);
      log_prior(particle, prior_gradient);
      particle += step_size * (eta * likelihood_gradient + prior_gradient)
        + std::sqrt(2.0 * step_size) * standard_normal_noise(dim_theta);
      if (!particle.is_finite()) {
        Rcpp::stop("Langevin chain became non-finite");
      }
      if (iteration % 1000 == 0) {
        Rcpp::checkUserInterrupt();
      }
    }
    double log_likelihood = historical.log_likelihood(particle, likelihood_gradient);
    if (!std::isfinite(log_likelihood)) {
      Rcpp::stop("Historical particle likelihood became non-finite");
    }
    return log_likelihood;
  }

  // One reparameterised sample. The chain estimate is held fixed.
  // Exact mode instead evaluates log(c0) and its derivative.
  double sample_elbo_gradient(const vec& params, const mat& cholesky,
                             const vec& noise, double normaliser_derivative,
                             vec& gradient) const {
    vec theta = params.head(dim_theta) + cholesky * noise.head(dim_theta);
    double alpha_sd = std::exp(params[alpha_log_sd_index]);
    double alpha = params[alpha_mean_index] + alpha_sd * noise[dim_theta];
    double eta = sigmoid(alpha);

    vec current_gradient, historical_gradient, prior_gradient;
    double current_log_likelihood = current.log_likelihood(theta, current_gradient);
    double historical_log_likelihood = historical.log_likelihood(theta, historical_gradient);
    double prior_log_density = log_prior(theta, prior_gradient);
    vec theta_gradient = current_gradient + eta * historical_gradient + prior_gradient;

    // In Langevin mode this is a surrogate with the right pathwise gradient,
    // not an estimate of the ELBO value. Exact mode uses the actual log(c0).
    double normaliser_term = eta * normaliser_derivative;
    if (use_exact_normaliser) {
      normaliser_term = log_c0(eta, normaliser_derivative);
    }
    double alpha_gradient = eta * (1.0 - eta)
      * (historical_log_likelihood - normaliser_derivative)
      + eta_shape1 * (1.0 - eta) - eta_shape2 * eta;

    gradient.zeros(n_params);
    gradient.head(dim_theta) = theta_gradient;
    unsigned index = dim_theta;
    for (unsigned row = 0; row < dim_theta; ++row) {
      for (unsigned column = 0; column <= row; ++column, ++index) {
        bool diagonal = row == column;
        double scale_derivative = diagonal ? cholesky(row, row) : 1.0;
        double entropy_derivative = diagonal ? 1.0 : 0.0;
        gradient[index] = theta_gradient[row] * noise[column] * scale_derivative
          + entropy_derivative;
      }
    }
    gradient[alpha_mean_index] = alpha_gradient;
    gradient[alpha_log_sd_index] = alpha_gradient * alpha_sd * noise[dim_theta] + 1.0;

    double entropy = 0.5 * (dim_theta + 1) * (1.0 + LOG_2PI)
      + arma::sum(arma::log(cholesky.diag())) + params[alpha_log_sd_index];
    return current_log_likelihood + eta * historical_log_likelihood - normaliser_term
      + prior_log_density - eta_shape1 * softplus(-alpha) - eta_shape2 * softplus(alpha)
      - R::lbeta(eta_shape1, eta_shape2) + entropy;
  }

  vec estimate_elbo_gradient(double chain_step_size, int batch_size) {
    mat cholesky = theta_cholesky(raw_params);
    vec gradient_sum(n_params, arma::fill::zeros);
    vec sample_gradient;
    for (int sample = 0; sample < batch_size; ++sample) {
      vec noise = standard_normal_noise(dim_theta + 1);
      double eta = sigmoid(raw_params[alpha_mean_index]
        + std::exp(raw_params[alpha_log_sd_index]) * noise[dim_theta]);
      double normaliser_derivative = use_exact_normaliser
        ? 0.0 : advance_chain(eta, chain_step_size);
      sample_elbo_gradient(raw_params, cholesky, noise, normaliser_derivative, sample_gradient);
      gradient_sum += sample_gradient;
    }
    gradient_sum /= batch_size;
    if (!gradient_sum.is_finite()) {
      Rcpp::stop("Variational gradient became non-finite");
    }
    return gradient_sum;
  }

  Rcpp::List distribution() const {
    mat joint_cholesky(dim_theta + 1, dim_theta + 1, arma::fill::zeros);
    joint_cholesky.submat(0, 0, dim_theta - 1, dim_theta - 1) = theta_cholesky(raw_params);
    joint_cholesky(dim_theta, dim_theta) = std::exp(raw_params[alpha_log_sd_index]);
    vec mean(dim_theta + 1);
    mean.head(dim_theta) = raw_params.head(dim_theta);
    mean[dim_theta] = raw_params[alpha_mean_index];
    mat covariance = joint_cholesky * joint_cholesky.t();
    return Rcpp::List::create(
      Rcpp::_["loc"] = mean,
      Rcpp::_["covariance_matrix"] = covariance,
      Rcpp::_["scale_tril"] = joint_cholesky,
      Rcpp::_["raw_params"] = raw_params,
      Rcpp::_["particle"] = particle
    );
  }

private:
  vec gram_eigenvalues, rotated_hist_score;
  double hist_residual_at_prior_mean = 0.0;

  void prepare_exact_normaliser(const mat& prior_covariance) {
    mat prior_cholesky = arma::chol(prior_covariance, "lower");
    mat eigenvectors;
    mat gram = prior_cholesky.t() * historical.xtx * prior_cholesky;
    if (!arma::eig_sym(gram_eigenvalues, eigenvectors, arma::symmatu(gram))) {
      Rcpp::stop("Normaliser eigendecomposition failed");
    }
    // X'X is positive semidefinite; discard negative roundoff at zero.
    gram_eigenvalues = arma::clamp(gram_eigenvalues, 0.0, arma::datum::inf);
    rotated_hist_score = eigenvectors.t() * prior_cholesky.t()
      * (historical.xty - historical.xtx * prior_mean);
    hist_residual_at_prior_mean = historical.yty - 2 * arma::dot(prior_mean, historical.xty)
      + arma::as_scalar(prior_mean.t() * historical.xtx * prior_mean);
  }

  // N(prior_mean, V0) density of the regression coefficients.
  double coefficient_log_prior(const vec& beta, vec& gradient) const {
    vec centred_beta = beta - prior_mean;
    gradient = -prior_precision * centred_beta;
    return -0.5 * (n_coefficients * LOG_2PI + prior_log_determinant
      - arma::dot(centred_beta, gradient));
  }

  // Density on (beta, log_sigma), including the variance Jacobian
  double normal_inverse_gamma_log_prior(const vec& theta, vec& gradient) const {
    double raw_variance = std::exp(2.0 * theta[n_coefficients]);
    double variance = std::max(raw_variance, MIN_VARIANCE);
    vec centred_beta = theta.head(n_coefficients) - prior_mean;
    vec prior_score = prior_precision * centred_beta;
    double mahalanobis = arma::dot(centred_beta, prior_score);

    gradient.set_size(dim_theta);
    gradient.head(n_coefficients) = -prior_score / variance;
    gradient[n_coefficients] = raw_variance >= MIN_VARIANCE
      ? -(2.0 * prior_shape + n_coefficients) + (2.0 * prior_rate + mahalanobis) / variance
      : 2.0;

    return prior_shape * std::log(prior_rate) - std::lgamma(prior_shape)
      - (prior_shape + 1.0 + 0.5 * n_coefficients) * std::log(variance)
      - (prior_rate + 0.5 * mahalanobis) / variance
      - 0.5 * (n_coefficients * LOG_2PI + prior_log_determinant)
      + std::log(2.0) + 2.0 * theta[n_coefficients];
  }
};

void validate_fit_settings(int num_iter, int num_warmup, int num_warmup_chain,
                           const vec& delta, const vec& gamma, const vec& batch) {
  if (num_iter < 1 || num_warmup < 0 || num_warmup_chain < 0) {
    Rcpp::stop("Invalid iteration counts");
  }
  if (delta.n_elem != 2 || gamma.n_elem != 2 || batch.n_elem != 2 ||
      !delta.is_finite() || !gamma.is_finite() || !batch.is_finite() ||
      delta[0] <= 0 || gamma[0] <= 0 || batch[0] < 1 || batch[0] != std::floor(batch[0]) ||
      delta[1] < 0 || gamma[1] < 0 || batch[1] < 0) {
    Rcpp::stop("Invalid delta, gamma, or batch schedule");
  }
}

void run_adam_warmup(VNPP& model, int num_warmup, double chain_step_size, int batch_size) {
  vec first_moment(model.n_params, arma::fill::zeros);
  vec second_moment(model.n_params, arma::fill::zeros);
  for (int iteration = 1; iteration <= num_warmup; ++iteration) {
    vec gradient = model.estimate_elbo_gradient(chain_step_size, batch_size);
    first_moment = 0.9 * first_moment + 0.1 * gradient;
    second_moment = 0.999 * second_moment + 0.001 * arma::square(gradient);
    model.raw_params += 1e-3 * (first_moment / (1.0 - std::pow(0.9, iteration)))
      / (arma::sqrt(second_moment / (1.0 - std::pow(0.999, iteration))) + 1e-8);
    if (iteration % 1000 == 0) {
      Rcpp::checkUserInterrupt();
    }
  }
}

void run_gradient_warmup(VNPP& model, int num_warmup, double chain_step_size, int batch_size) {
  // Descend on the negative ELBO: equivalently, ascend along its gradient.
  const double learning_rate = 1e-3;
  const double max_gradient_norm = 1000.0;
  for (int iteration = 1; iteration <= num_warmup; ++iteration) {
    vec gradient = model.estimate_elbo_gradient(chain_step_size, batch_size);
    gradient *= std::min(1.0, max_gradient_norm / (arma::norm(gradient, 2) + 1e-6));
    model.raw_params += learning_rate * gradient;
    if (iteration % 1000 == 0) {
      Rcpp::checkUserInterrupt();
    }
  }
}

void run_averaged_gradient_ascent(VNPP& model, int num_iter,
                                 const vec& delta, const vec& gamma, const vec& batch) {
  vec weighted_params(model.n_params, arma::fill::zeros);
  double sum_weights = 0.0;
  for (int iteration = 1; iteration <= num_iter; ++iteration) {
    double weight = delta[0] * std::pow(iteration, -delta[1]);
    double chain_step_size = gamma[0] * std::pow(iteration, -gamma[1]);
    double batch_size = std::ceil(batch[0] * std::pow(iteration, batch[1]));
    if (!std::isfinite(batch_size) || batch_size > 2147483647) {
      Rcpp::stop("Batch size overflow");
    }
    vec gradient = model.estimate_elbo_gradient(chain_step_size, static_cast<int>(batch_size));
    gradient *= std::min(1.0, 10.0 * model.dim_theta / (arma::norm(gradient, 2) + 1e-6));
    model.raw_params += weight * gradient;
    weighted_params += weight * model.raw_params;
    sum_weights += weight;
    if (iteration % 1000 == 0) {
      Rcpp::checkUserInterrupt();
    }
  }
  // Average the raw parameters, not the resulting covariance matrices.
  model.raw_params = weighted_params / sum_weights;
}

Rcpp::List fit_model(VNPP& model, int num_iter, int num_warmup,
                    int num_warmup_chain, const vec& delta, const vec& gamma,
                    const vec& batch, const std::string& warmup_method) {
  validate_fit_settings(num_iter, num_warmup, num_warmup_chain, delta, gamma, batch);
  if (warmup_method != "adam" && warmup_method != "sgd") {
    Rcpp::stop("warmup_method must be 'adam' or 'sgd'");
  }
  if (!model.use_exact_normaliser) {
    model.advance_chain(0.5, gamma[0], num_warmup_chain);
  }
  if (warmup_method == "adam") {
    run_adam_warmup(model, num_warmup, gamma[0], static_cast<int>(batch[0]));
  } else {
    run_gradient_warmup(model, num_warmup, gamma[0], static_cast<int>(batch[0]));
  }
  run_averaged_gradient_ascent(model, num_iter, delta, gamma, batch);
  if (!model.raw_params.is_finite()) {
    Rcpp::stop("Fit became non-finite");
  }
  return model.distribution();
}

} // namespace

// R entry points retain their argument names and result schema.

// [[Rcpp::export]]
Rcpp::List vnpp_lr_fit_cpp(Rcpp::List current, Rcpp::List historical,
    vec mu0, mat V0, double a, double b, double eta_a, double eta_b,
    int num_iter, int num_warmup, int num_warmup_chain,
    vec delta, vec gamma, vec batch, bool exact = false, std::string warmup_method = "adam") {
  VNPP model(current, historical, mu0, V0, a, b, eta_a, eta_b, exact);
  model.initialise_linear_mle();
  return fit_model(model, num_iter, num_warmup, num_warmup_chain, delta, gamma, batch, warmup_method);
}

// Deterministic derivative checks with fixed noise. Despite the legacy name,
// this entry point supports all families. Langevin mode returns a surrogate
// objective; exact mode returns the single-sample ELBO.
// [[Rcpp::export]]
Rcpp::List vnpp_lr_gradient_cpp(Rcpp::List current, Rcpp::List historical,
    vec mu0, mat V0, double a, double b, double eta_a, double eta_b,
    vec params, vec z, double correction, vec theta, bool exact = false) {
  VNPP model(current, historical, mu0, V0, a, b, eta_a, eta_b, exact);
  if (params.n_elem != model.n_params || z.n_elem != model.dim_theta + 1 ||
      theta.n_elem != model.dim_theta) {
    Rcpp::stop("Invalid parameter or noise dimensions");
  }
  vec gradient, current_gradient, historical_gradient, prior_gradient;
  double value = model.sample_elbo_gradient(
    params, model.theta_cholesky(params), z, correction, gradient
  );
  double current_log_likelihood = model.current.log_likelihood(theta, current_gradient);
  double historical_log_likelihood = model.historical.log_likelihood(theta, historical_gradient);
  double prior_log_density = model.log_prior(theta, prior_gradient);
  return Rcpp::List::create(
    Rcpp::_["value"] = value,
    Rcpp::_["gradient"] = gradient,
    Rcpp::_["loglik_curr"] = current_log_likelihood,
    Rcpp::_["grad_curr"] = current_gradient,
    Rcpp::_["loglik_hist"] = historical_log_likelihood,
    Rcpp::_["grad_hist"] = historical_gradient,
    Rcpp::_["log_prior"] = prior_log_density,
    Rcpp::_["grad_prior"] = prior_gradient
  );
}

// [[Rcpp::export]]
Rcpp::List vnpp_lr_log_c0_cpp(Rcpp::List historical, vec mu0, mat V0,
                             double a, double b, double eta) {
  VNPP model(historical, historical, mu0, V0, a, b, 1, 1, true);
  double derivative;
  double value = model.log_c0(eta, derivative);
  return Rcpp::List::create(Rcpp::_["value"] = value, Rcpp::_["derivative"] = derivative);
}

// [[Rcpp::export]]
Rcpp::List vnpp_glm_likelihood_cpp(Rcpp::List data, vec theta) {
  RegressionData regression_data(data);
  if (regression_data.family == "linear" || theta.n_elem != regression_data.xty.n_elem) {
    Rcpp::stop("Invalid GLM parameter dimensions");
  }
  vec gradient;
  double value = regression_data.log_likelihood(theta, gradient);
  return Rcpp::List::create(Rcpp::_["value"] = value, Rcpp::_["gradient"] = gradient);
}

// [[Rcpp::export]]
Rcpp::List vnpp_glm_fit_cpp(Rcpp::List current, Rcpp::List historical,
    vec mu0, mat V0, double eta_a, double eta_b, vec initial,
    int num_iter, int num_warmup, int num_warmup_chain,
    vec delta, vec gamma, vec batch, std::string warmup_method = "adam") {
  VNPP model(current, historical, mu0, V0, 2.1, 1.1, eta_a, eta_b);
  if (model.current.family == "linear" || initial.n_elem != model.dim_theta ||
      !initial.is_finite()) {
    Rcpp::stop("Invalid GLM initialisation");
  }
  model.raw_params.head(model.dim_theta) = initial;
  model.particle = initial;
  return fit_model(model, num_iter, num_warmup, num_warmup_chain, delta, gamma, batch, warmup_method);
}
