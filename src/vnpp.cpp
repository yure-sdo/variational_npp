// VNPP for linear, logistic, and Poisson regression.
// [[Rcpp::depends(RcppArmadillo)]]
#define ARMA_DONT_USE_OPENMP
#include <RcppArmadillo.h>
#include <cmath>
#include <vector>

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

  // Hessian of the log likelihood with respect to theta. Linear regression
  // uses (beta, log_sigma), as in linear_log_likelihood.
  mat log_likelihood_hessian(const vec& theta) const {
    if (family == "linear") {
      const unsigned n_coefficients = xty.n_elem;
      vec beta = theta.head(n_coefficients);
      vec residual_score = xty - xtx * beta;
      double precision = std::exp(-2.0 * theta[n_coefficients]);
      double residual_sum_squares = yty - 2.0 * arma::dot(beta, xty)
        + arma::dot(beta, xtx * beta);
      mat hessian(n_coefficients + 1, n_coefficients + 1);
      hessian.submat(0, 0, n_coefficients - 1, n_coefficients - 1) = -precision * xtx;
      hessian.submat(0, n_coefficients, n_coefficients - 1, n_coefficients) =
        -2.0 * precision * residual_score;
      hessian.submat(n_coefficients, 0, n_coefficients, n_coefficients - 1) =
        -2.0 * precision * residual_score.t();
      hessian(n_coefficients, n_coefficients) = -2.0 * precision * residual_sum_squares;
      return hessian;
    }
    vec predictor = design * theta + offset;
    vec weights(response.n_elem);
    if (family == "poisson") {
      weights = arma::exp(predictor);
    } else {
      const double logit_limit = std::log((1.0 - MIN_PROBABILITY) / MIN_PROBABILITY);
      for (unsigned row = 0; row < response.n_elem; ++row) {
        double probability = sigmoid(predictor[row]);
        weights[row] = std::abs(predictor[row]) <= logit_limit
          ? probability * (1.0 - probability) : 0.0;
      }
    }
    return -design.t() * (design.each_col() % weights);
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

// Estimators of d log(c0) / d eta = E_{power prior at eta}[log L(D0 | theta)].
enum class Normaliser { langevin, exact, mala, laplace };

Normaliser parse_normaliser(const std::string& name) {
  if (name == "langevin") return Normaliser::langevin;
  if (name == "exact") return Normaliser::exact;
  if (name == "mala") return Normaliser::mala;
  if (name == "laplace") return Normaliser::laplace;
  Rcpp::stop("normaliser must be 'langevin', 'exact', 'mala' or 'laplace'");
}

// Tuning of the MALA and Laplace estimators.
struct EstimatorSettings {
  // MALA step sizes are calibrated at each point of an eta grid by a search
  // over fresh chains started at zero, then interpolated in eta.
  int mala_grid_size = 101;
  int mala_search_iterations = 15;
  int mala_search_steps = 2000;
  double mala_initial_step = 1e-3;
  double mala_target_acceptance = 0.574;
  int laplace_grid_size = 101;
  // Chain transitions (ULA or MALA) per estimate of d log(c0) / d eta.
  int chain_steps = 1;
};

// Monotone piecewise cubic Hermite interpolation (Fritsch-Carlson, with the
// end derivatives of scipy.interpolate.PchipInterpolator), clamped to the
// range of the nodes.
class Pchip {
public:
  Pchip() {}
  Pchip(const vec& nodes, const vec& values) : x(nodes), y(values) {
    const unsigned n = x.n_elem;
    if (n < 2 || y.n_elem != n || arma::any(arma::diff(x) <= 0)) {
      Rcpp::stop("PCHIP needs at least two increasing nodes");
    }
    vec h = arma::diff(x), slope = arma::diff(y) / h;
    d.zeros(n);
    if (n == 2) {
      d.fill(slope[0]);
      return;
    }
    for (unsigned k = 1; k + 1 < n; ++k) {
      if (slope[k - 1] * slope[k] <= 0) continue;
      double w1 = 2 * h[k] + h[k - 1], w2 = h[k] + 2 * h[k - 1];
      d[k] = (w1 + w2) / (w1 / slope[k - 1] + w2 / slope[k]);
    }
    d[0] = edge(h[0], h[1], slope[0], slope[1]);
    d[n - 1] = edge(h[n - 2], h[n - 3], slope[n - 2], slope[n - 3]);
  }

  double operator()(double point) const {
    point = std::min(x[x.n_elem - 1], std::max(x[0], point));
    unsigned k = std::min<unsigned>(x.n_elem - 2,
      static_cast<unsigned>(std::upper_bound(x.begin(), x.end(), point) - x.begin()) - 1);
    double h = x[k + 1] - x[k], t = (point - x[k]) / h;
    double t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * y[k] + (t3 - 2 * t2 + t) * h * d[k]
      + (-2 * t3 + 3 * t2) * y[k + 1] + (t3 - t2) * h * d[k + 1];
  }

private:
  vec x, y, d;

  static double edge(double h0, double h1, double m0, double m1) {
    double derivative = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if ((derivative > 0) != (m0 > 0) || m0 == 0) return 0.0;
    if ((m0 > 0) != (m1 > 0) && std::abs(derivative) > 3 * std::abs(m0)) return 3 * m0;
    return derivative;
  }
};

class VNPP {
public:
  RegressionData current, historical;
  vec prior_mean, particle, raw_params;
  mat prior_precision;
  double prior_shape, prior_rate, eta_shape1, eta_shape2, prior_log_determinant;
  Normaliser normaliser;
  bool use_exact_normaliser, mean_field, joint;
  EstimatorSettings settings;
  unsigned n_coefficients, dim_theta, n_params;
  // When set, estimate_elbo_gradient records per iteration the batch means of
  // eta, of the estimate of d log(c0) / d eta and, for linear regression, of
  // its exact value (NA otherwise).
  bool record_trace = false;
  std::vector<double> trace_eta, trace_estimate, trace_exact;

  // Packed parameters, in order:
  //   mean_theta | lower triangle of L_theta, row by row | mean_alpha | log_sd_alpha
  //   [| alpha_cross]
  // Diagonal entries in the packed Cholesky factor are stored on the log scale.
  // Variational families: "independent" (full-rank q(theta) times q(alpha)),
  // "mean_field" (off-diagonal entries of L_theta fixed at zero) and "joint"
  // (full-rank q(theta, alpha); alpha_cross is the last row of the joint
  // Cholesky factor below its diagonal, so alpha = mean_alpha
  // + alpha_cross' z_theta + sd_alpha z_alpha).
  unsigned alpha_mean_index, alpha_log_sd_index, alpha_cross_index;

  // Estimator state: the last power-prior mode and its negative Hessian
  // (Laplace), the interpolated MALA step sizes and Laplace estimates, and
  // the MALA acceptance counters.
  vec laplace_mode, mala_eta_grid, mala_step_grid, laplace_eta_grid, laplace_grid_values;
  mat laplace_precision;
  Pchip mala_inverse_step, laplace_interpolant;
  double mala_accepted = 0.0, mala_proposed = 0.0;

  VNPP(const Rcpp::List& current_data, const Rcpp::List& historical_data,
       const vec& mu0, const mat& V0, double a, double b,
       double eta_a, double eta_b, const std::string& normaliser_name = "langevin",
       const std::string& variational_family = "independent",
       const EstimatorSettings& estimator_settings = EstimatorSettings())
    : current(current_data), historical(historical_data), prior_mean(mu0),
      prior_shape(a), prior_rate(b), eta_shape1(eta_a), eta_shape2(eta_b),
      normaliser(parse_normaliser(normaliser_name)),
      use_exact_normaliser(normaliser == Normaliser::exact),
      mean_field(variational_family == "mean_field"),
      joint(variational_family == "joint"), settings(estimator_settings) {
    if (variational_family != "independent" && !mean_field && !joint) {
      Rcpp::stop("variational_family must be 'independent', 'mean_field' or 'joint'");
    }
    if (settings.mala_grid_size < 2 ||
        settings.mala_search_iterations < 1 || settings.mala_search_steps < 1 ||
        !(settings.mala_initial_step > 0) || !(settings.mala_target_acceptance > 0) ||
        !(settings.mala_target_acceptance < 1) || settings.laplace_grid_size < 2 ||
        settings.chain_steps < 1) {
      Rcpp::stop("Invalid estimator settings");
    }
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
    alpha_mean_index = dim_theta + dim_theta * (dim_theta + 1) / 2;
    alpha_log_sd_index = alpha_mean_index + 1;
    alpha_cross_index = alpha_log_sd_index + 1;
    n_params = alpha_cross_index + (joint ? dim_theta : 0);
    prior_precision = arma::inv_sympd(V0);
    double determinant_sign;
    arma::log_det(prior_log_determinant, determinant_sign, V0);
    raw_params.zeros(n_params);
    particle.zeros(dim_theta);
    laplace_mode.zeros(dim_theta);

    if (current.family == "linear") {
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
    laplace_mode = particle;
  }

  double log_c0(double eta, double& derivative) const {
    if (current.family != "linear" || !std::isfinite(eta) || eta < 0 || eta > 1) {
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

  mat log_prior_hessian(const vec& theta) const {
    if (current.family != "linear") {
      return -prior_precision;
    }
    double variance = std::max(std::exp(2.0 * theta[n_coefficients]), MIN_VARIANCE);
    vec prior_score = prior_precision * (theta.head(n_coefficients) - prior_mean);
    double mahalanobis = arma::dot(theta.head(n_coefficients) - prior_mean, prior_score);
    mat hessian(dim_theta, dim_theta);
    hessian.submat(0, 0, n_coefficients - 1, n_coefficients - 1) = -prior_precision / variance;
    hessian.submat(0, n_coefficients, n_coefficients - 1, n_coefficients) =
      2.0 * prior_score / variance;
    hessian.submat(n_coefficients, 0, n_coefficients, n_coefficients - 1) =
      2.0 * prior_score.t() / variance;
    hessian(n_coefficients, n_coefficients) = -2.0 * (2.0 * prior_rate + mahalanobis) / variance;
    return hessian;
  }

  // Unnormalised log density of the power prior, eta log L(D0 | theta) + log pi0(theta).
  double power_log_density(const vec& theta, double eta, vec& gradient,
                           double& log_likelihood) const {
    vec likelihood_gradient, prior_gradient;
    log_likelihood = historical.log_likelihood(theta, likelihood_gradient);
    double value = eta * log_likelihood + log_prior(theta, prior_gradient);
    gradient = eta * likelihood_gradient + prior_gradient;
    return value;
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

  // One MALA step for the persistent chain, with step size h. Returns the
  // acceptance probability and leaves the chain's log likelihood in log_likelihood.
  double mala_transition(double eta, double step_size, double& log_likelihood) {
    vec gradient, proposal_gradient;
    double proposal_log_likelihood;
    double log_density = power_log_density(particle, eta, gradient, log_likelihood);
    vec proposal = particle + step_size * gradient
      + std::sqrt(2.0 * step_size) * standard_normal_noise(dim_theta);
    double proposal_log_density = power_log_density(
      proposal, eta, proposal_gradient, proposal_log_likelihood
    );
    double log_ratio = proposal_log_density - log_density
      - arma::accu(arma::square(particle - proposal - step_size * proposal_gradient))
        / (4.0 * step_size)
      + arma::accu(arma::square(proposal - particle - step_size * gradient))
        / (4.0 * step_size);
    if (!std::isfinite(log_ratio)) {
      return 0.0;
    }
    if (std::log(R::unif_rand()) < log_ratio) {
      particle = proposal;
      log_likelihood = proposal_log_likelihood;
    }
    return std::min(1.0, std::exp(log_ratio));
  }

  // Benchmark calibration of the MALA step size: at each eta of a uniform
  // grid on [0, 1], a search over fresh chains started at zero, raising the
  // step when the acceptance rate exceeds the target and bisecting otherwise.
  // 1 / step is then interpolated in eta.
  void calibrate_mala() {
    const unsigned n_grid = settings.mala_grid_size;
    const double lower_bound = 1e-8, upper_bound = 10.0;
    vec saved_particle = particle;
    mala_eta_grid = arma::linspace(0.0, 1.0, n_grid);
    mala_step_grid.set_size(n_grid);
    double log_likelihood;
    for (unsigned grid = 0; grid < n_grid; ++grid) {
      double eta = mala_eta_grid[grid], lower = lower_bound, upper = upper_bound;
      double step = settings.mala_initial_step;
      for (int search = 0; search < settings.mala_search_iterations; ++search) {
        particle.zeros(dim_theta);
        double accepted = 0.0;
        for (int transition = 0; transition < settings.mala_search_steps; ++transition) {
          vec before = particle;
          mala_transition(eta, step, log_likelihood);
          if (arma::any(particle != before)) accepted += 1.0;
        }
        double rate = accepted / settings.mala_search_steps;
        if (rate > settings.mala_target_acceptance) {
          lower = step;
          step = std::min(1.8 * step, 0.5 * (step + upper));
        } else {
          upper = step;
          step = 0.5 * (lower + step);
        }
        step = std::max(lower_bound, std::min(step, upper_bound));
      }
      mala_step_grid[grid] = step;
      Rcpp::checkUserInterrupt();
    }
    mala_inverse_step = Pchip(mala_eta_grid, 1.0 / mala_step_grid);
    particle = saved_particle;
  }

  double mala_step_size(double eta) const {
    return 1.0 / mala_inverse_step(eta);
  }

  // One MALA transition of the persistent chain, as advance_chain does for ULA.
  double mala_update(double eta) {
    double log_likelihood;
    mala_accepted += mala_transition(eta, mala_step_size(eta), log_likelihood);
    mala_proposed += 1.0;
    return log_likelihood;
  }

  // Damped Newton ascent to the power-prior mode, warm-started at the previous
  // mode, storing the mode and the negative Hessian there (plus a 1e-6 jitter).
  void find_power_mode(double eta) {
    vec theta = laplace_mode, gradient, candidate_gradient;
    double log_likelihood, candidate_log_likelihood;
    double value = power_log_density(theta, eta, gradient, log_likelihood);
    mat identity = arma::eye(dim_theta, dim_theta);
    for (int iteration = 0; iteration < 200; ++iteration) {
      mat precision = -(eta * historical.log_likelihood_hessian(theta)
        + log_prior_hessian(theta));
      mat cholesky;
      double damping = 0.0;
      while (!arma::chol(cholesky, arma::symmatu(precision) + damping * identity)) {
        damping = std::max(1e-8, 10.0 * damping);
      }
      vec direction = arma::solve(arma::trimatu(cholesky),
        arma::solve(arma::trimatl(cholesky.t()), gradient));
      double decrement = arma::dot(gradient, direction);
      if (decrement < 1e-12) break;

      double step = 1.0;
      vec candidate;
      double candidate_value = -arma::datum::inf;
      for (int halving = 0; halving < 40; ++halving, step *= 0.5) {
        candidate = theta + step * direction;
        candidate_value = power_log_density(candidate, eta, candidate_gradient,
          candidate_log_likelihood);
        if (std::isfinite(candidate_value) &&
            candidate_value >= value + 1e-4 * step * decrement) break;
      }
      if (!(candidate_value > value)) break;
      theta = candidate;
      value = candidate_value;
      gradient = candidate_gradient;
    }
    laplace_mode = theta;
    laplace_precision = arma::symmatu(-(eta * historical.log_likelihood_hessian(theta)
      + log_prior_hessian(theta))) + 1e-6 * identity;
  }

  // E[log L] under the Laplace approximation at eta, to second order:
  // log L(mode) + tr(H^{-1} Hess log L(mode)) / 2.
  double laplace_value(double eta) {
    find_power_mode(eta);
    vec gradient;
    mat covariance;
    if (!arma::inv_sympd(covariance, laplace_precision)) {
      Rcpp::stop("Laplace approximation has a non-positive-definite Hessian");
    }
    return historical.log_likelihood(laplace_mode, gradient)
      + 0.5 * arma::trace(covariance * historical.log_likelihood_hessian(laplace_mode));
  }

  // Laplace estimates on a uniform eta grid, each mode warm-started at the
  // previous one, interpolated in eta.
  void prepare_laplace_grid() {
    laplace_eta_grid = arma::linspace(0.0, 1.0, settings.laplace_grid_size);
    laplace_grid_values.set_size(laplace_eta_grid.n_elem);
    for (unsigned grid = 0; grid < laplace_eta_grid.n_elem; ++grid) {
      laplace_grid_values[grid] = laplace_value(laplace_eta_grid[grid]);
    }
    laplace_interpolant = Pchip(laplace_eta_grid, laplace_grid_values);
  }

  // Run once before fitting: MALA step-size calibration or the Laplace grid.
  void prepare_estimator() {
    if (normaliser == Normaliser::mala) calibrate_mala();
    if (normaliser == Normaliser::laplace) prepare_laplace_grid();
  }

  // The estimate of d log(c0) / d eta used for one ELBO gradient sample.
  double estimate_normaliser_derivative(double eta, double chain_step_size) {
    switch (normaliser) {
      case Normaliser::langevin:
        return advance_chain(eta, chain_step_size, settings.chain_steps);
      case Normaliser::mala: {
        double log_likelihood = 0.0;
        for (int step = 0; step < settings.chain_steps; ++step) {
          log_likelihood = mala_update(eta);
        }
        return log_likelihood;
      }
      case Normaliser::laplace: return laplace_interpolant(eta);
      case Normaliser::exact: return 0.0;
    }
    return 0.0;
  }

  // One reparameterised sample. The chain estimate is held fixed.
  // Exact mode instead evaluates log(c0) and its derivative.
  double sample_elbo_gradient(const vec& params, const mat& cholesky,
                             const vec& noise, double normaliser_derivative,
                             vec& gradient) const {
    vec theta = params.head(dim_theta) + cholesky * noise.head(dim_theta);
    double alpha_sd = std::exp(params[alpha_log_sd_index]);
    double alpha = alpha_draw(params, noise);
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
        if (mean_field && !diagonal) continue;
        double scale_derivative = diagonal ? cholesky(row, row) : 1.0;
        double entropy_derivative = diagonal ? 1.0 : 0.0;
        gradient[index] = theta_gradient[row] * noise[column] * scale_derivative
          + entropy_derivative;
      }
    }
    gradient[alpha_mean_index] = alpha_gradient;
    gradient[alpha_log_sd_index] = alpha_gradient * alpha_sd * noise[dim_theta] + 1.0;
    if (joint) {
      gradient.subvec(alpha_cross_index, n_params - 1) = alpha_gradient * noise.head(dim_theta);
    }

    double entropy = 0.5 * (dim_theta + 1) * (1.0 + LOG_2PI)
      + arma::sum(arma::log(cholesky.diag())) + params[alpha_log_sd_index];
    return current_log_likelihood + eta * historical_log_likelihood - normaliser_term
      + prior_log_density - eta_shape1 * softplus(-alpha) - eta_shape2 * softplus(alpha)
      - R::lbeta(eta_shape1, eta_shape2) + entropy;
  }

  // alpha for standard normal noise (z_theta, z_alpha).
  double alpha_draw(const vec& params, const vec& noise) const {
    double alpha = params[alpha_mean_index]
      + std::exp(params[alpha_log_sd_index]) * noise[dim_theta];
    if (joint) {
      alpha += arma::dot(params.subvec(alpha_cross_index, n_params - 1),
        noise.head(dim_theta));
    }
    return alpha;
  }

  vec estimate_elbo_gradient(double chain_step_size, int batch_size) {
    mat cholesky = theta_cholesky(raw_params);
    vec gradient_sum(n_params, arma::fill::zeros);
    vec sample_gradient;
    double eta_sum = 0.0, estimate_sum = 0.0, exact_sum = 0.0;
    const bool linear = current.family == "linear";
    for (int sample = 0; sample < batch_size; ++sample) {
      vec noise = standard_normal_noise(dim_theta + 1);
      double eta = sigmoid(alpha_draw(raw_params, noise));
      double normaliser_derivative = estimate_normaliser_derivative(eta, chain_step_size);
      if (record_trace) {
        eta_sum += eta;
        estimate_sum += normaliser_derivative;
        if (linear) {
          double exact_derivative;
          log_c0(eta, exact_derivative);
          exact_sum += exact_derivative;
        }
      }
      sample_elbo_gradient(raw_params, cholesky, noise, normaliser_derivative, sample_gradient);
      gradient_sum += sample_gradient;
    }
    gradient_sum /= batch_size;
    if (record_trace) {
      trace_eta.push_back(eta_sum / batch_size);
      trace_estimate.push_back(estimate_sum / batch_size);
      trace_exact.push_back(linear ? exact_sum / batch_size : NA_REAL);
    }
    if (!gradient_sum.is_finite()) {
      Rcpp::stop("Variational gradient became non-finite");
    }
    return gradient_sum;
  }

  Rcpp::List distribution() const {
    mat joint_cholesky(dim_theta + 1, dim_theta + 1, arma::fill::zeros);
    joint_cholesky.submat(0, 0, dim_theta - 1, dim_theta - 1) = theta_cholesky(raw_params);
    joint_cholesky(dim_theta, dim_theta) = std::exp(raw_params[alpha_log_sd_index]);
    if (joint) {
      joint_cholesky.submat(dim_theta, 0, dim_theta, dim_theta - 1) =
        raw_params.subvec(alpha_cross_index, n_params - 1).t();
    }
    vec mean(dim_theta + 1);
    mean.head(dim_theta) = raw_params.head(dim_theta);
    mean[dim_theta] = raw_params[alpha_mean_index];
    mat covariance = joint_cholesky * joint_cholesky.t();
    Rcpp::List result = Rcpp::List::create(
      Rcpp::_["loc"] = mean,
      Rcpp::_["covariance_matrix"] = covariance,
      Rcpp::_["scale_tril"] = joint_cholesky,
      Rcpp::_["raw_params"] = raw_params,
      Rcpp::_["particle"] = particle,
      Rcpp::_["diagnostics"] = Rcpp::List::create(
        Rcpp::_["mala_acceptance"] = mala_proposed > 0
          ? mala_accepted / mala_proposed : NA_REAL,
        Rcpp::_["mala_eta_grid"] = mala_eta_grid,
        Rcpp::_["mala_step_grid"] = mala_step_grid,
        Rcpp::_["laplace_eta_grid"] = laplace_eta_grid,
        Rcpp::_["laplace_grid_values"] = laplace_grid_values
      )
    );
    if (record_trace) {
      // One row per optimiser iteration, warmup first.
      Rcpp::IntegerVector iteration = Rcpp::seq_len(trace_eta.size());
      result.push_back(Rcpp::DataFrame::create(
        Rcpp::_["iteration"] = iteration, Rcpp::_["eta"] = trace_eta,
        Rcpp::_["estimate"] = trace_estimate, Rcpp::_["exact"] = trace_exact
      ), "chain_trace");
    }
    return result;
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
  if (num_iter < 0 || num_warmup < 0 || num_warmup_chain < 0) {
    Rcpp::stop("Invalid iteration counts");
  }
  if (delta.n_elem != 2 || gamma.n_elem != 2 || batch.n_elem != 2 ||
      !delta.is_finite() || !gamma.is_finite() || !batch.is_finite() ||
      delta[0] <= 0 || gamma[0] <= 0 || batch[0] < 1 || batch[0] != std::floor(batch[0]) ||
      delta[1] < 0 || gamma[1] < 0 || batch[1] < 0) {
    Rcpp::stop("Invalid delta, gamma, or batch schedule");
  }
}

void run_adam_warmup(VNPP& model, int num_warmup, double chain_step_size, int batch_size,
                     double learning_rate) {
  vec first_moment(model.n_params, arma::fill::zeros);
  vec second_moment(model.n_params, arma::fill::zeros);
  for (int iteration = 1; iteration <= num_warmup; ++iteration) {
    vec gradient = model.estimate_elbo_gradient(chain_step_size, batch_size);
    first_moment = 0.9 * first_moment + 0.1 * gradient;
    second_moment = 0.999 * second_moment + 0.001 * arma::square(gradient);
    model.raw_params += learning_rate * (first_moment / (1.0 - std::pow(0.9, iteration)))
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

// The chains are burnt in at warmup_eta, or, if it is NaN, at an eta drawn
// from the initial q. num_iter = 0 skips the averaged gradient ascent, so
// the fit is the warmup optimiser alone.
Rcpp::List fit_model(VNPP& model, int num_iter, int num_warmup,
                    int num_warmup_chain, const vec& delta, const vec& gamma,
                    const vec& batch, const std::string& warmup_method,
                    double warmup_eta = 0.5, double learning_rate = 1e-3,
                    bool trace = false) {
  validate_fit_settings(num_iter, num_warmup, num_warmup_chain, delta, gamma, batch);
  if (warmup_method != "adam" && warmup_method != "sgd") {
    Rcpp::stop("warmup_method must be 'adam' or 'sgd'");
  }
  if (trace && model.use_exact_normaliser) {
    Rcpp::stop("Tracing needs an estimated normaliser");
  }
  model.record_trace = trace;
  model.prepare_estimator();
  if (std::isnan(warmup_eta)) {
    warmup_eta = sigmoid(model.alpha_draw(model.raw_params,
      standard_normal_noise(model.dim_theta + 1)));
  }
  if (model.normaliser == Normaliser::langevin) {
    model.advance_chain(warmup_eta, gamma[0], num_warmup_chain);
  } else if (model.normaliser == Normaliser::mala) {
    for (int step = 0; step < num_warmup_chain; ++step) {
      model.mala_update(warmup_eta);
    }
    model.mala_accepted = model.mala_proposed = 0.0;
  }
  if (warmup_method == "adam") {
    run_adam_warmup(model, num_warmup, gamma[0], static_cast<int>(batch[0]), learning_rate);
  } else {
    run_gradient_warmup(model, num_warmup, gamma[0], static_cast<int>(batch[0]));
  }
  if (num_iter > 0) {
    run_averaged_gradient_ascent(model, num_iter, delta, gamma, batch);
  }
  if (!model.raw_params.is_finite()) {
    Rcpp::stop("Fit became non-finite");
  }
  return model.distribution();
}

EstimatorSettings parse_settings(const Rcpp::List& list) {
  EstimatorSettings settings;
  if (list.containsElementNamed("mala_grid_size")) {
    settings.mala_grid_size = Rcpp::as<int>(list["mala_grid_size"]);
  }
  if (list.containsElementNamed("mala_search_iterations")) {
    settings.mala_search_iterations = Rcpp::as<int>(list["mala_search_iterations"]);
  }
  if (list.containsElementNamed("mala_search_steps")) {
    settings.mala_search_steps = Rcpp::as<int>(list["mala_search_steps"]);
  }
  if (list.containsElementNamed("mala_initial_step")) {
    settings.mala_initial_step = Rcpp::as<double>(list["mala_initial_step"]);
  }
  if (list.containsElementNamed("chain_steps")) {
    settings.chain_steps = Rcpp::as<int>(list["chain_steps"]);
  }
  if (list.containsElementNamed("laplace_grid_size")) {
    settings.laplace_grid_size = Rcpp::as<int>(list["laplace_grid_size"]);
  }
  if (list.containsElementNamed("mala_target_acceptance")) {
    settings.mala_target_acceptance = Rcpp::as<double>(list["mala_target_acceptance"]);
  }
  return settings;
}

} // namespace

// R entry points retain their argument names and result schema.

// [[Rcpp::export]]
Rcpp::List vnpp_lr_fit_cpp(Rcpp::List current, Rcpp::List historical,
    vec mu0, mat V0, double a, double b, double eta_a, double eta_b,
    int num_iter, int num_warmup, int num_warmup_chain,
    vec delta, vec gamma, vec batch, std::string normaliser,
    std::string warmup_method, std::string variational_family,
    Rcpp::List estimator_settings, bool zero_init, double warmup_eta,
    double learning_rate, bool trace = false) {
  VNPP model(current, historical, mu0, V0, a, b, eta_a, eta_b, normaliser, variational_family,
    parse_settings(estimator_settings));
  // Otherwise q(theta), the chain and the Laplace mode all start at zero.
  if (!zero_init) {
    model.initialise_linear_mle();
  }
  return fit_model(model, num_iter, num_warmup, num_warmup_chain, delta, gamma, batch,
    warmup_method, warmup_eta, learning_rate, trace);
}

// Deterministic derivative checks with fixed noise. Despite the legacy name,
// this entry point supports all families. Langevin mode returns a surrogate
// objective; exact mode returns the single-sample ELBO.
// [[Rcpp::export]]
Rcpp::List vnpp_lr_gradient_cpp(Rcpp::List current, Rcpp::List historical,
    vec mu0, mat V0, double a, double b, double eta_a, double eta_b,
    vec params, vec z, double correction, vec theta, bool exact = false,
    std::string variational_family = "independent") {
  VNPP model(current, historical, mu0, V0, a, b, eta_a, eta_b,
    exact ? "exact" : "langevin", variational_family);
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

// Monte Carlo estimate of the ELBO of a linear-regression fit, using the
// exact log(c0). raw_params is the packed parameter vector of the fit.
// [[Rcpp::export]]
Rcpp::List vnpp_lr_elbo_cpp(Rcpp::List current, Rcpp::List historical,
    vec mu0, mat V0, double a, double b, double eta_a, double eta_b,
    vec raw_params, int n_samples, std::string variational_family = "independent") {
  VNPP model(current, historical, mu0, V0, a, b, eta_a, eta_b, "exact", variational_family);
  if (raw_params.n_elem != model.n_params || n_samples < 2) {
    Rcpp::stop("Invalid parameters or number of samples");
  }
  mat cholesky = model.theta_cholesky(raw_params);
  vec gradient, values(n_samples);
  for (int sample = 0; sample < n_samples; ++sample) {
    values[sample] = model.sample_elbo_gradient(raw_params, cholesky,
      standard_normal_noise(model.dim_theta + 1), 0.0, gradient);
  }
  return Rcpp::List::create(
    Rcpp::_["value"] = arma::mean(values),
    Rcpp::_["se"] = arma::stddev(values) / std::sqrt(static_cast<double>(n_samples))
  );
}

// Repeated estimates of d log(c0) / d eta at fixed values of eta, for
// comparing the estimators. Chains are run for `burnin` steps at each eta
// (starting from the historical MLE) before the n_draws consecutive estimates.
// With persistent = true the chain instead carries over from one eta to the
// next, as in a VNPP fit, where eta changes at every transition.
// [[Rcpp::export]]
Rcpp::List vnpp_lr_normaliser_estimates_cpp(Rcpp::List historical,
    vec mu0, mat V0, double a, double b, vec eta, std::string normaliser,
    int n_draws, int burnin, double step_size,
    Rcpp::List estimator_settings, bool persistent = false) {
  VNPP model(historical, historical, mu0, V0, a, b, 1, 1, normaliser, "independent",
    parse_settings(estimator_settings));
  model.initialise_linear_mle();
  vec start = model.particle;
  model.prepare_estimator();
  mat estimates(eta.n_elem, n_draws);
  for (unsigned index = 0; index < eta.n_elem; ++index) {
    if (model.normaliser == Normaliser::exact) {
      double derivative;
      model.log_c0(eta[index], derivative);
      estimates.row(index).fill(derivative);
      continue;
    }
    if (!persistent) model.particle = start;
    for (int step = 0; step < burnin; ++step) {
      model.estimate_normaliser_derivative(eta[index], step_size);
    }
    for (int draw = 0; draw < n_draws; ++draw) {
      estimates(index, draw) = model.estimate_normaliser_derivative(eta[index], step_size);
    }
    Rcpp::checkUserInterrupt();
  }
  return Rcpp::List::create(
    Rcpp::_["estimates"] = estimates,
    Rcpp::_["diagnostics"] = model.distribution()["diagnostics"]
  );
}

// [[Rcpp::export]]
Rcpp::List vnpp_lr_log_c0_cpp(Rcpp::List historical, vec mu0, mat V0,
                             double a, double b, double eta) {
  VNPP model(historical, historical, mu0, V0, a, b, 1, 1, "exact");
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
    vec delta, vec gamma, vec batch, std::string warmup_method,
    std::string normaliser, std::string variational_family,
    Rcpp::List estimator_settings, bool trace = false) {
  VNPP model(current, historical, mu0, V0, 2.1, 1.1, eta_a, eta_b, normaliser,
    variational_family,
    parse_settings(estimator_settings));
  if (model.current.family == "linear" || initial.n_elem != model.dim_theta ||
      !initial.is_finite()) {
    Rcpp::stop("Invalid GLM initialisation");
  }
  model.raw_params.head(model.dim_theta) = initial;
  model.particle = initial;
  model.laplace_mode = initial;
  return fit_model(model, num_iter, num_warmup, num_warmup_chain, delta, gamma, batch, warmup_method,
    0.5, 1e-3, trace);
}
