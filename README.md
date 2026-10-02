# Variational approximations for the normalised power prior

Code to reproduce the results, figures and tables of

> Yure Oliveira, Ezequiel Braga, Xinxin Chen, Diego Mesquita, Joseph Ibrahim and Luiz Max Carvalho.
> **Variational approximations for the normalised power prior.**
> In preparation.

The normalised power prior (NPP) borrows information from a historical dataset by raising its likelihood to a discounting factor $\eta \in [0, 1]$ and placing a prior on $\eta$.
The normalising constant $c_0(\eta)$ is intractable outside conjugate models, and current approximate MCMC methods estimate it on a grid of $\eta$, which scales poorly with model dimension and data size.
The paper establishes asymptotic results for the power prior and the NPP, including a Bernstein–von Mises theorem, and uses them to motivate the variational NPP (VNPP): a Gaussian variational approximation to the joint posterior of the model parameters and $\operatorname{logit}(\eta)$, fitted by stochastic optimisation with a Langevin estimate of the gradient of $\log c_0(\eta)$.

This repository implements VNPP and runs the applications of the paper, comparing it with MCMC on linear, logistic and Poisson regression.

## Requirements

- R 4.6.0
- A C++ toolchain for Rcpp/RcppArmadillo (`src/vnpp.cpp`)
- [CmdStan](https://mc-stan.org/users/interfaces/cmdstan) 2.36.0, used by `cmdstanr` and `hdbayes` for the MCMC baselines
- R packages pinned with [renv](https://rstudio.github.io/renv/) in `renv.lock`

## Setup

```sh
git clone https://github.com/yure-sdo/variational_npp.git
cd variational_npp

# 1. All pinned packages except hdbayes (cmdstanr is not on CRAN).
Rscript -e 'renv::restore(exclude = "hdbayes", repos = c(
  stan = "https://stan-dev.r-universe.dev", CRAN = "https://cloud.r-project.org"
))'

# 2. CmdStan, through cmdstanr.
Rscript -e 'cmdstanr::install_cmdstan(version = "2.36.0")'

# 3. hdbayes from source, compiling its Stan models against CmdStan.
Rscript -e 'renv::install("hdbayes@0.2.0", type = "source", rebuild = TRUE)'
```

`.Rprofile` activates renv automatically whenever R is started from the repository root.

## Running the experiments

```sh
./run_experiments.sh <experiment>...
```

where `<experiment>` is one or more of `linear`, `linear_sim_study`, `logistic`, `logistic_var_sel`, `poisson` or `all`.
Each experiment runs its scripts in order, writing fitted models to `data/`, figures to `figures/`, tables to `tables/` and one log per script to `logs/`.
Before running, the script checks that CmdStan is installed and `hdbayes` has compiled Stan models, compiles the VNPP C++ code (cached in `src/.rcpp_cache/`) and records the session information.

The MCMC baselines dominate the running time.
Scripts that fit many models in parallel (the simulation study and the variable selection) use `available cores - 1` workers by default, divided by 4 for the simulation study's MCMC scripts, which run four chains per replicate.
Set `VNPP_WORKERS` to fix the number of workers for every script:

```sh
VNPP_WORKERS=8 ./run_experiments.sh linear_sim_study
```

Scripts can also be run one at a time with `Rscript <script>`, **from the repository root**, following the order in `run_experiments.sh`.

## Experiments

### `linear`: toy example (`experiments/linear_regression/`)

Ten simulated datasets with $p \in \lbrace 10, 20, \dots, 100 \rbrace$ predictors and $n = n_0 = 10p$, sharing $\beta = (1, \dots, 1)$ and $\sigma^2 = 1$ but with different intercepts (1 historical, 0 current).
The prior is conjugate: $\beta \mid \sigma^2 \sim \mathrm{Normal}(0, 100 \sigma^2 I)$, $\sigma^2 \sim \mathrm{InverseGamma}(2.1, 1.1)$, $\eta \sim \mathrm{Beta}(1, 1)$.
Methods: exact MCMC (`hdbayes::lm.npp`), approximate MCMC (Stan, with $c_0(\eta)$ from bridge sampling on a 20-point grid), VNPP and VNPP with the exact normaliser.
The reference for the $W_2$ distances is the exact posterior, computed in `make_figures.R` by integrating $\eta$ on a 4,000-point grid (given $\eta$ the posterior is normal–inverse-gamma).

Scripts, in order: `generate_data.R`, `exact_mcmc.R`, `variational.R`, `variational_exact.R`, `approx_mcmc.R`, `make_figures.R`, `make_table.R`.

### `linear_sim_study`: simulation study (`experiments/linear_regression/sim_study/`)

500 replicates of a fixed design with 9 predictors, current data $n = 100$ and historical data $n_0 = 100$, in which the historical coefficients differ substantially from the current ones.
Predictors are standardised with the current-data moments; the prior is as in `linear`.
All four methods are scored on the intercept, $\beta_1$ and $\sigma$ against the true current-data parameters, transformed to each replicate's standardised scale.
Shared settings and data loading are in `settings.R`.
Replicates whose VNPP fit fails are listed in `data/linear_regression/sim_study/failed_variational*.csv` and left out of the table.

Scripts, in order: `exact_mcmc.R`, `approx_mcmc.R`, `variational.R`, `variational_exact.R`, `make_table.R`, `make_figures.R`.

### `logistic`: ACTG trials (`experiments/logistic_regression/`)

Historical ACTG019 ($n_0 = 822$) and current ACTG036 ($n = 183$), with covariates age, race, treatment and CD4 count; age and CD4 are standardised with the ACTG036 moments.
Priors: $\mathrm{Normal}(0, 25)$ on the intercept, $\mathrm{Normal}(0, 1)$ on the other coefficients, $\eta \sim \mathrm{Beta}(1, 1)$.
VNPP is compared with approximate MCMC (`hdbayes::glm.npp`).

Scripts, in order: `variational.R`, `approx_mcmc.R`, `make_figures.R`.

### `logistic_var_sel`: variable selection (`experiments/logistic_regression/var_sel/`)

Posterior probabilities of all submodels of the logistic regression, with the model prior proportional to the historical-data evidence $c_0(1)$.
MCMC evidence comes from bridge sampling; VNPP evidence from the ELBO, with $\log c_0(\eta)$ from a Laplace approximation on a 20-point grid (`src/vnpp_evidence.R`).

Scripts, in order: `sample_post_var.R`, `sample_post.R`, `model_prob_var.R`, `make_figures.R`.

### `poisson`: melanoma trials (`experiments/poisson_regression/`)

Proportional hazards model with a piecewise-constant baseline hazard on 5 intervals, fitted as a Poisson regression (the "Poisson trick").
Historical E1684 ($n_0 = 262$) and current E1690 ($n = 426$); covariates treatment, sex, centred and scaled age, and nodal status.
Priors as in `logistic`.

Scripts, in order: `variational.R`, `approx_mcmc.R`, `make_figures.R`.

## Data

| File | Source |
|---|---|
| `data/logistic_regression/actg019.csv`, `actg036.csv` | ACTG019 (historical) and ACTG036 (current) trials, exported unchanged from the `hdbayes` package (`hdbayes::actg019`, `hdbayes::actg036`). |
| `data/poisson_regression/E1684_pseudo.csv`, `E1690_pseudo.csv` | Piecewise-exponential pseudo-observations built from the E1684 (historical) and E1690 (current) melanoma trials in `hdbayes`. The construction (5 intervals at the quintiles of the current event times) is in `experiments/poisson_regression/approx_mcmc.R`, which rebuilds identical data. |
| `data/linear_regression/all_data.parquet` | Simulated by `experiments/linear_regression/generate_data.R` (not tracked; regenerated by the `linear` experiment). |
| `data/linear_regression/sim_study/sim_data_no_cong_varying_beta_p10_n0_ge_n.csv`, `true_params.RData` | Simulation-study replicates and true parameters (`beta[[2]]` and `sigma` are the current-data values for these 9-predictor data), generated in a separate repository: https://github.com/EzequielEBS/simulated-data-regression. |

All other files in `data/` are model fits produced by the experiments.

