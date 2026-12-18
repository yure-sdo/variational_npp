# Variational approximations for the normalised power prior

Code to reproduce the results, figures and tables of

> Yure Oliveira, Ezequiel Braga, Xinxin Chen, Diego Mesquita, Joseph Ibrahim, and Luiz Max Carvalho.\
> **Variational approximations for the normalised power prior.**\
> arXiv preprint [arXiv:2612.27417](https://arxiv.org/abs/2612.27417), 2026.

This repository implements the variational NPP (VNPP) and runs the applications of the paper, comparing it with MCMC on linear, logistic and Poisson regression.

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

where `<experiment>` is one or more of `linear`, `linear_sim_study`, `linear_normalisers`, `linear_families`, `logistic`, `logistic_var_sel`, `poisson` or `all`.
Each experiment runs its scripts in order, writing fitted models to `data/`, figures to `figures/`, tables to `tables/` and one log per script to `logs/`.
Before running, the script checks that CmdStan is installed and `hdbayes` has compiled Stan models, compiles the VNPP C++ code (cached in `src/.rcpp_cache/`) and records the session information.

Scripts that fit many models in parallel use `available cores - 1` workers by default; set `VNPP_WORKERS` to change this.
Scripts can also be run one at a time with `Rscript <script>`, **from the repository root**, in the order of `run_experiments.sh`.
MCMC settings and the approximate-MCMC grid shared by all experiments are in `src/mcmc_settings.R`.

## Experiments

| Experiment | Folder | Paper |
|---|---|---|
| `linear` | `experiments/linear_regression/` | Linear regression, toy example |
| `linear_sim_study` | `experiments/linear_regression/sim_study/` | Linear regression, simulation study |
| `linear_normalisers`, `linear_families` | `experiments/linear_regression/ablations/` | Appendix: estimators of $c_0$ and variational families |
| `logistic` | `experiments/logistic_regression/` | Logistic regression, ACTG trials |
| `logistic_var_sel` | `experiments/logistic_regression/var_sel/` | Logistic regression, variable selection |
| `poisson` | `experiments/poisson_regression/` | Proportional hazards, melanoma trials |

`linear_sim_study` and the ablations run once per scenario, `incompat` and `compat`, set by `SIM_SCENARIO` (`incompat` by default when a script is run on its own); `SIM_REPLICATES=k` fits only the first $k$ replicates.
With `incompat`, approximate MCMC is also run on an equally spaced grid (`SIM_GRID=linear`) for the first three replicates.

## Data

| File | Source |
|---|---|
| `data/logistic_regression/actg019.csv`, `actg036.csv` | ACTG019 (historical) and ACTG036 (current) trials, from `hdbayes`. |
| `data/poisson_regression/E1684_pseudo.csv`, `E1690_pseudo.csv` | Pseudo-observations built from the E1684 (historical) and E1690 (current) melanoma trials in `hdbayes`, by `experiments/poisson_regression/approx_mcmc.R`. |
| `data/linear_regression/all_data.parquet` | Simulated by `experiments/linear_regression/generate_data.R` (not tracked). |
| `data/linear_regression/sim_study/sim_data_{no,high}_cong_neutral_varying_beta_p10_n0_ge_n.csv` (`incompat`, `compat`), `true_params.RData` | Simulation-study replicates and true parameters, generated in https://github.com/EzequielEBS/simulated-data-regression. |

All other files in `data/` are model fits produced by the experiments.
