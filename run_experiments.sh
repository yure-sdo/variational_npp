#!/usr/bin/env bash

set -euo pipefail

# All scripts use paths relative to the repository root.
cd "$(dirname "$0")"

check_dependencies() {
    for cmd in Rscript; do
        if ! command -v "$cmd" &>/dev/null; then
            echo "Error: Required command '$cmd' is not installed or not in PATH." >&2
            exit 1
        fi
    done
}

check_stan_dependencies() {
    # hdbayes installs without its Stan models if CmdStan was missing at
    # install time, so check both before starting any long run.
    echo "Checking CmdStan and hdbayes..."
    if ! Rscript -e '
        if (!requireNamespace("cmdstanr", quietly = TRUE)) {
          stop("cmdstanr is not installed")
        }
        cmdstanr::cmdstan_version()
        models <- list.files(system.file("bin", "stan", package = "hdbayes"))
        if (length(models) == 0L) {
          stop("hdbayes is not installed or was built without its Stan models")
        }
    ' >/dev/null; then
        echo "Error: Stan dependencies are not ready; follow Setup in README.md." >&2
        exit 1
    fi
}

ensure_vnpp_compiled() {
    echo "Checking VNPP Rcpp compilation cache..."
    Rscript src/compile_vnpp.R
}

record_session_info() {
    echo "Recording session info in logs/session_info.txt..."
    Rscript src/session_info.R
}

run_step() {
    local step_idx="$1"
    local total_steps="$2"
    local label="$3"
    local log_file="$4"
    shift 4

    echo "[$step_idx/$total_steps] $label..."
    mkdir -p "$(dirname "$log_file")"

    if ! "$@" > "$log_file" 2>&1; then
        echo "FAILED: $label" >&2
        echo "------------------- [ Last 15 lines of $log_file ] -------------------" >&2
        tail -n 15 "$log_file" >&2
        echo "----------------------------------------------------------------------" >&2
        return 1
    fi
}

run_experiment() {
    local title="$1"
    local exp_fn="$2"
    local start_time=$SECONDS

    echo "==================================================="
    echo "$title"
    echo "==================================================="

    "$exp_fn"

    local elapsed=$((SECONDS - start_time))
    echo "Finished in ${elapsed}s."
    echo ""
}

exp_linear() {
    local dir="experiments/linear_regression"
    local log="logs/linear_regression"
    run_step 1 7 "Generating data"              "$log/generate_data.log"       Rscript "$dir/generate_data.R"
    run_step 2 7 "Running exact MCMC"            "$log/exact_mcmc.log"          Rscript "$dir/exact_mcmc.R"
    run_step 3 7 "Running Variational NPP"       "$log/variational.log"         Rscript "$dir/variational.R"
    run_step 4 7 "Running exact-normaliser VNPP" "$log/variational_exact.log"   Rscript "$dir/variational_exact.R"
    run_step 5 7 "Running Approximate MCMC"      "$log/approx_mcmc.log"         Rscript "$dir/approx_mcmc.R"
    run_step 6 7 "Generating figures"            "$log/make_figures.log"        Rscript "$dir/make_figures.R"
    run_step 7 7 "Generating tables"             "$log/make_table.log"          Rscript "$dir/make_table.R"
}

exp_linear_sim_study() {
    local scenario
    for scenario in incompat compat; do
        echo "Scenario: $scenario"
        export SIM_SCENARIO="$scenario"
        exp_linear_sim_study_scenario "$scenario"
    done
}

# Runs one scenario, the one in SIM_SCENARIO (read by settings.R).
exp_linear_sim_study_scenario() {
    local dir="experiments/linear_regression/sim_study"
    local log="logs/linear_regression/sim_study/$1"
    run_step 1 7 "Running exact MCMC"             "$log/exact_mcmc.log"        Rscript "$dir/exact_mcmc.R"
    run_step 2 7 "Running Approximate MCMC"       "$log/approx_mcmc.log"       Rscript "$dir/approx_mcmc.R"
    # Approximate MCMC on an equally spaced grid, for the first three replicates.
    if [ "$1" = "incompat" ]; then
        run_step 3 7 "Running Approximate MCMC on a linear grid" "$log/approx_mcmc_linear_grid.log" \
            env SIM_GRID=linear SIM_REPLICATES=3 Rscript "$dir/approx_mcmc.R"
    fi
    run_step 4 7 "Running Variational NPP"        "$log/variational.log"        Rscript "$dir/variational.R"
    run_step 5 7 "Running exact-normaliser VNPP"  "$log/variational_exact.log"  Rscript "$dir/variational_exact.R"
    run_step 6 7 "Generating tables"              "$log/make_table.log"          Rscript "$dir/make_table.R"
    run_step 7 7 "Generating figures"             "$log/make_figures.log"        Rscript "$dir/make_figures.R"
}

# Both ablations run once per simulation-study scenario (read by settings.R).
exp_linear_normalisers() {
    local dir="experiments/linear_regression/ablations"
    local scenario log
    for scenario in incompat compat; do
        echo "Scenario: $scenario"
        export SIM_SCENARIO="$scenario"
        log="logs/linear_regression/ablations/$scenario"
        run_step 1 2 "Running VNPP per estimator"   "$log/normaliser_fits.log"   Rscript "$dir/normaliser_fits.R"
        run_step 2 2 "Generating figures and table" "$log/normaliser_report.log" Rscript "$dir/make_report.R" normaliser
    done
}

exp_linear_families() {
    local dir="experiments/linear_regression/ablations"
    local scenario log
    for scenario in incompat compat; do
        echo "Scenario: $scenario"
        export SIM_SCENARIO="$scenario"
        log="logs/linear_regression/ablations/$scenario"
        run_step 1 3 "Running VNPP per family"      "$log/family_fits.log"   Rscript "$dir/family_fits.R"
        run_step 2 3 "Varying the Langevin steps"   "$log/family_steps.log"  Rscript "$dir/family_steps.R"
        run_step 3 3 "Generating figures and table" "$log/family_report.log" Rscript "$dir/make_report.R" family
    done
}

exp_logistic() {
    local dir="experiments/logistic_regression"
    local log="logs/logistic_regression"
    run_step 1 3 "Running Variational NPP"  "$log/variational.log"   Rscript "$dir/variational.R"
    run_step 2 3 "Running Approximate MCMC" "$log/approx_mcmc.log"   Rscript "$dir/approx_mcmc.R"
    run_step 3 3 "Generating figures"        "$log/make_figures.log" Rscript "$dir/make_figures.R"
}

exp_logistic_var_sel() {
    local dir="experiments/logistic_regression/var_sel"
    local log="logs/logistic_regression/var_sel"
    run_step 1 4 "Running Variational NPP"        "$log/sample_post_var.log" Rscript "$dir/sample_post_var.R"
    run_step 2 4 "Running Approximate MCMC"       "$log/sample_post.log"     Rscript "$dir/sample_post.R"
    run_step 3 4 "Evaluating model probabilities" "$log/model_prob_var.log"  Rscript "$dir/model_prob_var.R"
    run_step 4 4 "Generating figures"             "$log/make_figures.log"    Rscript "$dir/make_figures.R"
}

exp_poisson() {
    local dir="experiments/poisson_regression"
    local log="logs/poisson_regression"
    run_step 1 3 "Running Variational NPP"  "$log/variational.log"   Rscript "$dir/variational.R"
    run_step 2 3 "Running Approximate MCMC" "$log/approx_mcmc.log"   Rscript "$dir/approx_mcmc.R"
    run_step 3 3 "Generating figures"        "$log/make_figures.log" Rscript "$dir/make_figures.R"
}

show_help() {
    echo "Usage: $0 [OPTION...]"
    echo ""
    echo "Options:"
    echo "  linear           - Linear Regression"
    echo "  linear_sim_study - Linear Regression (Simulation Study)"
    echo "  linear_normalisers - Linear Regression, sim study replicate 1: estimators of c0"
    echo "  linear_families  - Linear Regression, sim study replicate 1: variational families"
    echo "  logistic         - Logistic Regression"
    echo "  logistic_var_sel - Logistic Regression (Variable Selection)"
    echo "  poisson          - Poisson Regression"
    echo "  all              - Runs all experiments in sequence"
    echo "  -h, --help       - Show this help message"
    echo ""
    echo "Example: $0 linear poisson"
    echo ""
    echo "Environment:"
    echo "  VNPP_WORKERS     - Number of parallel workers (default: available cores - 1)"
}

check_dependencies

if [ $# -eq 0 ]; then
    show_help
    exit 1
fi

for arg in "$@"; do
    if [[ "$arg" == "-h" || "$arg" == "--help" ]]; then
        show_help
        exit 0
    fi
done

check_stan_dependencies
ensure_vnpp_compiled
record_session_info

for arg in "$@"; do
    case "$arg" in
        linear)
            run_experiment "Linear Regression" exp_linear
            ;;
        linear_sim_study)
            run_experiment "Linear Regression - Simulation Study" exp_linear_sim_study
            ;;
        linear_normalisers)
            run_experiment "Linear Regression - Estimators of c0" exp_linear_normalisers
            ;;
        linear_families)
            run_experiment "Linear Regression - Variational Families" exp_linear_families
            ;;
        logistic)
            run_experiment "Logistic Regression" exp_logistic
            ;;
        logistic_var_sel)
            run_experiment "Logistic Regression - Variable Selection" exp_logistic_var_sel
            ;;
        poisson)
            run_experiment "Poisson Regression" exp_poisson
            ;;
        all)
            run_experiment "Linear Regression" exp_linear
            run_experiment "Linear Regression - Simulation Study" exp_linear_sim_study
            run_experiment "Linear Regression - Estimators of c0" exp_linear_normalisers
            run_experiment "Linear Regression - Variational Families" exp_linear_families
            run_experiment "Logistic Regression" exp_logistic
            run_experiment "Logistic Regression - Variable Selection" exp_logistic_var_sel
            run_experiment "Poisson Regression" exp_poisson
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        \*)
            echo "Error: Unknown option '$arg'." >&2
            show_help >&2
            exit 1
            ;;
    esac
done
