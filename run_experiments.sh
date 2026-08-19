#!/usr/bin/env bash

set -euo pipefail

check_dependencies() {
    for cmd in uv Rscript; do
        if ! command -v "$cmd" &>/dev/null; then
            echo "Error: Required command '$cmd' is not installed or not in PATH." >&2
            exit 1
        fi
    done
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
    run_step 1 4 "Generating data"           "$log/generate_data.log" uv run "$dir/generate_data.py"
    run_step 2 4 "Running Variational NPP"   "$log/variational.log"   uv run "$dir/variational.py"
    run_step 3 4 "Running Exact MCMC"        "$log/exact_mcmc.log"    Rscript "$dir/exact_mcmc.R"
    run_step 4 4 "Running Approximate MCMC"  "$log/approx_mcmc.log"   Rscript "$dir/approx_mcmc.R"
}

exp_linear_sim_study() {
    local dir="experiments/linear_regression/sim_study"
    local log="logs/linear_regression/sim_study"
    run_step 1 2 "Running Variational NPP"  "$log/variational.log"   uv run "$dir/variational.py"
    run_step 2 2 "Running Approximate MCMC" "$log/approx_mcmc.log"   Rscript "$dir/approx_mcmc.R"
}

exp_logistic() {
    local dir="experiments/logistic_regression"
    local log="logs/logistic_regression"
    run_step 1 2 "Running Variational NPP"  "$log/variational.log"   uv run "$dir/variational.py"
    run_step 2 2 "Running Approximate MCMC" "$log/approx_mcmc.log"   Rscript "$dir/approx_mcmc.R"
}

exp_logistic_var_sel() {
    local dir="experiments/logistic_regression/var_sel"
    local log="logs/logistic_regression/var_sel"
    run_step 1 4 "Running Variational NPP"        "$log/sample_post_var.log" uv run "$dir/sample_post_var.py"
    run_step 2 4 "Running Approximate MCMC"       "$log/sample_post.log"     Rscript "$dir/sample_post.R"
    run_step 3 4 "Evaluating model probabilities" "$log/model_prob_var.log"  Rscript "$dir/model_prob_var.R"
    run_step 4 4 "Generating figures"             "$log/make_figures.log"    Rscript "$dir/make_figures.R"
}

exp_poisson() {
    local dir="experiments/poisson_regression"
    local log="logs/poisson_regression"
    run_step 1 2 "Running Variational NPP"  "$log/variational.log"   uv run "$dir/variational.py"
    run_step 2 2 "Running Approximate MCMC" "$log/approx_mcmc.log"   Rscript "$dir/approx_mcmc.R"
}

show_help() {
    echo "Usage: $0 [OPTION...]"
    echo ""
    echo "Options:"
    echo "  linear           - Linear Regression"
    echo "  linear_sim_study - Linear Regression (Simulation Study)"
    echo "  logistic         - Logistic Regression"
    echo "  logistic_var_sel - Logistic Regression (Variable Selection)"
    echo "  poisson          - Poisson Regression"
    echo "  all              - Runs all experiments in sequence"
    echo "  -h, --help       - Show this help message"
    echo ""
    echo "Example: $0 linear poisson"
}

check_dependencies

if [ $# -eq 0 ]; then
    show_help
    exit 1
fi

for arg in "$@"; do
    case "$arg" in
        linear)
            run_experiment "Linear Regression" exp_linear
            ;;
        linear_sim_study)
            run_experiment "Linear Regression - Simulation Study" exp_linear_sim_study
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
            run_experiment "Logistic Regression" exp_logistic
            run_experiment "Logistic Regression - Variable Selection" exp_logistic_var_sel
            run_experiment "Poisson Regression" exp_poisson
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$arg'." >&2
            show_help >&2
            exit 1
            ;;
    esac
done