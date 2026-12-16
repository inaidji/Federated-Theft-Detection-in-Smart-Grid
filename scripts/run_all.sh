#!/usr/bin/env bash
# Runs every experiment of the paper in sequence. Resumable: finished runs are skipped.
# Usage (from the repository root, with the virtual environment active):  bash scripts/run_all.sh
set -u
PY=${PY:-python}
W=${WORKERS:-3}   # runs sharing the GPU
export PYTHONIOENCODING=utf8

run() {  # $1 = config, $2 = result dir, rest = report grouping keys
  local cfg=$1 dir=$2; shift 2
  echo "$(date +%H:%M) === $cfg"
  $PY -m fltheft.sweep "$cfg" --workers "$W"
  $PY -m fltheft.report "$dir" --group "$@" > "$dir/report.log" 2>&1 || echo "report failed: $dir"
}
run configs/exp1_central.yaml        results/exp1_main           partition algo
run configs/exp1_main.yaml           results/exp1_main           partition alpha algo
run configs/exp2_sensitivity.yaml    results/exp2_sensitivity    partition mu server_lr bias_correction trim_beta clients_per_round algo
run configs/exp3_clean.yaml          results/exp3_robustness     attack malicious_frac trim_beta algo
run configs/exp3_robustness.yaml     results/exp3_robustness     attack malicious_frac trim_beta algo
run configs/exp4_generalization.yaml results/exp4_generalization split exclude_theft_train algo
run configs/exp4b_unseen_theft.yaml  results/exp4_generalization split exclude_theft_train algo
run configs/exp5_scalability.yaml    results/exp5_scalability    partition num_clients clients_per_round dropout_rate algo
run configs/exp6_privacy.yaml        results/exp6_privacy        dp_noise_multiplier algo
PY=$PY bash scripts/run_exp7.sh
echo "$(date +%H:%M) ALL EXPERIMENTS FINISHED"
