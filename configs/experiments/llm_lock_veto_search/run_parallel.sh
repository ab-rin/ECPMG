#!/usr/bin/env bash
set -euo pipefail

export PATH="$PWD/.venv/bin:$PATH"

run_one() {
  local label="$1"
  local config="$2"
  python main.py --config "$config" 2>&1 | sed "s/^/[$label] /"
}

run_one mountain-veto-aggr configs/experiments/llm_lock_veto_search/mountain_veto_aggr_seed1.yaml &
run_one mountain-veto-hard configs/experiments/llm_lock_veto_search/mountain_veto_hard_seed1.yaml &
run_one cliff-veto-harder configs/experiments/llm_lock_veto_search/cliff_veto_harder_seed2.yaml &
run_one cliff-veto-early configs/experiments/llm_lock_veto_search/cliff_veto_early_seed2.yaml &

wait
