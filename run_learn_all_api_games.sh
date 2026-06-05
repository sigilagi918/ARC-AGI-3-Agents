#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/arc3_api_run/ARC-AGI-3-Agents"
source .venv/bin/activate

mkdir -p "$HOME/arc3_logs"

unset SIGIL_DISABLE_BFS

# LS20 outcome training/inference must not use exact move routes, scripted paths,
# or source/BFS exact public-game solvers. Set ORPP_USE_BFS=1 only for ablations.
export LS20_USE_LEARNED_PLANS=0
export OBSERVER_SCRIPT_LS20=""
export ORPP_USE_BFS="${ORPP_USE_BFS:-0}"
export LS20_OUTCOME_NO_MOVES="${LS20_OUTCOME_NO_MOVES:-1}"
export LS20_OUTCOME_MODEL_PATH="${LS20_OUTCOME_MODEL_PATH:-$HOME/arc3_logs/ls20_outcome_no_moves.pt}"

export SIGIL_LOG_DIR="$HOME/arc3_logs"
export SIGIL_OBSERVER_PATH="$HOME/arc3_logs/sigil_observer_vector.jsonl"
export SIGIL_LOCAL_SUMMARY_PATH="$HOME/arc3_logs/sigil_arc3_local_summary.jsonl"
export SIGIL_BRAILLE_GRAPH_PATH="$HOME/arc3_logs/sigil_braille_graph_trace.jsonl"

export SIGIL_USE_PRIOR_PLAN_CACHE=1
export SIGIL_PRIOR_PLAN_PATH="$HOME/arc3_logs/sigil_arc3_prior_plans.json"

export SIGIL_BLINDSIGHT=1
export SIGIL_BLINDSIGHT_TRACE=1
export SIGIL_BRAILLE_GRAPH_TRACE=1
export SIGIL_BLINDSIGHT_AFTER_NOCHANGE="${SIGIL_BLINDSIGHT_AFTER_NOCHANGE:-6}"
export SIGIL_BLINDSIGHT_AFTER_REPEATS="${SIGIL_BLINDSIGHT_AFTER_REPEATS:-8}"
export SIGIL_BLINDSIGHT_CLICKS=1

export SIGIL_MAX_ACTIONS_PER_GAME="${SIGIL_MAX_ACTIONS_PER_GAME:-1200}"
export SIGIL_LEVEL_STALL_ACTIONS="${SIGIL_LEVEL_STALL_ACTIONS:-0}"
export SIGIL_BFS_SCAN_TIMEOUT="${SIGIL_BFS_SCAN_TIMEOUT:-10}"
export SIGIL_BFS_TIMEOUT="${SIGIL_BFS_TIMEOUT:-240}"

python learn_all_api_games.py "$@"
