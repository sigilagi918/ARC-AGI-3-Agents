#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/arc3_api_run/ARC-AGI-3-Agents"
source .venv/bin/activate
mkdir -p "$HOME/arc3_logs"

unset SIGIL_DISABLE_BFS

export SIGIL_LOG_DIR="$HOME/arc3_logs"
export SIGIL_OBSERVER_PATH="$HOME/arc3_logs/sigil_observer_vector.jsonl"
export SIGIL_LOCAL_SUMMARY_PATH="$HOME/arc3_logs/sigil_arc3_local_summary.jsonl"
export SIGIL_BRAILLE_GRAPH_PATH="$HOME/arc3_logs/sigil_braille_graph_trace.jsonl"

export SIGIL_USE_PRIOR_PLAN_CACHE=1
export SIGIL_PRIOR_PLAN_PATH="$HOME/arc3_logs/sigil_arc3_prior_plans.json"

export SIGIL_BLINDSIGHT=1
export SIGIL_BLINDSIGHT_TRACE=1
export SIGIL_BRAILLE_GRAPH_TRACE=1
export SIGIL_BLINDSIGHT_AFTER_NOCHANGE=6
export SIGIL_BLINDSIGHT_AFTER_REPEATS=8
export SIGIL_BLINDSIGHT_CLICKS=1

export SIGIL_MAX_ACTIONS_PER_GAME=1200
export SIGIL_LEVEL_STALL_ACTIONS=0
export SIGIL_BFS_SCAN_TIMEOUT=10
export SIGIL_BFS_TIMEOUT=240

python main.py --agent=myagent --game=ls20 --tags=sigil-v25-ls20-prior4-blindsight-api
