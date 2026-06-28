#!/usr/bin/env bash
set -Eeuo pipefail

cd "$HOME/arc3_api_run/ARC-AGI-3-Agents"
source .venv/bin/activate

# Fix local write paths. Avoid /kaggle permission warnings.
mkdir -p "$HOME/arc3_logs"

export SIGIL_OBSERVER_PATH="$HOME/arc3_logs/sigil_observer_vector.jsonl"
export SIGIL_LOCAL_SUMMARY_PATH="$HOME/arc3_logs/sigil_arc3_local_summary.jsonl"

# This is the critical fix: DO NOT run smoke mode.
unset SIGIL_DISABLE_BFS

# Give LS20 enough budget.
export SIGIL_MAX_ACTIONS_PER_GAME=1200
export SIGIL_LEVEL_STALL_ACTIONS=0

# Use stronger BFS budget.
export SIGIL_BFS_SCAN_TIMEOUT=10
export SIGIL_BFS_TIMEOUT=240

# Enable prior cache only if we actually have one.
# If the file does not exist, this will not help.
if [ -f "$HOME/arc3_logs/sigil_arc3_prior_plans.json" ]; then
  export SIGIL_USE_PRIOR_PLAN_CACHE=1
  export SIGIL_PRIOR_PLAN_PATH="$HOME/arc3_logs/sigil_arc3_prior_plans.json"
else
  export SIGIL_USE_PRIOR_PLAN_CACHE=0
fi

python main.py \
  --agent=myagent \
  --game=ls20 \
  --tags=sigil-v24-ls20-real-api
