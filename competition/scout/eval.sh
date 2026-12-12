#!/bin/bash
# If SCOUT_ADAPTER is unset, evaluate the unmodified base model.
set -euo pipefail
export PYTHONPATH="$PWD"
args=()
if [[ -n "${SCOUT_ADAPTER:-}" ]]; then args=(--adapter "$SCOUT_ADAPTER"); fi
python competition/scout/evaluate.py --out "${SCOUT_RESULTS:-/tmp/scout/scores}" "${args[@]}" "$@"
