#!/bin/bash
# Run in a fresh Halo container. No private Hub downloads or remote telemetry.
set -euo pipefail
if [[ -e /tmp/scout ]]; then
    echo "Use a clean container with /tmp/scout unused." >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1
unset SCOUT_RESULTS SCOUT_ADAPTER
bash competition/scout/train.sh
bash competition/scout/eval.sh
SCOUT_ADAPTER=/tmp/scout/adapter bash competition/scout/eval.sh
