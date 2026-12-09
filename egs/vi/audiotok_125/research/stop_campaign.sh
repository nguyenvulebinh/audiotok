#!/usr/bin/env bash
# Stop the campaign: no new jobs, no more agent ticks. Running jobs finish; the
# queue is kept. The scheduler exits once nothing is running.
#
#   bash research/stop_campaign.sh
# Resume later: rm research/state/STOP && bash research/install_cron.sh

set -euo pipefail
RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
STATE="$RECIPE_DIR/research/state"
mkdir -p "$STATE"
date '+%F %T' > "$STATE/STOP"
bash "$RECIPE_DIR/research/install_cron.sh" --remove
echo "STOP written. Running jobs:"
ls "$STATE/queue/running" 2>/dev/null || true
