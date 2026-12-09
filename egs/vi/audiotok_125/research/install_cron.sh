#!/usr/bin/env bash
# Install / remove the campaign cron line (every 20 min -> research/wake.sh).
#
#   bash research/install_cron.sh            # install (idempotent)
#   bash research/install_cron.sh --remove   # remove
#   bash research/install_cron.sh --dry-run  # print the resulting crontab

set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MARK="# audiotok125-autoresearch"
LINE="*/20 * * * * /bin/bash $RECIPE_DIR/research/wake.sh >> $RECIPE_DIR/research/state/cron.log 2>&1 $MARK"

mode=install
case "${1:-}" in
  --remove) mode=remove ;;
  --dry-run) mode=dry ;;
  "") ;;
  *) echo "unknown option $1" >&2; exit 1 ;;
esac

current=$(crontab -l 2>/dev/null | grep -vF "$MARK" || true)
if [ "$mode" = "remove" ]; then
  new="$current"
else
  new=$(printf '%s\n%s\n' "$current" "$LINE" | sed '/^$/d')
fi

if [ "$mode" = "dry" ]; then
  echo "$new"
  exit 0
fi
mkdir -p "$RECIPE_DIR/research/state"
if [ -z "$new" ]; then
  crontab -r 2>/dev/null || true
else
  printf '%s\n' "$new" | crontab -
fi
echo "cron $mode done:"
crontab -l 2>/dev/null | grep -F "$MARK" || echo "(no campaign line)"
