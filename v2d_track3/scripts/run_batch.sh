#!/usr/bin/env bash
# Reconstruct a list of episodes in order; a failed episode is logged and skipped.
#   scripts/run_batch.sh evaluation 35 1 3 ...
SPLIT=$1; shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for ep in "$@"; do
  if "$ROOT/scripts/run_episode.sh" "$SPLIT" "$ep"; then echo "OK $SPLIT/$ep $(date +%T)"; else echo "FAILED $SPLIT/$ep $(date +%T)"; fi
done
echo "=== batch done $(date +%T)"
