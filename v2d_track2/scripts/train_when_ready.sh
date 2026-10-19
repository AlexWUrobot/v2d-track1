#!/usr/bin/env bash
# Train a tier's episodes in order as their references arrive (synced from the PC that prepares them):
# an episode is ready when work/<tag>/soma_raw/<seq>/READY exists. Episodes claimed by another PC are
# skipped by train_tier.sh. Stops when every listed episode is trained, claimed or failed.
#
#   WAIT_PID=117028 STEPS=96000000 scripts/train_when_ready.sh tier3 0 1 2 ... 29
set -uo pipefail
TAG=${1:?tag}; shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/work/$TAG"
while [[ -n "${WAIT_PID:-}" ]] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
for EP in "$@"; do
  until SEQ=$(python3 -c "import json,glob,sys;[print(json.load(open(p))['sequence_id']) for p in glob.glob('$WORK/soma_raw/*/episode.json') if json.load(open(p))['episode_index']==$EP]" 2>/dev/null) \
        && [[ -n "$SEQ" && -f "$WORK/soma_raw/$SEQ/READY" ]]; do
    [[ -f "$WORK/${RUN:-train}/ep$(printf %02d "$EP")/claimed_elsewhere" ]] && break
    sleep 120
  done
  "$ROOT/scripts/train_tier.sh" "$TAG" "$EP"
done
echo "$(date +%T) train_when_ready finished"
