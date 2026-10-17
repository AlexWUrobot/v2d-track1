#!/usr/bin/env bash
# Help another PC through its training queue from the back: after WAIT_PID exits, take episodes in
# reverse order, skipping any the other PC has started, and claim each on the other PC first so its
# train_tier.sh skips it.
#
#   WAIT_PID=1011537 REMOTE=sean@192.168.0.90 RUN=train_s43 SEED=43 \
#     scripts/share_queue.sh tier1 16 14 10 21 9 7 13 19 1 2 4 28 25 11
set -uo pipefail
TAG=${1:?tag}; shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${REMOTE:?user@host of the other PC}" "${RUN:?run folder, e.g. train_s43}"
REMOTE_ROOT=${REMOTE_ROOT:-Documents/GitHub/v2d/v2d-track1/v2d_track2}
while [[ -n "${WAIT_PID:-}" ]] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
EPISODES=("$@")
for (( i=${#EPISODES[@]}-1; i>=0; i-- )); do
  EP=${EPISODES[i]}
  D="$REMOTE_ROOT/work/$TAG/$RUN/ep$(printf %02d "$EP")"
  if ssh -o BatchMode=yes "$REMOTE" "ls $D/started_* >/dev/null 2>&1 && ! ls $D/started_$(hostname) >/dev/null 2>&1"; then
    echo "$(date +%T) ep $EP: the other PC has it; stopping here"
    break
  fi
  ssh -o BatchMode=yes "$REMOTE" "mkdir -p $D && touch $D/claimed_elsewhere $D/started_$(hostname)" || break
  "$ROOT/scripts/train_tier.sh" "$TAG" "$EP"
done
echo "$(date +%T) share queue finished"
