#!/usr/bin/env bash
# Push a tier's prepared episodes to another PC as they become ready: copy motion + soma_raw, rewrite
# the absolute paths stored in the motion parquets (relocate_motion.py), then mark each episode READY
# there for train_when_ready.sh. Runs until WAIT_PID (the prep job) has exited and a final pass is done.
#
#   WAIT_PID=<prep pid> REMOTE=sean@192.168.0.90 scripts/sync_tier_to.sh tier3
set -uo pipefail
TAG=${1:?tag}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${REMOTE:?user@host}"
REMOTE_ROOT=${REMOTE_ROOT:-Documents/GitHub/v2d/v2d-track1/v2d_track2}
REMOTE_HOME=$(ssh -o BatchMode=yes "$REMOTE" 'echo $HOME')
WORK="$ROOT/work/$TAG"
while :; do
  running=0; [[ -n "${WAIT_PID:-}" ]] && kill -0 "$WAIT_PID" 2>/dev/null && running=1
  ready=()
  for stage in "$WORK"/motion/whole_body/reconstructed_stage/*_support.usda; do
    [[ -f "$stage" ]] || continue
    seq=$(basename "$stage" _support.usda); ready+=("$seq")
  done
  if [[ ${#ready[@]} -gt 0 ]]; then
    ssh -o BatchMode=yes "$REMOTE" "mkdir -p $REMOTE_ROOT/work/$TAG/motion $REMOTE_ROOT/work/$TAG/soma_raw"
    rsync -a --ignore-existing "$WORK/motion/" "$REMOTE:$REMOTE_ROOT/work/$TAG/motion/"
    rsync -a --ignore-existing "$WORK/soma_raw/" "$REMOTE:$REMOTE_ROOT/work/$TAG/soma_raw/"
    ssh -o BatchMode=yes "$REMOTE" "cd $REMOTE_ROOT && ../../v2d_submission_kit/.venv/bin/python scripts/relocate_motion.py \
      --old $HOME --new $REMOTE_HOME work/$TAG/motion > /dev/null && for s in ${ready[*]}; do touch work/$TAG/soma_raw/\$s/READY; done"
    echo "$(date +%T) synced ${#ready[@]} ready episode(s)"
  fi
  [[ $running == 0 ]] && break
  sleep 600
done
echo "$(date +%T) sync finished"
