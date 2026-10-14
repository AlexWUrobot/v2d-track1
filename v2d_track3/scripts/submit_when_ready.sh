#!/usr/bin/env bash
# Unattended Track 3 submission once training ends:
#   1. wait for the last evaluation episode's training and checkpoint watcher to finish
#   2. wait until the video_to_data HEAD is on GitHub (COMMIT_URL must resolve)
#   3. prepare_submission.py -> best checkpoint per episode, rollouts, simulated meshes
#   4. pack with the kit, dry-run, and upload only if the dry run passes (receipt saved)
#
#   setsid nohup scripts/submit_when_ready.sh 5 > logs/submit_v1.log 2>&1 &
set -uo pipefail
LAST_EP=${1:?episode whose training ends the queue}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$ROOT/../video_to_data"
KIT="$ROOT/../v2d_submission_kit_v2/v2d_submission_kit"
OUT="$(readlink -f "$ROOT/results")/submission_v1"
TAG="evaluation_$(printf %03d "$LAST_EP")_full250"
log() { echo "=== $(date '+%F %T') $*"; }

log "waiting for $TAG to finish training and evaluation"
until grep -q "done ${TAG}" "$ROOT/logs/train_batch_evaluation.log"; do sleep 120; done
log "$TAG done: $(tail -n +2 "$(readlink -f "$ROOT/results")/curve_${TAG}.tsv" | wc -l) checkpoints evaluated"

log "waiting for the video_to_data HEAD to be on GitHub (git pull && git push in $REPO)"
while true; do
  git -C "$REPO" fetch -q origin 2>/dev/null
  SHA=$(git -C "$REPO" rev-parse HEAD)
  git -C "$REPO" merge-base --is-ancestor "$SHA" origin/blackwell-sm120 2>/dev/null && break
  sleep 300
done
URL=$(git -C "$REPO" remote get-url origin | sed 's#\.git$##')/commit/$SHA
log "COMMIT_URL $URL"

"$ROOT/.venv/bin/python" "$ROOT/scripts/prepare_submission.py" --out "$OUT" || { log "FAILED prepare"; exit 1; }
cd "$KIT"
.venv/bin/python tools/pack_submission.py --track track_3 --results "$OUT/rollouts" --meshes "$OUT/meshes" \
  --code-commit "$URL" -o "$OUT/track3_submission.parquet" || { log "FAILED pack"; exit 1; }
MSG="v1: per-episode FlashSAC Sharpa policies (250M), stereo-depth ego reconstruction; commit ${SHA:0:8}"
.venv/bin/python submit/v2d_submit.py "$OUT/track3_submission.parquet" --track track_3 -m "$MSG" --dry-run \
  || { log "FAILED dry run; not submitted"; exit 1; }
log "dry run passed; submitting"
.venv/bin/python submit/v2d_submit.py "$OUT/track3_submission.parquet" --track track_3 -m "$MSG" \
  --receipt "$OUT/track3_submission.receipt.json" --wait || { log "FAILED submit (see receipt/output)"; exit 1; }
log "submitted; receipt $OUT/track3_submission.receipt.json"
