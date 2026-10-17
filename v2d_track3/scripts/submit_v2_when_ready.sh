#!/usr/bin/env bash
# Unattended v2 submission: once every seed-43 second run is trained and evaluated (on either PC),
# choose each episode's best checkpoint over both seeds, publish the producing code, pack, dry-run
# and upload. Nothing is uploaded if any step fails.
#
#   setsid nohup scripts/submit_v2_when_ready.sh > logs/submit_v2.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$ROOT/../video_to_data"
KIT="$ROOT/../v2d_submission_kit_v2/v2d_submission_kit"
RES="$(readlink -f "$ROOT/results")"
OUT="$RES/submission_v2"
EPISODES=(35 36 5 33 20 32 19 3)
CHECKPOINTS_PER_RUN=25   # 250M steps, one checkpoint per 10M
log() { echo "=== $(date '+%F %T') $*"; }

log "waiting for seed-43 runs of episodes ${EPISODES[*]} (PC2 results arrive via logs/sync_pc2.sh)"
while true; do
  missing=()
  for ep in "${EPISODES[@]}"; do
    tsv="$RES/curve_evaluation_$(printf %03d "$ep")_seed43.tsv"
    n=$(( $( [[ -f "$tsv" ]] && wc -l < "$tsv" || echo 1 ) - 1 ))
    (( n >= CHECKPOINTS_PER_RUN )) || missing+=("$ep:$n")
  done
  (( ${#missing[@]} == 0 )) && break
  sleep 900
done
sleep 120  # let a sync in progress finish copying its checkpoints
log "all seed-43 runs evaluated"

# Publish the producing code: commit v2d_track3, pull it into video_to_data, merge GitHub, push.
cd "$ROOT"
git add scripts config README.md
git diff --cached --quiet || git commit -q -m "Second-seed runs and v2 submission: choose each episode's checkpoint over both seeds" \
  || { log "FAILED commit v2d_track3"; exit 1; }
cd "$REPO"
git subtree pull -q --prefix=v2d_track3 "$ROOT" master -m "Update Track 3 pipeline (v2d_track3): second-seed runs, v2 submission" \
  || { log "FAILED subtree pull"; exit 1; }
git pull -q --no-rebase --no-edit origin blackwell-sm120 || { git merge --abort 2>/dev/null; log "FAILED merging GitHub changes; not submitted"; exit 1; }
git push -q origin blackwell-sm120 || { log "FAILED push; not submitted"; exit 1; }
SHA=$(git rev-parse HEAD)
URL=$(git remote get-url origin | sed 's#\.git$##')/commit/$SHA
log "COMMIT_URL $URL"

"$ROOT/.venv/bin/python" "$ROOT/scripts/prepare_submission.py" --runs full250 seed43 --out "$OUT" \
  | tee "$OUT.selection.txt" || { log "FAILED prepare"; exit 1; }
changed=$(grep -c ' seed43 ' "$OUT.selection.txt")
log "episodes whose checkpoint now comes from seed 43: $changed"
(( changed > 0 )) || { log "identical to v1; not submitted (saves a submission)"; exit 0; }
cd "$KIT"
.venv/bin/python tools/pack_submission.py --track track_3 --results "$OUT/rollouts" --meshes "$OUT/meshes" \
  --code-commit "$URL" -o "$OUT/track3_submission.parquet" || { log "FAILED pack"; exit 1; }
MSG="v2: best checkpoint per episode over two seeds (42, 43); commit ${SHA:0:8}"
.venv/bin/python submit/v2d_submit.py "$OUT/track3_submission.parquet" --track track_3 -m "$MSG" --dry-run \
  || { log "FAILED dry run; not submitted"; exit 1; }
log "dry run passed; submitting"
.venv/bin/python submit/v2d_submit.py "$OUT/track3_submission.parquet" --track track_3 -m "$MSG" \
  --receipt "$OUT/track3_submission.receipt.json" --wait || { log "FAILED submit"; exit 1; }
log "submitted; receipt $OUT/track3_submission.receipt.json"
