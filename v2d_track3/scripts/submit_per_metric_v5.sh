#!/usr/bin/env bash
# Once the seed-44 runs are evaluated, redo each per-metric checkpoint selection over every run and
# submit to a competition only if its picks differ from the file last submitted there.
#
#   setsid nohup scripts/submit_per_metric_v5.sh > logs/submit_v5.log 2>&1 &   (WAIT_RUN, RUNS, EPISODES, VERSION override)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$ROOT/../video_to_data"
KIT="$ROOT/../v2d_submission_kit_v2/v2d_submission_kit"
RES="$(readlink -f "$ROOT/results")"
read -ra EPISODES <<< "${EPISODES:-19 20 28 1 30 10 8 25 14}"  # episodes whose WAIT_RUN must be complete
WAIT_RUN=${WAIT_RUN:-seed45}
read -ra RUNS <<< "${RUNS:-full250 seed43 seed44 seed45 light50g}"
log() { echo "=== $(date '+%F %T') $*"; }

log "waiting for $WAIT_RUN runs of episodes ${EPISODES[*]}"
while true; do
  missing=0
  for ep in "${EPISODES[@]}"; do
    tsv="$RES/curve_evaluation_$(printf %03d "$ep")_${WAIT_RUN}.tsv"
    [[ -f "$tsv" && $(($(wc -l < "$tsv") - 1)) -ge 25 ]] || missing=1
  done
  (( missing == 0 )) && break
  sleep 900
done
sleep 120
log "all $WAIT_RUN runs evaluated"

cd "$ROOT"
git add scripts config README.md
git diff --cached --quiet || git commit -q -m "${VERSION:-v5}: per-metric selection over runs ${RUNS[*]}" || { log "FAILED commit"; exit 1; }
cd "$REPO"
git subtree pull -q --prefix=v2d_track3 "$ROOT" master -m "Update Track 3 pipeline (v2d_track3): ${VERSION:-v5} submission" \
  || { log "FAILED subtree pull"; exit 1; }
git pull -q --no-rebase --no-edit origin blackwell-sm120 || { git merge --abort 2>/dev/null; log "FAILED merging GitHub changes"; exit 1; }
git push -q origin blackwell-sm120 || { log "FAILED push"; exit 1; }
SHA=$(git rev-parse HEAD)
URL=$(git remote get-url origin | sed 's#\.git$##')/commit/$SHA
log "COMMIT_URL $URL"

# The checkpoints.json of the newest submission whose receipt includes a given metric.
last_submitted() {
  local metric=$1 receipt
  receipt=$(grep -l "\"$metric\"" "$RES"/submission_*/track3_submission.receipt.json 2>/dev/null | xargs -r ls -t | head -1)
  [[ -n "$receipt" ]] && echo "$(dirname "$receipt")/checkpoints.json"
}

# AUC_METRICS=add_auc,cd_o_cm also uploads CD-O (v2d_submit extracts it from the pose file's meshes)
for spec in "auc ${AUC_METRICS:-add_auc}" "sr spider_sr,maniptrans_sr" "mppe mppe_cm" "rpe rpe_cm"; do
  set -- $spec; SEL=$1; METRICS=${2//,/ }
  OUT="$RES/submission_${VERSION:-v5}_$SEL"
  # Look up the last submitted picks BEFORE prepare_submission clears $OUT (which may hold them).
  prev=$(last_submitted "${METRICS%% *}")
  [[ -n "$prev" ]] && cp "$prev" "$RES/prev_${SEL}_checkpoints.json" && prev="$RES/prev_${SEL}_checkpoints.json"
  "$ROOT/.venv/bin/python" "$ROOT/scripts/prepare_submission.py" --runs "${RUNS[@]}" --select "$SEL" --out "$OUT" \
    > "$OUT.selection.txt" || { log "FAILED prepare $SEL"; continue; }
  changed=$("$ROOT/.venv/bin/python" -c "
import json, sys
a = json.load(open('$OUT/checkpoints.json')); b = json.load(open('$prev')) if '$prev' else {}
print(sum(a[k] != b.get(k) for k in a))")
  log "$SEL ($METRICS): $changed episode pick(s) differ from the last submission ($prev)"
  (( changed > 0 )) || continue
  cd "$KIT"
  .venv/bin/python tools/pack_submission.py --track track_3 --results "$OUT/rollouts" --meshes "$OUT/meshes" \
    --code-commit "$URL" -o "$OUT/track3_submission.parquet" | tail -1 || { log "FAILED pack $SEL"; cd "$ROOT"; continue; }
  MSG="${VERSION:-v5}-$SEL: per-episode $SEL selection over runs ${RUNS[*]}; commit ${SHA:0:8}"
  if .venv/bin/python submit/v2d_submit.py "$OUT/track3_submission.parquet" --track track_3 --only $METRICS -m "$MSG" --dry-run; then
    .venv/bin/python submit/v2d_submit.py "$OUT/track3_submission.parquet" --track track_3 --only $METRICS -m "$MSG" \
      --receipt "$OUT/track3_submission.receipt.json" --wait || log "FAILED submit $SEL"
  else
    log "FAILED dry run $SEL"
  fi
  cd "$ROOT"
done
log "done"
