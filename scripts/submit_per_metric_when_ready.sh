#!/usr/bin/env bash
# Once the seed-44 runs are evaluated, redo each per-metric checkpoint selection over every run and
# submit to a competition only if its picks differ from the file last submitted there.
#
#   setsid nohup scripts/submit_per_metric_when_ready.sh > logs/submit_v4.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$ROOT/../video_to_data"
KIT="$ROOT/../v2d_submission_kit_v2/v2d_submission_kit"
RES="$(readlink -f "$ROOT/results")"
read -ra EPISODES <<< "${EPISODES:-19 20 14 30 28 1 10 8 25}"  # override, e.g. EPISODES="19 20"
RUNS=(full250 seed43 seed44 light50g)
log() { echo "=== $(date '+%F %T') $*"; }

log "waiting for seed-44 runs of episodes ${EPISODES[*]}"
while true; do
  missing=0
  for ep in "${EPISODES[@]}"; do
    tsv="$RES/curve_evaluation_$(printf %03d "$ep")_seed44.tsv"
    [[ -f "$tsv" && $(($(wc -l < "$tsv") - 1)) -ge 25 ]] || missing=1
  done
  (( missing == 0 )) && break
  sleep 900
done
sleep 120
log "all seed-44 runs evaluated"

cd "$REPO"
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

for spec in "auc add_auc" "sr spider_sr,maniptrans_sr" "mppe mppe_cm" "rpe rpe_cm"; do
  set -- $spec; SEL=$1; METRICS=${2//,/ }
  OUT="$RES/submission_v4_$SEL"
  "$ROOT/.venv/bin/python" "$ROOT/scripts/prepare_submission.py" --runs "${RUNS[@]}" --select "$SEL" --out "$OUT" \
    > "$OUT.selection.txt" || { log "FAILED prepare $SEL"; continue; }
  prev=$(last_submitted "${METRICS%% *}")
  changed=$("$ROOT/.venv/bin/python" -c "
import json, sys
a = json.load(open('$OUT/checkpoints.json')); b = json.load(open('$prev')) if '$prev' else {}
print(sum(a[k] != b.get(k) for k in a))")
  log "$SEL ($METRICS): $changed episode pick(s) differ from the last submission ($prev)"
  (( changed > 0 )) || continue
  cd "$KIT"
  .venv/bin/python tools/pack_submission.py --track track_3 --results "$OUT/rollouts" --meshes "$OUT/meshes" \
    --code-commit "$URL" -o "$OUT/track3_submission.parquet" | tail -1 || { log "FAILED pack $SEL"; cd "$ROOT"; continue; }
  MSG="v4-$SEL: per-episode $SEL selection over seeds 42/43/44; commit ${SHA:0:8}"
  if .venv/bin/python submit/v2d_submit.py "$OUT/track3_submission.parquet" --track track_3 --only $METRICS -m "$MSG" --dry-run; then
    .venv/bin/python submit/v2d_submit.py "$OUT/track3_submission.parquet" --track track_3 --only $METRICS -m "$MSG" \
      --receipt "$OUT/track3_submission.receipt.json" --wait || log "FAILED submit $SEL"
  else
    log "FAILED dry run $SEL"
  fi
  cd "$ROOT"
done
log "done"
