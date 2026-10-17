#!/usr/bin/env bash
# After the light-spoon run (episode 35, 50 g spoon) finishes: report whether the spoon is ever
# lifted, then redo the AUC and MPPE selections with its checkpoints as extra candidates for
# episode 35 and submit only to a competition whose selection actually changes.
#
#   setsid nohup scripts/submit_light_spoon_when_ready.sh > logs/submit_light_spoon.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$ROOT/../video_to_data"
KIT="$ROOT/../v2d_submission_kit_v2/v2d_submission_kit"
RES="$(readlink -f "$ROOT/results")"
log() { echo "=== $(date '+%F %T') $*"; }

log "waiting for evaluation_035_light50g"
until grep -q "done evaluation_035_light50g" "$ROOT/logs/light_spoon_experiment.log" 2>/dev/null; do sleep 300; done
"$ROOT/.venv/bin/python" - "$RES/curve_evaluation_035_light50g" <<'E'
import glob, sys
import numpy as np, pyarrow.parquet as pq
lifts = []
for f in sorted(glob.glob(sys.argv[1] + "/*.parquet"), key=lambda p: int(p.split("/")[-1].split(".")[0])):
    t = pq.read_table(f).to_pandas()
    t = t[t.environment_id == t.environment_id.min()].sort_values("reference_frame")
    z = t["achieved_position_z"].to_numpy()
    lifts.append((int(f.split("/")[-1].split(".")[0]) // 1_000_000, (z.max() - z[0]) * 100))
print("light-spoon max lift above start per checkpoint (M steps, cm):", [(s, round(l, 1)) for s, l in lifts])
print("VERDICT:", "spoon lifted (>3 cm) in some checkpoint" if max(l for _, l in lifts) > 3 else "spoon never lifted")
E

git -C "$REPO" fetch -q origin
SHA=$(git -C "$REPO" rev-parse HEAD)
git -C "$REPO" merge-base --is-ancestor "$SHA" origin/blackwell-sm120 || { log "HEAD not on GitHub; not submitted"; exit 1; }
URL=$(git -C "$REPO" remote get-url origin | sed 's#\.git$##')/commit/$SHA

for spec in "auc add_auc" "mppe mppe_cm"; do
  set -- $spec; SEL=$1; METRIC=$2
  base="$RES/light_${SEL}_base.txt"; new="$RES/light_${SEL}_with.txt"
  "$ROOT/.venv/bin/python" "$ROOT/scripts/prepare_submission.py" --runs full250 seed43 --select "$SEL" --out "$RES/tmp_light_base" > "$base"
  OUT="$RES/submission_v3_light_${SEL}"
  "$ROOT/.venv/bin/python" "$ROOT/scripts/prepare_submission.py" --runs full250 seed43 light50g --select "$SEL" --out "$OUT" > "$new"
  if diff -q <(grep "episode  35" "$base") <(grep "episode  35" "$new") >/dev/null; then
    log "$SEL: episode 35 pick unchanged by the light-spoon run; nothing submitted"; continue
  fi
  log "$SEL: episode 35 now $(grep 'episode  35' "$new")"
  cd "$KIT"
  .venv/bin/python tools/pack_submission.py --track track_3 --results "$OUT/rollouts" --meshes "$OUT/meshes" \
    --code-commit "$URL" -o "$OUT/track3_submission.parquet" | tail -1 || { log "FAILED pack $SEL"; continue; }
  MSG="v3-$SEL: $SEL selection incl. 50 g-spoon run for episode 35; commit ${SHA:0:8}"
  .venv/bin/python submit/v2d_submit.py "$OUT/track3_submission.parquet" --track track_3 --only "$METRIC" -m "$MSG" --dry-run \
    || { log "FAILED dry run $SEL"; continue; }
  .venv/bin/python submit/v2d_submit.py "$OUT/track3_submission.parquet" --track track_3 --only "$METRIC" -m "$MSG" \
    --receipt "$OUT/track3_submission.receipt.json" --wait || log "FAILED submit $SEL"
  cd "$ROOT"
done
rm -rf "$RES/tmp_light_base"
log "done"
