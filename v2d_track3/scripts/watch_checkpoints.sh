#!/usr/bin/env bash
# Evaluate each new policy checkpoint of a public-episode run and score it against ground truth,
# building a learning curve. Exits once training has finished and every checkpoint is scored.
#
#   setsid nohup scripts/watch_checkpoints.sh public 0 budget > logs/watch.log 2>&1 &
#   -> results/curve_public_000_budget.tsv (steps, AUC, SP-SR, MP-SR, RPE_cm, MPPE_cm)
# Public episodes are scored against ground truth; evaluation episodes against our own
# reconstruction (the rollout's reference), the only signal available for choosing a checkpoint.
set -uo pipefail
SPLIT=$1; EP=$2; RUN=$3
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${SPLIT}_$(printf %03d "$EP")_${RUN}"
OUT="$(readlink -f "$ROOT/outputs")/${TAG}"
RES="$(readlink -f "$ROOT/results")/curve_${TAG}"
TSV="$RES.tsv"
PY="$ROOT/.venv/bin/python"; [[ -x "$PY" ]] || PY=python3  # second PC has no project venv
mkdir -p "$RES"
[[ -f "$TSV" ]] || printf 'steps\tAUC\tSP-SR\tMP-SR\tRPE_cm\tMPPE_cm\n' > "$TSV"

score_one() {
  local ck=$1 n=$2
  "$ROOT/scripts/flash.sh" exec python scripts/evaluate_policy.py evaluation.checkpoint="$ck" \
    evaluation.world_count=1 evaluation.reset_mode=explicit \
    evaluation.metrics_output="$RES/$n.metrics.json" evaluation.object_trajectories_output="$RES/$n.parquet" \
    hydra.run.dir="$RES/hydra_$n" logging.mode=disabled > "$RES/$n.eval.log" 2>&1 || return 1
  if [[ "$SPLIT" == public && -x "$ROOT/.venv/bin/python" ]]; then
    (cd "$ROOT/scripts" && "$ROOT/.venv/bin/python" score_rollout.py --episode "$EP" --rollout "$RES/$n.parquet") \
      > "$RES/$n.json" || return 1
    "$ROOT/.venv/bin/python" -c "
import json; d = json.load(open('$RES/$n.json'))['policy']
print('\t'.join(['$n'] + [str(d[k]) for k in ('AUC', 'SP-SR', 'MP-SR', 'RPE_cm', 'MPPE_cm')]))" >> "$TSV"
  else
    # No ground truth (or, on the second PC, no venv to score it with; scripts/score_curve.py does it
    # afterwards on the main PC): record how well the rollout tracks our reconstruction (the evaluator's own
    # metrics against the reference), which is what checkpoint selection uses.
    cp "$RES/$n.metrics.json" "$RES/$n.json"
    "$PY" -c "
import json; m = json.load(open('$RES/$n.json'))['metrics']
print('\t'.join(['$n'] + [str(round(m[k], 4)) for k in ('add_auc', 'spider_sr_uncentered', 'maniptrans_sr', 'relative_position_error_cm', 'mean_per_point_error_cm')]))" >> "$TSV"
  fi
}

while true; do
  for ck in $(ls "$OUT"/policy_*.safetensors 2>/dev/null | sort -t_ -k2 -n); do
    n=$(basename "$ck" .safetensors | cut -d_ -f2)
    [[ -s "$RES/$n.json" ]] && continue
    sleep 30  # let the trainer finish writing
    score_one "$ck" "$n" || echo "evaluation of $ck failed (see $RES/$n.eval.log)"
  done
  if ! docker ps -q -f "name=^t3_${TAG}$" | grep -q .; then
    pending=0
    for ck in "$OUT"/policy_*.safetensors; do
      [[ -e "$ck" ]] || continue
      n=$(basename "$ck" .safetensors | cut -d_ -f2)
      [[ -s "$RES/$n.json" ]] || pending=1
    done
    [[ $pending == 0 ]] && break
  fi
  sleep 60
done
echo "=== curve done $(date +%T)"
cat "$TSV"
