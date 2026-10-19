#!/usr/bin/env bash
# Train and checkpoint-evaluate a list of episodes one after another (single GPU).
#   setsid nohup scripts/train_batch.sh evaluation full250 37 38 15 ... > logs/train_batch.log 2>&1 &
# Per episode: 250M FlashSAC steps (the validated schedule; 100M is too short for the VOC
# curriculum), a checkpoint every 10M, each evaluated by watch_checkpoints.sh as it appears.
# A run that stops early (non-zero exit, e.g. SIGTERM) is resumed from its latest state checkpoint,
# up to 3 times, instead of being counted as done. Extra args go to train_episode.sh via TRAIN_ARGS.
set -uo pipefail
SPLIT=$1; RUN=$2; shift 2
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOTAL=${TOTAL_STEPS:-250003456}
for ep in "$@"; do
  TAG="${SPLIT}_$(printf %03d "$ep")_${RUN}"
  OUT="$(readlink -f "$ROOT/outputs")/${TAG}"
  echo "=== $(date '+%F %T') train $TAG"
  resume=(); extra=${TRAIN_ARGS:-}
  for attempt in 1 2 3 4; do
    "$ROOT/scripts/train_episode.sh" "$SPLIT" "$ep" "$RUN" training.total_environment_steps="$TOTAL" \
      training.checkpoint.save_interval_environment_steps=10000384 $extra "${resume[@]}" \
      || { echo "FAILED to start $TAG"; break; }
    "$ROOT/scripts/watch_checkpoints.sh" "$SPLIT" "$ep" "$RUN" >> "$ROOT/logs/watch_${TAG}.log" 2>&1
    code=$(docker inspect -f '{{.State.ExitCode}}' "t3_${TAG}" 2>/dev/null)
    [[ "$code" == 0 ]] && break
    state=$(ls "$OUT"/state_*.safetensors 2>/dev/null | sort -t_ -k2 -n | tail -1)
    if [[ -z "$state" || $attempt == 4 ]]; then echo "FAILED $TAG (train exit ${code:-?}, no resume left)"; break; fi
    echo "=== $(date '+%F %T') $TAG stopped early (exit ${code:-?}); resuming from $(basename "$state")"
    cp "$OUT/train.log" "$OUT/train_attempt${attempt}.log"
    resume=(training.resume=true training.checkpoint_path="$state")
    extra=$(tr ' ' '\n' <<< "$extra" | grep -vE '^training\.(resume|checkpoint_path)=' | tr '\n' ' ')
  done
  echo "=== $(date '+%F %T') done $TAG (train exit ${code:-?})"
done
echo "=== batch done $(date '+%F %T')"
