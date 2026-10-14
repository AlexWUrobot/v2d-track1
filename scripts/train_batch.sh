#!/usr/bin/env bash
# Train and checkpoint-evaluate a list of episodes one after another (single GPU).
#   setsid nohup scripts/train_batch.sh evaluation full250 37 38 15 ... > logs/train_batch.log 2>&1 &
# Per episode: 250M FlashSAC steps (the validated schedule; 100M is too short for the VOC
# curriculum), a checkpoint every 10M, each evaluated by watch_checkpoints.sh as it appears.
set -uo pipefail
SPLIT=$1; RUN=$2; shift 2
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for ep in "$@"; do
  TAG="${SPLIT}_$(printf %03d "$ep")_${RUN}"
  echo "=== $(date '+%F %T') train $TAG"
  "$ROOT/scripts/train_episode.sh" "$SPLIT" "$ep" "$RUN" training.total_environment_steps=250003456 \
    training.checkpoint.save_interval_environment_steps=10000384 || { echo "FAILED to start $TAG"; continue; }
  "$ROOT/scripts/watch_checkpoints.sh" "$SPLIT" "$ep" "$RUN" > "$ROOT/logs/watch_${TAG}.log" 2>&1
  code=$(docker inspect -f '{{.State.ExitCode}}' "t3_${TAG}" 2>/dev/null)
  echo "=== $(date '+%F %T') done $TAG (train exit ${code:-?})"
done
echo "=== batch done $(date '+%F %T')"
