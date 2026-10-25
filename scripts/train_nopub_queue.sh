#!/usr/bin/env bash
# Train evaluation episodes one after another on the reconstruction without public meshes (2026-10-24
# redo). Spoon episodes use their izz1e3 variant (spoon long-axis inertia 0.001) when it exists.
# WORLDS / REPLAY / SEED / CUDA_COMPAT pass through to train_episode.sh.
#   setsid nohup scripts/train_nopub_queue.sh nopub 20 25 28 30 > logs/train_nopub_pc1.log 2>&1 &
cd "$(dirname "$0")/.."
RUN=$1; shift
M="$(readlink -f motion)/processed"
for ep in "$@"; do
  seq=t3_evaluation_$(printf %06d "$ep")
  if [[ -d "$M/sequence_id=${seq}_izz1e3" ]]; then export MOTION_SEQ=${seq}_izz1e3; else unset MOTION_SEQ; fi
  echo "=== $(date '+%F %T') episode $ep motion ${MOTION_SEQ:-$seq}"
  scripts/train_batch.sh evaluation "$RUN" "$ep"
done
echo "=== queue done $(date '+%F %T')"
