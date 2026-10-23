#!/usr/bin/env bash
# Resume episode 14 seed 44 from its 110M checkpoint: the run was stopped by SIGTERM (exit 143) at
# 117M on 2026-10-17 17:27 and the queue moved on.
cd ~/Documents/GitHub/v2d_track3
L=/data/v2d_track3/outputs/evaluation_014_seed44
cp $L/train.log $L/train_part1_0-117M.log
SEED=44 scripts/train_episode.sh evaluation 14 seed44 training.total_environment_steps=250003456 \
  training.checkpoint.save_interval_environment_steps=10000384 training.resume=true \
  training.checkpoint_path=$L/state_110004224.safetensors
scripts/watch_checkpoints.sh evaluation 14 seed44 >> logs/watch_evaluation_014_seed44.log 2>&1
echo "=== $(date '+%F %T') done evaluation_014_seed44 (resumed; train exit $(docker inspect -f '{{.State.ExitCode}}' t3_evaluation_014_seed44))"
