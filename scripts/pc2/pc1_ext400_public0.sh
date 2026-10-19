#!/usr/bin/env bash
# Laptop: continue public episode 0 (1x, scale 1.2, seed 42) from 250M to 400M, scoring every
# checkpoint against ground truth. Moved here from PC2, whose GPU is now shared with other work
# (maestro-curobo / maestro-graspgen containers, ~5.4 GB) and runs out of memory.
cd /home/lifan/Documents/GitHub/v2d_track3
docker wait t3_public_000_scale10 >/dev/null 2>&1
while ps -eo args | grep -q "^bash .*watch_checkpoints.sh public 0 scale10"; do sleep 30; done
rm -rf /data/v2d_track3/outputs/public_000_ext400 /data/v2d_track3/results/curve_public_000_ext400*
TOTAL_STEPS=400003072 TRAIN_ARGS="training.resume=true training.checkpoint_path=/data/v2d_track3/outputs/public_000_resume250/state_250003456.safetensors" \
  exec scripts/train_batch.sh public ext400 0
