#!/usr/bin/env bash
# PC2: continue public episode 0 (1x, scale 1.2, seed 42) from 250M to 400M steps, scoring every
# 10M checkpoint, to test whether longer unassisted training (VOC is 0 from ~138M) helps.
cd ~/Documents/GitHub/v2d_track3
while ps -eo args | grep -qE "^bash .*pc2_resume_014_seed44"; do sleep 60; done
TOTAL_STEPS=400003072 TRAIN_ARGS="training.resume=true training.checkpoint_path=/data/v2d_track3/outputs/public_000_resume250/state_250003456.safetensors" \
  exec scripts/train_batch.sh public ext400 0
