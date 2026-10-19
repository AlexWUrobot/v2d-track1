#!/usr/bin/env bash
# Laptop, after the 400M extension run: finish episode 14 seed 44 from its 110M checkpoint (its
# run on PC2 was stopped at 117M, and the resume there ran out of GPU memory next to other work).
cd /home/lifan/Documents/GitHub/v2d_track3
until grep -q "=== batch done" logs/train_batch_ext400_pc1.log 2>/dev/null; do sleep 120; done
L=/data/v2d_track3/outputs/evaluation_014_seed44
cp $L/train.log $L/train_pc2_0-117M.log 2>/dev/null
SEED=44 TRAIN_ARGS="training.resume=true training.checkpoint_path=$L/state_110004224.safetensors" \
  exec scripts/train_batch.sh evaluation seed44 14
