#!/usr/bin/env bash
# Laptop: after its seed-44 queue, train public episode 0 retargeted at mano_to_robot_scale 1.0
# (fingertips closer to the pot) and score each checkpoint against ground truth; compare with the
# scale-1.2 run (best GT AUC 0.624).
cd /home/lifan/Documents/GitHub/v2d_track3
until grep -q "=== batch done" logs/train_batch_seed44_pc1.log 2>/dev/null; do sleep 120; done
MOTION_SEQ=t3_public_000000_scale10 SEED=42 exec scripts/train_batch.sh public scale10 0
