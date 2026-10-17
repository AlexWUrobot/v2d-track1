#!/usr/bin/env bash
# Seed-43 second runs on PC2 after the split with the main laptop (which takes 32, 19, 3).
cd ~/Documents/GitHub/v2d_track3
docker wait t3_evaluation_035_seed43 >/dev/null 2>&1
while ps -eo args | grep -q "^bash .*watch_checkpoints.sh evaluation 35 seed43"; do sleep 30; done
echo "=== $(date "+%F %T") done evaluation_035_seed43"
SEED=43 exec scripts/train_batch.sh evaluation seed43 36 5 33 20
