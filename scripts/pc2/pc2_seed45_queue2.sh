#!/usr/bin/env bash
# PC2 seed-45 share after moving 14 and 25 to the laptop: finish 20, then 28 1 30 10 8 (512 worlds).
cd ~/Documents/GitHub/v2d_track3
docker wait t3_evaluation_020_seed45 >/dev/null 2>&1
while ps -eo args | grep -q "^bash .*watch_checkpoints.sh evaluation 20 seed45"; do sleep 30; done
echo "=== $(date "+%F %T") done evaluation_020_seed45"
WORLDS=512 REPLAY=500000 SEED=45 exec scripts/train_batch.sh evaluation seed45 28 1 30 10 8
