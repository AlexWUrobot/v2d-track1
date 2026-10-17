#!/usr/bin/env bash
# Laptop share after rebalancing (episode 3 moved to PC2): finish 32, then 19.
cd /home/lifan/Documents/GitHub/v2d_track3
docker wait t3_evaluation_032_seed43 >/dev/null 2>&1
while ps -eo args | grep -q "^bash .*watch_checkpoints.sh evaluation 32 seed43"; do sleep 30; done
echo "=== $(date '+%F %T') done evaluation_032_seed43"
SEED=43 exec scripts/train_batch.sh evaluation seed43 19
