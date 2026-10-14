#!/usr/bin/env bash
# This PC's share after the split with PC2: wait for episode 38 (training + its checkpoint watcher), then 7 more.
cd /home/lifan/Documents/GitHub/v2d_track3
docker wait t3_evaluation_038_full250 >/dev/null 2>&1
while pgrep -f "watch_checkpoints.sh evaluation 38 full250" >/dev/null; do sleep 30; done
echo "=== $(date '+%F %T') done evaluation_038_full250"
exec scripts/train_batch.sh evaluation full250 25 32 33 6 8 36 5
