#!/usr/bin/env bash
# Seed-43 second runs on the main laptop: start after episode 5 and the v1 submission job end.
cd /home/lifan/Documents/GitHub/v2d_track3
while kill -0 1887769 2>/dev/null; do sleep 60; done
echo "=== $(date '+%F %T') v1 submission job finished: $(grep -E '^=== .*(submitted|FAILED)' logs/submit_v1.log | tail -1)"
SEED=43 exec scripts/train_batch.sh evaluation seed43 32 19 3
