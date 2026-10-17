#!/usr/bin/env bash
# Laptop, after its seed-43 queue (32, 19): episode 35 with a realistic 50 g spoon instead of the
# 0.3 kg placeholder, to test whether the spoon's mass is why no policy ever lifts it.
cd /home/lifan/Documents/GitHub/v2d_track3
while ps -eo args | grep -qE "^bash .*(pc1_seed43_queue2|train_batch.sh evaluation seed43)"; do sleep 60; done
echo "=== $(date '+%F %T') start light-spoon experiment"
MOTION_SEQ=t3_evaluation_000035_light50g SEED=42 exec scripts/train_batch.sh evaluation light50g 35
