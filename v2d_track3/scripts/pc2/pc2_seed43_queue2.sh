#!/usr/bin/env bash
# PC2 share after rebalancing: episode 3 (moved from the laptop) once 36/5/33/20 are done.
cd ~/Documents/GitHub/v2d_track3
while ps -eo args | grep -q "^bash .*train_batch.sh evaluation seed43"; do sleep 60; done
SEED=43 exec scripts/train_batch.sh evaluation seed43 3
