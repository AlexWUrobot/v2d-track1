#!/usr/bin/env bash
# After the resumed episode 14 seed-44 run is fully evaluated (synced from PC2), rerun the
# per-metric selection; it submits only to competitions whose picks change.
cd /home/lifan/Documents/GitHub/v2d_track3
EPISODES="14" exec scripts/submit_per_metric_when_ready.sh
