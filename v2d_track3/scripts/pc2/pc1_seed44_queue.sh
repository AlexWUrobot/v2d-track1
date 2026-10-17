#!/usr/bin/env bash
# Laptop: third-seed (44) runs of 10, 8, 25 once the light-spoon run has finished.
cd /home/lifan/Documents/GitHub/v2d_track3
until grep -q "done evaluation_035_light50g" logs/light_spoon_experiment.log 2>/dev/null; do sleep 120; done
SEED=44 exec scripts/train_batch.sh evaluation seed44 10 8 25
