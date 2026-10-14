#!/usr/bin/env bash
# Runs ON PC2: after its evaluation queue ends, train public episode 0 at 0.5x playback (one control
# step per video frame) for comparison with the 1x run on the main PC (best GT AUC 0.624).
cd ~/Documents/GitHub/v2d_track3
while pgrep -f "train_batch.sh evaluation" >/dev/null; do sleep 60; done
echo "=== $(date '+%F %T') start public_000_slow05"
SPEED=0.5 FPS=$(scripts/playback_fps.py 373 0.5) SUBSTEPS=10 scripts/train_episode.sh public 0 slow05 \
  training.total_environment_steps=250003456 training.checkpoint.save_interval_environment_steps=10000384
scripts/watch_checkpoints.sh public 0 slow05 > logs/watch_public_000_slow05.log 2>&1
echo "=== $(date '+%F %T') done public_000_slow05"
