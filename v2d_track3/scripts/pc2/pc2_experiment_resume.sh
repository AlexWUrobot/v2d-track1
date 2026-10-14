#!/usr/bin/env bash
# Resume the 0.5x public episode 0 run from its 240M checkpoint after the PC2 reboot (2026-10-14 12:40).
cd ~/Documents/GitHub/v2d_track3
echo "=== $(date "+%F %T") resume public_000_slow05 from 240M"
SPEED=0.5 FPS=$(scripts/playback_fps.py 373 0.5) SUBSTEPS=10 scripts/train_episode.sh public 0 slow05 \
  training.total_environment_steps=250003456 training.checkpoint.save_interval_environment_steps=10000384 \
  training.resume=true training.checkpoint_path=/data/v2d_track3/outputs/public_000_slow05/state_240009216.safetensors
scripts/watch_checkpoints.sh public 0 slow05 >> logs/watch_public_000_slow05.log 2>&1
echo "=== $(date "+%F %T") done public_000_slow05"
