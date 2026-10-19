#!/usr/bin/env bash
# Every 30 min, copy PC2's checkpoints, curves and logs back here (for selection, GT scoring, packing).
# -u: never replace a file that is newer here (runs resumed on this laptop extend PC2's copies).
PC2=wendy@192.168.0.160
while true; do
  rsync -au "$PC2:/data/v2d_track3/outputs/evaluation_*" "$PC2:/data/v2d_track3/outputs/public_*" /data/v2d_track3/outputs/ 2>/dev/null
  rsync -au --exclude 'hydra_*' "$PC2:/data/v2d_track3/results/curve_evaluation_*" "$PC2:/data/v2d_track3/results/curve_public_*" /data/v2d_track3/results/ 2>/dev/null
  rsync -au "$PC2:Documents/GitHub/v2d_track3/logs/train_batch_*pc2.log" "$PC2:Documents/GitHub/v2d_track3/logs/pc2_experiment.log" \
    "$PC2:Documents/GitHub/v2d_track3/logs/watch_public_000_slow05.log" /home/lifan/Documents/GitHub/v2d_track3/logs/ 2>/dev/null
  echo "$(date '+%F %T') synced"
  sleep 1800
done
