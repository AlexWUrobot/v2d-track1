#!/usr/bin/env bash
# Train spoon episodes on their izz1e3 motion variant (spoon long-axis inertia 0.001, see make_mass_variant.py)
# one after another:  setsid nohup scripts/pc2/izz_queue.sh 37 32 16 15 > logs/izz_queue.log 2>&1 &
cd "$(dirname "$0")/../.."
for ep in "$@"; do
  MOTION_SEQ=t3_evaluation_$(printf %06d "$ep")_izz1e3 scripts/train_batch.sh evaluation izz1e3 "$ep"
done
