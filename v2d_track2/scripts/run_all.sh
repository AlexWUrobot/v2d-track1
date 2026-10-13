#!/usr/bin/env bash
# Unattended Tiers 1 and 2: retarget -> train -> evaluate, each step skipping finished work.
#
#   setsid nohup scripts/run_all.sh > work/run_all.log 2>&1 &
#   tail -f work/run_all.log
#
# STEPS (training budget per episode) defaults to 96M: ~1.8 h/episode, ~2.3 days per tier on an RTX 5070.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export STEPS=${STEPS:-96000000}
for spec in tier_1_multiview_caption:tier1 tier_2_synthetic_noise:tier2; do
  TIER=${spec%%:*}; TAG=${spec##*:}
  echo "=== $(date '+%F %T') $TAG: retarget"
  scripts/prep_tier.sh "$TIER" "$TAG" >> "work/prep_$TAG.log" 2>&1
  echo "=== $(date '+%F %T') $TAG: train"
  scripts/train_tier.sh "$TAG"
  echo "=== $(date '+%F %T') $TAG: evaluate"
  scripts/eval_tier.sh "$TAG" | tee "work/scores_$TAG.txt"
done
echo "=== $(date '+%F %T') all done"
