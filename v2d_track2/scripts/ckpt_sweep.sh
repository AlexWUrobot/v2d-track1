#!/usr/bin/env bash
# Evaluate every saved checkpoint of every trained episode REPEATS times (evaluation is not
# deterministic), writing work/<tag>/ckpt_eval/epNN_<steps>_rR.json. Safe beside training (~1 GB).
#
#   REPEATS=2 scripts/ckpt_sweep.sh tier1
set -euo pipefail
TAG=${1:?tag}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FLASH="$ROOT/../robotic_grounding/flash_chord"
KIT=${KIT:-$(cd "$ROOT/../../v2d_submission_kit" && pwd)}
OUT="$ROOT/work/$TAG/ckpt_eval"
mkdir -p "$OUT"
source "$FLASH/host_env.sh"
cd "$FLASH"
for DIR in "$ROOT/work/$TAG"/train/ep[0-9][0-9]; do
  EP=${DIR##*/}
  for CKPT in "$DIR"/policy_*.safetensors; do
    S=$(basename "$CKPT" .safetensors); S=${S#policy_}
    for R in $(seq 1 "${REPEATS:-2}"); do
      J="$OUT/${EP}_${S}_r$R.json"
      [[ -f "$J" ]] && continue
      python "$KIT/flash_chord/scripts/evaluate_policy.py" "evaluation.checkpoint=$CKPT" evaluation.world_count=1 \
        evaluation.reset_mode=explicit "evaluation.metrics_output=$J" "hydra.run.dir=$OUT/hydra" \
        logging.mode=disabled > "$OUT/last.log" 2>&1 || echo "failed: $J"
    done
  done
done
