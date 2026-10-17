#!/usr/bin/env bash
# Evaluate a run's final policies REPEATS times each (evaluation is not deterministic), to compare
# seeds by their mean tracking of the policy's own input. Run 1 also keeps its trajectory parquet,
# so the chosen policy's submission file is an unselected (first) run, not the luckiest one.
#
#   REPEATS=5 scripts/rep_eval.sh tier1 train_s43 3 20 18 ...
# Output: work/<tag>/rep/<run>/epNN_rR.json and epNN_r1.parquet
set -euo pipefail
TAG=${1:?tag}; RUN=${2:?run folder}; shift 2
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FLASH="$ROOT/../robotic_grounding/flash_chord"
KIT=${KIT:-$(cd "$ROOT/../../v2d_submission_kit" && pwd)}
STEPS=${STEPS:-96000000}
OUT="$ROOT/work/$TAG/rep/$RUN"
mkdir -p "$OUT"
source "$FLASH/host_env.sh"
cd "$FLASH"
for EP in "$@"; do
  E=$(printf %02d "$EP")
  CKPT="$ROOT/work/$TAG/$RUN/ep$E/policy_${STEPS}.safetensors"
  [[ -f "$CKPT" ]] || { echo "ep $EP: no $CKPT"; continue; }
  for R in $(seq 1 "${REPEATS:-5}"); do
    J="$OUT/ep${E}_r$R.json"
    [[ -f "$J" ]] && continue
    TRAJ=(); [[ $R == 1 ]] && TRAJ=("evaluation.object_trajectories_output=$OUT/ep${E}_r1.parquet")
    python "$KIT/flash_chord/scripts/evaluate_policy.py" "evaluation.checkpoint=$CKPT" evaluation.world_count=1 \
      evaluation.reset_mode=explicit "evaluation.metrics_output=$J" "${TRAJ[@]}" \
      "hydra.run.dir=$OUT/hydra" logging.mode=disabled > "$OUT/last.log" 2>&1 || echo "failed: $J"
  done
  echo "$(date +%T) ep $EP done"
done
