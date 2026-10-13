#!/usr/bin/env bash
# Evaluate each trained Track 2 episode with the submission kit's evaluate_policy.py and
# score the results locally against the clean reference.
#
#   scripts/eval_tier.sh tier1 [EPISODE ...]      # default: every work/tier1/train/epNN
#
# Uses the latest policy_<steps>.safetensors in each episode folder (override with CKPT_STEPS).
# Output: work/<tag>/results/episode_XXXXXX.{parquet,json}, the files pack_submission.py reads.
set -euo pipefail
TAG=${1:?tag, e.g. tier1}; shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FLASH="$ROOT/../robotic_grounding/flash_chord"
KIT=${KIT:-$(cd "$ROOT/../../v2d_submission_kit" && pwd)}
DATASET=${DATASET:-$(cd "$ROOT/../../video_to_data_challenge" && pwd)}
WORK="$ROOT/work/$TAG"
RESULTS="$WORK/results${RUN:+_$RUN}"   # RUN=train_350M -> train dir work/<tag>/train_350M, results_train_350M
mkdir -p "$RESULTS"
EPISODES=("$@")
if [[ ${#EPISODES[@]} -eq 0 ]]; then
  for d in "$WORK"/${RUN:-train}/ep[0-9][0-9]; do EPISODES+=($((10#${d##*/ep}))); done
fi
source "$FLASH/host_env.sh"
for EP in "${EPISODES[@]}"; do
  DIR="$WORK/${RUN:-train}/ep$(printf %02d "$EP")"
  if [[ -n "${CKPT_STEPS:-}" ]]; then CKPT="$DIR/policy_${CKPT_STEPS}.safetensors"
  else CKPT=$(ls "$DIR"/policy_*.safetensors 2>/dev/null | sort -t_ -k2 -n | tail -1 || true); fi
  [[ -f "$CKPT" ]] || { echo "ep $EP: no checkpoint in $DIR"; continue; }
  STEM="$RESULTS/episode_$(printf %06d "$EP")"
  if [[ -f "$STEM.parquet" && "$STEM.parquet" -nt "$CKPT" ]]; then echo "ep $EP: evaluated already"; continue; fi
  echo "ep $EP: $(basename "$CKPT")"
  (cd "$FLASH" && python "$KIT/flash_chord/scripts/evaluate_policy.py" "evaluation.checkpoint=$CKPT" \
     evaluation.world_count=1 evaluation.reset_mode=explicit \
     "evaluation.metrics_output=$STEM.json" "evaluation.object_trajectories_output=$STEM.parquet" \
     "hydra.run.dir=$RESULTS/hydra/$(basename "$STEM")" logging.mode=disabled) > "$STEM.log" 2>&1 \
    || { echo "ep $EP: evaluation failed, see $STEM.log"; continue; }
done
TIER=${TAG%%_*}
[[ "$TIER" =~ ^tier[123]$ ]] || TIER=tier1
"$KIT/.venv/bin/python" "$ROOT/scripts/score_local.py" --kit "$KIT" --dataset-root "$DATASET" \
  --tier "$TIER" --results "$RESULTS" ${FRAME_REFERENCES:+--frame-references "$FRAME_REFERENCES"}
