#!/usr/bin/env bash
# Build G1 training references for Track 2 episodes of one tier:
# LeRobot episode -> raw SOMA folder -> soma_to_g1.py retarget -> released support surface.
#
#   scripts/prep_tier.sh tier_1_multiview_caption tier1 [EPISODE ...]   # default: all 30
#
# Output: work/<tag>/motion/whole_body/soma/sequence_id=<seq>/robot_name=g1/data.parquet
#         work/<tag>/motion/whole_body/reconstructed_stage/<seq>_support.usda
set -euo pipefail
TIER=${1:?tier folder, e.g. tier_1_multiview_caption}; TAG=${2:?tag, e.g. tier1}; shift 2
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RG="$ROOT/../robotic_grounding"
DATASET=${DATASET:-$(cd "$ROOT/../../video_to_data_challenge" && pwd)}
TIER_ROOT="$DATASET/track_2/$TIER"
WORK="$ROOT/work/$TAG"
PY="$RG/.venv-retarget/bin/python"
export PYTHONNOUSERSITE=1 LD_LIBRARY_PATH=
EPISODES=("$@"); [[ ${#EPISODES[@]} -gt 0 ]] || EPISODES=($(seq 0 29))
mkdir -p "$WORK/motion/whole_body/reconstructed_stage" "$WORK/logs"
for EP in "${EPISODES[@]}"; do
  SEQ=$("$PY" -c "import json,sys;[print(r['sequence_id']) for r in map(json.loads,open('$TIER_ROOT/meta/episodes_metadata.jsonl')) if r['episode_index']==$EP]")
  OUT="$WORK/motion/whole_body/soma/sequence_id=$SEQ/robot_name=g1/data.parquet"
  cp "$TIER_ROOT/support_surface/${SEQ}_support.usda" "$WORK/motion/whole_body/reconstructed_stage/"
  if [[ -f "$OUT" ]]; then echo "ep $EP: done already"; continue; fi
  "$PY" "$ROOT/scripts/lerobot_to_soma.py" --tier-root "$TIER_ROOT" --episode "$EP" --out "$WORK/soma_raw"
  (cd "$RG" && "$PY" scripts/retarget/soma_to_g1.py "$WORK/soma_raw/$SEQ" --save --motion-root "$WORK/motion") \
    > "$WORK/logs/retarget_$(printf %02d "$EP").log" 2>&1
  echo "ep $EP: $SEQ $(grep -c . "$WORK/logs/retarget_$(printf %02d "$EP").log") log lines"
done
