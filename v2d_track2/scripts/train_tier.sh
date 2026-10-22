#!/usr/bin/env bash
# Train one G1 FlashSAC policy per Track 2 episode, one after another, on a single 12 GB GPU.
#
#   scripts/train_tier.sh tier1 [EPISODE ...]          # default: all 30
#   STEPS=48005120 scripts/train_tier.sh tier1 0 1 2   # override the budget
#
# Stock recipe: 2048 worlds, 10M replay, 350M steps (48 GB GPU, ~6 h/episode here).
# 12 GB (RTX 5070): 1024 worlds + 1M replay fits (~8.8 GB); 2048 worlds runs out of memory.
# STEPS must be a multiple of WORLDS; the curriculum is rescaled to it (see THRESHOLDS below).
# Ground-only episodes ship an empty support stage,
# which FlashCHORD rejects, so they train with scene.support=false.
# Output: work/<tag>/${RUN:-train}/ep<NN>/policy_<STEPS>.safetensors (+ train.log); CKPTS checkpoints per run (default 4).
# EXTRA_OVERRIDES: more Hydra overrides, e.g. objective weights for every curriculum stage.
set -euo pipefail
TAG=${1:?tag, e.g. tier1}; shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FLASH="$ROOT/../robotic_grounding/flash_chord"
WORK="$ROOT/work/$TAG"
WORLDS=${WORLDS:-1024}
STEPS=${STEPS:-24002560}
REPLAY=${REPLAY:-1000448}
SEED=${SEED:-42}
(( STEPS % WORLDS == 0 )) || { echo "STEPS ($STEPS) must be a multiple of WORLDS ($WORLDS)" >&2; exit 2; }
EPISODES=("$@"); [[ ${#EPISODES[@]} -gt 0 ]] || EPISODES=($(seq 0 29))
# The recon_body_flash_sac curriculum thresholds are absolute steps for the 350M budget (VOC object
# assistance 1.0 until 35M, off from 60%). Rescale them to STEPS with the same stage fractions, or a
# short run never leaves the fully assisted first stage and fails once evaluation turns VOC off.
THRESHOLDS=$(python3 -c "
f=[0.1,0.2,0.3,0.4,0.5,0.6,0.825,0.875]
print('[' + ','.join(str(round($STEPS*x/$WORLDS)*$WORLDS) for x in f) + ',$STEPS]')")
source "$FLASH/host_env.sh"
cd "$FLASH"
for EP in "${EPISODES[@]}"; do
  SEQ=$(python -c "import json,glob;[print(json.load(open(p))['sequence_id']) for p in glob.glob('$WORK/soma_raw/*/episode.json') if json.load(open(p))['episode_index']==$EP]")
  PARQUET="$WORK/motion/whole_body/soma/sequence_id=$SEQ/robot_name=g1/data.parquet"
  SUPPORT="$WORK/motion/whole_body/reconstructed_stage/${SEQ}_support.usda"
  OUT="$WORK/${RUN:-train}/ep$(printf %02d "$EP")"
  [[ -f "$PARQUET" ]] || { echo "ep $EP: missing $PARQUET (run prep_tier.sh)" >&2; exit 1; }
  if [[ -f "$OUT/policy_${STEPS}.safetensors" ]]; then echo "ep $EP: trained already"; continue; fi
  SUPPORT_ARG=scene.support=true
  grep -qE "Cylinder|Cube" "$SUPPORT" || SUPPORT_ARG=scene.support=false
  [[ -f "$OUT/claimed_elsewhere" ]] && { echo "ep $EP: claimed by another PC, skipped"; continue; }
  mkdir -p "$OUT" && touch "$OUT/started_$(hostname)"
  echo "$(date +%T) ep $EP: $SEQ ($SUPPORT_ARG, $STEPS steps)"
  python scripts/train_flash_sac.py experiment=g1_recon_body_flash_sac "task.parquet='$PARQUET'" "$SUPPORT_ARG" \
    scene.world_count="$WORLDS" training.replay.capacity="$REPLAY" training.replay.minimum_size=$((WORLDS * 200)) \
    training.total_environment_steps="$STEPS" training.checkpoint.save_interval_environment_steps=$((STEPS / ${CKPTS:-4} / WORLDS * WORLDS)) \
    "curriculum.thresholds=$THRESHOLDS" \
    reset.seed="$SEED" logging.mode=disabled output_dir="$OUT" ${EXTRA_OVERRIDES:-} > "$OUT/train.log" 2>&1 \
    || { echo "ep $EP: training failed, see $OUT/train.log" >&2; continue; }
  echo "$(date +%T) ep $EP: done"
done
