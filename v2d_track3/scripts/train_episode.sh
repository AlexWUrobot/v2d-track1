#!/usr/bin/env bash
# Start floating-Sharpa FlashSAC training on one Track 3 episode in a detached container.
#
#   scripts/train_episode.sh public 0 budget training.total_environment_steps=100003840
#   scripts/flash.sh wait t3_public_000_budget          # block until done
#
# sim.fps is the source video rate and motion_speed 1, so one control step is one video frame and
# the evaluator's reference_frame lines up with the scoring roster (the stock recipe's 0.5x
# playback would not). Replay 1M fits a 16 GB GPU with 1024 worlds (2M runs out of memory).
# Output: outputs/<split>_<episode>_<run>/ (train.log, policy_<steps>.safetensors).
#
# Slower playback (the stock recipe's 0.5x) with one control step per video frame:
#   SPEED=0.5 FPS=$(scripts/playback_fps.py <frames> 0.5) SUBSTEPS=10 scripts/train_episode.sh ...
# FPS must make the loader produce exactly one sample per source frame (see playback_fps.py);
# SEED (default 42) sets reset.seed, e.g. SEED=43 for a second run of an episode.
# WORLDS / REPLAY (default 1024 / 1M) shrink the run for a shared GPU, e.g. 512 / 500000;
# total_environment_steps must stay divisible by WORLDS (250003456 is, for 512 and 1024).
# SUBSTEPS=10 keeps the physics step at its 1x size while each control step covers twice the time.
set -euo pipefail
SPLIT=${1:?split}; EP=${2:?episode}; RUN=${3:?run name}; shift 3
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SEQ=${MOTION_SEQ:-"t3_${SPLIT}_$(printf %06d "$EP")"}  # MOTION_SEQ selects a motion variant
PARQUET_DIR="$(readlink -f "$ROOT/motion")/processed/sequence_id=${SEQ}/robot_name=sharpa_wave"
[[ -d "$PARQUET_DIR" ]] || { echo "missing $PARQUET_DIR" >&2; exit 1; }
TAG="${SPLIT}_$(printf %03d "$EP")_${RUN}"
OUT="$(readlink -f "$ROOT/outputs")/${TAG}"
mkdir -p "$OUT"
"$ROOT/scripts/flash.sh" run "t3_${TAG}" "$OUT/train.log" python scripts/train_flash_sac.py experiment=sharpa_flash_sac \
  "task.parquet='${PARQUET_DIR}'" sim.fps="${FPS:-20.254119873046875}" task.motion_speed="${SPEED:-1.0}" \
  sim.substeps="${SUBSTEPS:-5}" \
  scene.world_count="${WORLDS:-1024}" training.replay.capacity="${REPLAY:-1000000}" \
  reset.seed="${SEED:-42}" logging.mode=disabled output_dir="$OUT" "$@"
