#!/usr/bin/env bash
# Run the ego reconstruction (HaMeR hands + FoundationPose object) for every object of one
# prepared episode. One pipeline run per object; each reuses the shared undistorted video.
#
#   scripts/recon_episode.sh public 0            # all objects
#   scripts/recon_episode.sh public 0 white_pot  # one object
#   EXTRA="--run_gsplat_refinement" scripts/recon_episode.sh public 0
#   REF=150 scripts/recon_episode.sh public 0 white_pot   # prompt/register at frame 150
#
# REF picks the frame where Grounding DINO prompts SAM2 and FoundationPose registers; pick one
# where the object is unoccluded and apart from the others (e.g. a lid lifted off its pot).
# A non-zero REF writes to <object>_ref<REF>/. Object-independent stages (frames, depth,
# intrinsics, DROID-SLAM, WiLoR) are shared through <episode>/shared/ across objects and REFs.
set -euo pipefail

SPLIT=$1
EP=$(printf "%06d" "$2")
ONLY=${3:-}
REF=${REF:-0}
# Stages that depend only on the video, not on the prompt or reference frame.
SHARED_STAGES=(anycalib frames depth intrinsics intrinsics_stable.json slam_poses slam_trajectory.txt wilor_raw)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RECON_REPO="$ROOT/../video_to_data/reconstruction"
EP_DIR="$(readlink -f "$ROOT/recon")/$SPLIT/episode_$EP"
PY="$RECON_REPO/.venv/bin/python"
# TensorRT 10.7 engines do not build for sm_120; see the v2d_foundation_pose Dockerfile.
export V2D_FOUNDATION_POSE_BACKEND=${V2D_FOUNDATION_POSE_BACKEND:-nvlabs_pytorch}

[[ -f "$EP_DIR/episode.json" ]] || "$ROOT/.venv/bin/python" "$ROOT/scripts/prep_episode.py" --split "$SPLIT" --episode "$2"

mapfile -t OBJECTS < <("$ROOT/.venv/bin/python" -c "
import json,sys
for o in json.load(open('$EP_DIR/episode.json'))['objects']:
    print(o['name'] + '\t' + o['prompt'] + '\t' + (o['mesh'] or ''))")

cd "$RECON_REPO"
for row in "${OBJECTS[@]}"; do
  IFS=$'\t' read -r NAME PROMPT MESH <<< "$row"
  [[ -n "$ONLY" && "$ONLY" != "$NAME" ]] && continue
  OUT="$EP_DIR/$NAME"
  [[ "$REF" != 0 ]] && OUT="$EP_DIR/${NAME}_ref$REF"
  mkdir -p "$OUT"
  # Hard links, not symlinks: containers mount only the output dir, so links out of it would not resolve.
  [[ -e "$OUT/anycalib" ]] || cp -al "$EP_DIR/shared/anycalib" "$OUT/anycalib"
  # Stereo-fused depth from scripts/stereo_depth.py replaces MoGe when present.
  for stage in depth intrinsics intrinsics_stable.json; do
    if [[ -e "$EP_DIR/shared/$stage" && ! -e "$OUT/$stage" ]]; then cp -al "$EP_DIR/shared/$stage" "$OUT/$stage"; fi
  done
  # Video-only stages computed by an earlier object's run of this episode.
  for stage in "${SHARED_STAGES[@]}"; do
    if [[ -e "$EP_DIR/shared/$stage" && ! -e "$OUT/$stage" ]]; then cp -al "$EP_DIR/shared/$stage" "$OUT/$stage"; fi
  done
  MESH_ARGS=()
  [[ -n "$MESH" ]] && MESH_ARGS=(--object_mesh "$MESH" --skip_object_scale_estimation)
  echo "=== $(date +%T) $SPLIT/$EP $NAME (\"$PROMPT\") ref=$REF mesh=${MESH:-SAM3D}"
  "$PY" modules/v2d_pipelines/run_ego_reconstruction.py \
    --video "$(jq -r .video "$EP_DIR/episode.json")" \
    --object_prompt "$PROMPT" \
    "${MESH_ARGS[@]}" \
    --output_dir "$OUT" \
    --reference_frame "$REF" \
    --undistort \
    --hand_tracking hamer \
    --run_droid_slam \
    --run_gravity_alignment \
    \
    --dev ${EXTRA:-} 2>&1 | tee "$OUT/run.log"
  # Publish this run's video-only stages for the episode's other objects.
  for stage in "${SHARED_STAGES[@]}"; do
    if [[ -e "$OUT/$stage" && ! -e "$EP_DIR/shared/$stage" ]]; then cp -al "$OUT/$stage" "$EP_DIR/shared/$stage"; fi
  done
done
