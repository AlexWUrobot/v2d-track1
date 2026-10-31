#!/usr/bin/env bash
# Rerun a retrack_prep.py work folder's episodes on a machine without the host venv: the same docker commands
# run_track1_batch.py builds (run_inference, then cari4d_to_v2d_track1.py), from a folder laid out like
# reconstruction/ (data/weights/{cari4d,mhr_official}, scripts/track1, the work folder).
#   retrack_remote.sh <work> <episodes.tsv>      (tsv: episode, object, frames, refinement steps, refinement batch, task)
# FP_SEED=<n> rotates FoundationPose's registration hypothesis grid by a seeded random rotation (same coverage, different
# near-ties), which gives an independent draw on the same GPU type.
set -uo pipefail
work=$1
extra=()
if [ -n "${FP_SEED:-}" ]; then
  est=/workspace/v2d_cari4d/lib/cari4d/estimater.py; patched="$PWD/$work/estimater_fp$FP_SEED.py"
  docker run --rm --entrypoint cat v2d_cari4d:latest $est | sed '/^    ob_in_cams = self.rot_grid.clone()$/a\
    fp_seed = int(os.environ.get("V2D_FP_SEED", "0"))\
    if fp_seed: ob_in_cams[:, :3, :3] = torch.as_tensor(R.random(random_state=fp_seed).as_matrix(), device=ob_in_cams.device, dtype=ob_in_cams.dtype) @ ob_in_cams[:, :3, :3]' > "$patched"
  grep -q V2D_FP_SEED "$patched" || { echo "FP_SEED patch did not apply"; exit 1; }
  extra=(-e "V2D_FP_SEED=$FP_SEED" -v "$patched:$est:ro")
fi
while IFS=$'\t' read -r ep obj frames steps batch task; do
  seq=$(printf "episode_%06d" "$ep"); W=$(printf "%s/ep%03d" "$work" "$ep")
  echo "episode $ep ($obj, $frames frames)"
  docker run --rm --runtime=nvidia --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONUNBUFFERED=1 "${extra[@]}" \
    -v "$PWD/$W:/data/video_path" -v "$PWD/$work/objects/$obj:/data/object_mesh_path" -v "$PWD/data/weights:/data/weights_path" \
    v2d_cari4d:latest python -m v2d.cari4d.lib.run_inference --video_path "/data/video_path/$seq.0.color.mp4" \
    --mask_h5_path "/data/video_path/${seq}_masks_k0.h5" --object_mesh_path /data/object_mesh_path/object_scaled_4k.glb \
    --weights_path /data/weights_path/cari4d --output_dir /data/video_path/cari4d --skip_weight_download \
    --expected_frames "$frames" --device cuda --moge_batch_size 8 --sam3d_chunk_size 16 --sam3d_alignment_workers 1 \
    --sam3d_refit_batch_size 512 --depth_alignment_render_batch_size 4 --depth_alignment_encoding_workers 16 \
    --depth_alignment_write_batch_size 64 --foundationpose_iteration 5 --foundationpose_max_attempts 5 --coconet_stride 96 \
    --coconet_render_batch_size 32 --coconet_crop_workers 8 --coconet_crop_buffer_count 2 --postopt_num_steps "$steps" \
    --postopt_batch_size "$batch" --postopt_temporal_weight 100.0 --postopt_human_pose_prior_weight 200.0 \
    --postopt_contact_activation_distance_m 0.05 --postopt_report_every 10 --postopt_diagnostics_every 500 --render_batch_size 4 \
    || { echo "episode $ep FAILED"; continue; }
  C="$W/cari4d/$seq"
  docker run --rm --runtime=nvidia --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/r" -w /r v2d_cari4d \
    python scripts/track1/cari4d_to_v2d_track1.py --refined "$C/inference/refined.pth" \
    --aligned_mesh "$C/export/$seq/object_mesh/output_aligned.glb" --mhr_assets data/weights/cari4d/sam3d_body \
    --mhr_model data/weights/mhr_official/mhr_model.pt --episode "$ep" --out_dir "$work/submission_episodes" \
    --video "$W/$seq.0.color.mp4" --object_masks "$W/sam2_masks/1" --preview "$W/submission_preview.mp4" \
    --fp_pkl "$C/foundationpose/$seq.pkl" --task_text "$task" || echo "episode $ep convert FAILED"
  rm -f "$C/inference/materialized_inputs.h5" "$C/inference/coconet.pth" "$C"/inference/*.mp4   # disk; not needed to score
done < "$2"
echo RETRACK_DONE
