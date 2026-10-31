#!/usr/bin/env bash
# Rerun only CARI4D's post-optimisation (stage 07) of finished episodes with another RNG seed, which reorders its frame
# windows and so gives an independent draw on the same GPU type, then convert to the submission format. Reads stage-06
# outputs from <work>/epNNN and writes nothing there.
#   postopt_seed.sh <work> <episodes.tsv> <seed> <out>   (tsv: episode, object, frames, refinement steps, refinement batch, task)
set -uo pipefail
work=$1; seed=$3; out=$4
lib=/workspace/v2d_cari4d/lib/cari4d
mkdir -p "$out/submission_episodes"
patched="$PWD/$out/mhr_opt_refineout.py"
docker run --rm --entrypoint cat v2d_cari4d:latest $lib/learning/training/mhr_opt_refineout.py \
  | sed 's/^    random_seed: int = 0$/    random_seed: int = int(__import__("os").environ.get("V2D_POSTOPT_SEED", "0"))/' > "$patched"
grep -q V2D_POSTOPT_SEED "$patched" || { echo "seed patch did not apply"; exit 1; }
while IFS=$'\t' read -r ep obj frames steps batch task; do
  seq=$(printf "episode_%06d" "$ep"); W=$(printf "%s/ep%03d" "$work" "$ep"); C="$W/cari4d/$seq"; O=$(printf "%s/ep%03d" "$out" "$ep")
  echo "episode $ep seed $seed ($steps steps, batch $batch)"; mkdir -p "$O"; rm -f "$O/refinement_checkpoint.pth"
  docker run --rm --runtime=nvidia --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
    -e V2D_POSTOPT_SEED="$seed" -v "$patched:$lib/learning/training/mhr_opt_refineout.py:ro" \
    -v "$PWD/$C:/data/c:ro" -v "$PWD/$O:/data/o" -v "$PWD/data/weights:/data/weights_path:ro" -w $lib \
    v2d_cari4d:latest python -m learning.training.mhr_opt_refineout --bundle /data/c/inference/coconet.pth \
    --object-mesh "/data/c/export/$seq/object_mesh/output_aligned.glb" --out /data/o/refined.pth --mode smplh_parity \
    --num-steps "$steps" --batch-size "$batch" --device cuda --postopt-checkpoint /data/o/refinement_checkpoint.pth \
    --mhr-assets-root /data/weights_path/cari4d/sam3d_body --w-temporal 100.0 --w-human-pose-prior 200.0 \
    --contact-activation-distance-m 0.05 --report-every 50 --diagnostics-every 500 > "$O/postopt.log" 2>&1 \
    || { echo "episode $ep FAILED (see $O/postopt.log)"; continue; }
  docker run --rm --runtime=nvidia --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/r" -w /r v2d_cari4d \
    python scripts/track1/cari4d_to_v2d_track1.py --refined "$O/refined.pth" \
    --aligned_mesh "$C/export/$seq/object_mesh/output_aligned.glb" --mhr_assets data/weights/cari4d/sam3d_body \
    --mhr_model data/weights/mhr_official/mhr_model.pt --episode "$ep" --out_dir "$out/submission_episodes" \
    --video "$W/$seq.0.color.mp4" --object_masks "$W/sam2_masks/1" --fp_pkl "$C/foundationpose/$seq.pkl" \
    --task_text "$task" > "$O/convert.log" 2>&1 || echo "episode $ep convert FAILED"
  rm -f "$O/refinement_checkpoint.pth"
done < "$2"
echo SEED_DONE
