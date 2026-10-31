#!/usr/bin/env bash
# Independent CARI4D draws on one machine: for each episode, hard-link a finished run's folder from <src>, drop its
# stage 05-08 outputs and markers (so 01-04 and the mesh are reused unchanged), rerun 05 FoundationPose .. 08 with
# FP_SEED=<seed> via retrack_remote.sh, then keep only the converted submission files.
#   fp_seed_run.sh <src work> <dst work> <episodes.tsv> <seed>     (run from a reconstruction/-like folder)
set -uo pipefail
src=$1; dst=$2; tsv=$3; seed=$4
here=$(dirname "$0")
mkdir -p "$dst"
[ -e "$dst/objects" ] || cp -al "$src/objects" "$dst/objects"
while IFS=$'\t' read -r ep rest; do
  E=$(printf "ep%03d" "$ep"); seq=$(printf "episode_%06d" "$ep"); C="$dst/$E/cari4d/$seq"
  rm -rf "${dst:?}/$E"; cp -al "$src/$E" "$dst/$E"
  # unlink (never rewrite) everything stages 05-08 and the convert step write, so the source run stays intact
  rm -rf "$C/foundationpose" "$C/inference" "$C/pipeline_report.json" "$dst/$E/submission_preview.mp4" "$C"/.stages/0[5-8]_*.json
  printf "%s\t%s\n" "$ep" "$rest" > "$dst/$E.tsv"
  FP_SEED=$seed bash "$here/retrack_remote.sh" "$dst" "$dst/$E.tsv" | grep -v RETRACK_DONE
  rm -rf "${dst:?}/$E" "$dst/$E.tsv"
done < "$tsv"
echo SEEDRUN_DONE
