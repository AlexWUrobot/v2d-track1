#!/usr/bin/env bash
# Re-reconstruct evaluation episodes whose objects were tracked with public scans (not allowed for a
# submission): every object is reconstructed from the episode's own video (SAM3D) instead. Per episode,
# the old per-object runs, traj.npz and episode.json move to /data/v2d_track3/recon_publicmesh_backup;
# video-only stages in shared/ (frames, depth, SLAM, WiLoR) are reused. Hands-only runs
# (config/ref_frames.json "hands") are redone too. Motion is rebuilt afterwards with make_motion.sh.
#
#   setsid nohup scripts/redo_without_public_meshes.sh 38 1 3 ... > logs/redo_no_public_mesh.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
REC="$(readlink -f "$ROOT/recon")/evaluation"
BAK=/data/v2d_track3/recon_publicmesh_backup
for ep in "$@"; do
  E=$(printf %06d "$ep"); dir="$REC/episode_$E"
  mkdir -p "$BAK/episode_$E"
  for f in "$dir"/*; do
    [[ "$(basename "$f")" == shared ]] && continue
    mv "$f" "$BAK/episode_$E/"
  done
  if "$ROOT/scripts/run_episode.sh" evaluation "$ep"; then echo "OK recon $ep $(date '+%F %T')"; else echo "FAILED recon $ep $(date '+%F %T')"; continue; fi
  # particle-filter re-track of every object run (thin SAM3D meshes flip under plain tracking), then
  # re-extract so --auto_pf can pick it per object by mask agreement
  REFP=$("$PY" -c "import json;print(json.load(open('$ROOT/config/ref_frames.json'))['evaluation'].get('$ep',0))")
  SUF=""; [[ "$REFP" != 0 ]] && SUF="_ref$REFP"
  for obj in $("$PY" -c "import json;print(' '.join(o['name'] for o in json.load(open('$dir/episode.json'))['objects']))"); do
    "$PY" "$ROOT/scripts/fp_retrack.py" --run "$dir/$obj$SUF" --variant pf20 --reference_frame "$REFP" 2>&1 | tail -1
  done
  "$PY" "$ROOT/scripts/extract_traj.py" --split evaluation --episode "$ep" --intermediates --poses poses --auto_pf \
    --run_suffix "$SUF" --ref_frame "$REFP" 2>&1 | grep -E "maskF|interpolated|wrote"
  H=$("$PY" -c "import json;print(json.load(open('$ROOT/config/ref_frames.json'))['hands']['evaluation'].get('$ep',''))")
  if [[ -n "$H" ]]; then
    first=$("$PY" -c "import json;print(json.load(open('$dir/episode.json'))['objects'][0]['name'])")
    REF=$H "$ROOT/scripts/recon_episode.sh" evaluation "$ep" "$first" > "$ROOT/logs/recon_evaluation_${ep}_hands.log" 2>&1 \
      && echo "OK hands $ep ($first, ref $H)" || echo "FAILED hands $ep"
  fi
  grep -c '"mesh": null' "$dir/episode.json" | xargs echo "episode $ep: objects without a public mesh:"
done
echo "=== redo done $(date '+%F %T')"
