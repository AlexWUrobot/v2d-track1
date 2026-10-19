#!/usr/bin/env bash
# Tier 3: turn each finished CARI4D reconstruction into a G1 training reference, as reconstructions
# appear (tier3_recon.py run may still be going). Per episode:
#   floor_align.py -> tier3_to_soma.py -> soma_to_g1.py -> reconstruct_support_surfaces.py
# Output: work/tier3/motion/whole_body/{soma,reconstructed_stage}, work/tier3/frame_references.
#
#   scripts/prep_tier3.sh [EPISODE ...]      # default: all 30, waiting for each reconstruction
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RG="$ROOT/../robotic_grounding"
RECON="$ROOT/../reconstruction/data/track2_tier3"
TIER=${TIER_ROOT:-$(cd "$ROOT/../../video_to_data_challenge/track_2/tier_1_multiview_caption" && pwd)}
OUT="$ROOT/work/${TAG:-tier3}"   # TAG=tier3_clean CONVERT_ARGS=--clean for the smoothed variant
PY="$RG/.venv-retarget/bin/python"
export PYTHONNOUSERSITE=1 LD_LIBRARY_PATH=
EPISODES=("$@"); [[ ${#EPISODES[@]} -gt 0 ]] || EPISODES=($(seq 0 29))
mkdir -p "$OUT/logs"
for EP in "${EPISODES[@]}"; do
  E=$(printf %06d "$EP")
  read -r SEQ PLANE < <("$PY" -c "import json;[print(r['sequence_id'], r['ground_plane']) for r in map(json.loads,open('$TIER/meta/episodes_metadata.jsonl')) if r['episode_index']==$EP]")
  [[ -f "$OUT/motion/whole_body/reconstructed_stage/${SEQ}_support.usda" ]] && { echo "ep $EP: done already"; continue; }
  while [[ ! -f "$RECON/recon_npz/episode_$E.npz" ]]; do
    pgrep -f "tier3_recon.py run" >/dev/null || { echo "ep $EP: no reconstruction and none running; skipped"; continue 2; }
    sleep 120
  done
  LOG="$OUT/logs/prep_$(printf %02d "$EP").log"
  { "$PY" "$ROOT/scripts/floor_align.py" --episode-dir "$RECON/ep$(printf %03d "$EP")" --ground-plane "$TIER/$PLANE" \
        --out "$OUT/ep$(printf %03d "$EP")_floor.json" &&
    "$PY" "$ROOT/scripts/tier3_to_soma.py" --episode "$EP" --recon "$RECON" --tier-root "$TIER" \
        --floor "$OUT/ep$(printf %03d "$EP")_floor.json" --mhr-model "$RECON/../weights/mhr_official/mhr_model.pt" --out "$OUT" ${CONVERT_ARGS:-} &&
    (cd "$RG" && "$PY" scripts/retarget/soma_to_g1.py "$OUT/soma_raw/$SEQ" --save --motion-root "$OUT/motion") &&
    (cd "$RG" && "$PY" scripts/reconstruct_support_surfaces.py --input_dir "$OUT/motion/whole_body/soma" --sequence_id "$SEQ")
  } > "$LOG" 2>&1 && echo "$(date +%T) ep $EP: ready ($SEQ)" || echo "$(date +%T) ep $EP: FAILED, see $LOG"
done
