#!/usr/bin/env bash
# Build retarget-ready motion for a list of episodes: merged bundle + loaded Parquet (build_motion.py),
# floating-Sharpa retargeting, and table support surfaces. Outputs under motion/{loaded,processed,reconstructed_stage}.
#   scripts/make_motion.sh public:0 evaluation:1 evaluation:3 ...
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"; RG="$ROOT/../video_to_data/robotic_grounding"; M="$(readlink -f "$ROOT/motion")"
for item in "$@"; do
  "$PY" "$ROOT/scripts/build_motion.py" --split "${item%%:*}" --episode "${item##*:}" 2>&1 | tail -1
done
cd "$RG"
"$PY" scripts/retarget/ego_recon_to_sharpa.py --input_dir "$M/loaded" --output_dir "$M/processed" --save --smooth_reference --surface_project 2>&1 | grep -v -i warn | tail -2
"$PY" scripts/reconstruct_support_surfaces.py --input_dir "$M/processed" --dataset ego_recon 2>&1 | grep -E "^Sequence|Wrote|No support" || true
