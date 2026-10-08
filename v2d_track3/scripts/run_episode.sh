#!/usr/bin/env bash
# Full reconstruction of one episode: prep -> stereo depth -> per-object reconstruction ->
# trajectory (+ score against ground truth for public episodes).
#
#   scripts/run_episode.sh public 39
#   scripts/run_episode.sh evaluation 1
set -euo pipefail
SPLIT=$1; EP=$2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
REF=$("$PY" -c "import json;print(json.load(open('$ROOT/config/ref_frames.json'))['$SPLIT'].get('$EP',0))")
SUFFIX=""; [[ "$REF" != 0 ]] && SUFFIX="_ref$REF"
echo "=== $(date +%T) $SPLIT/$EP REF=$REF"
"$PY" "$ROOT/scripts/prep_episode.py" --split "$SPLIT" --episode "$EP" > /dev/null
(cd "$ROOT/scripts" && "$PY" stereo_depth.py --split "$SPLIT" --episode "$EP" 2>&1 | tail -1)
REF=$REF "$ROOT/scripts/recon_episode.sh" "$SPLIT" "$EP" > "$ROOT/logs/recon_${SPLIT}_${EP}.log" 2>&1
"$PY" "$ROOT/scripts/extract_traj.py" --split "$SPLIT" --episode "$EP" --intermediates --poses poses --auto_pf --run_suffix "$SUFFIX" --ref_frame "$REF"
if [[ "$SPLIT" == public ]]; then
  "$PY" "$ROOT/scripts/score_episode.py" --episode "$EP" \
    --traj "$ROOT/recon/$SPLIT/episode_$(printf %06d "$EP")/traj.npz" | tee "$ROOT/results/score_public_$EP.json"
fi
echo "=== $(date +%T) done $SPLIT/$EP"
