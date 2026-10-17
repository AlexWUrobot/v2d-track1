#!/usr/bin/env bash
# Pack all 30 evaluated episodes of one tier into the Kaggle CSV (and dry-run the upload).
#
#   COMMIT_URL=https://github.com/<you>/<repo>/commit/<sha> scripts/pack_tier.sh tier1
#
# Output: work/<tag>/track2_<tag>.csv. Upload it with the command printed at the end.
set -euo pipefail
TAG=${1:?tag, e.g. tier1}
: "${COMMIT_URL:?set COMMIT_URL to the GitHub /commit/<sha> URL of the code that produced the results}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KIT=${KIT:-$(cd "$ROOT/../../v2d_submission_kit" && pwd)}
DATASET=${DATASET:-$(cd "$ROOT/../../video_to_data_challenge" && pwd)}
TIER=${TAG%%_*}
TRACK="track_2_${TIER}"
CSV="$ROOT/work/$TAG/track2_${TAG}.csv"
cd "$KIT"
.venv/bin/python tools/pack_submission.py --track "$TRACK" --results "$ROOT/work/$TAG/results" \
  --dataset-root "$DATASET" --code-commit "$COMMIT_URL" \
  ${FRAME_REFERENCES:+--frame-references "$FRAME_REFERENCES"} -o "$CSV"
.venv/bin/python submit/v2d_submit.py "$CSV" --track "$TRACK" -m "dry run" --dry-run
echo
echo "Upload (uses 1 submission of daily quota on each of the 4 competitions):"
echo "  cd $KIT && .venv/bin/python submit/v2d_submit.py $CSV --track $TRACK -m \"<description>\" --wait --receipt $ROOT/work/$TAG/receipt_\$(date +%Y%m%d_%H%M).json"
