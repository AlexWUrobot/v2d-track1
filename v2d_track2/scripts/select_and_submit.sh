#!/usr/bin/env bash
# Unattended: wait for the repeated evaluations on both PCs, pick one seed per episode, pack, dry run,
# and upload only if the local leaderboard score beats the current submission (AUC or SP-SR higher).
#
#   COMMIT_URL=... BEST_AUC=0.28652 BEST_SP=0.16666 scripts/select_and_submit.sh tier1 <lifan-eval-pid> <remote-eval-pid>
set -uo pipefail
TAG=${1:?tag}; LOCAL_PID=${2:?}; REMOTE_PID=${3:?}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KIT=$(cd "$ROOT/../../v2d_submission_kit" && pwd)
DATASET=$(cd "$ROOT/../../video_to_data_challenge" && pwd)
REMOTE=${REMOTE:-sean@192.168.0.90}
REMOTE_ROOT=${REMOTE_ROOT:-Documents/GitHub/v2d/v2d-track1/v2d_track2}
: "${COMMIT_URL:?}" "${BEST_AUC:?}" "${BEST_SP:?}"
while kill -0 "$LOCAL_PID" 2>/dev/null || ssh -o BatchMode=yes "$REMOTE" "kill -0 $REMOTE_PID 2>/dev/null"; do sleep 60; done
echo "$(date +%T) evaluations finished"
rsync -a "$REMOTE:$REMOTE_ROOT/work/$TAG/rep/train_s43/" "$ROOT/work/$TAG/rep/train_s43/" --exclude hydra
cd "$ROOT"
"$KIT/.venv/bin/python" scripts/select_seeds.py --tag "$TAG" --runs train train_s43 train_s44 --out results_select
CSV="$ROOT/work/$TAG/track2_${TAG}_select.csv"
cd "$KIT"
.venv/bin/python tools/pack_submission.py --track "track_2_$TAG" --results "$ROOT/work/$TAG/results_select" \
  --dataset-root "$DATASET" --code-commit "$COMMIT_URL" --skip-crosscheck -o "$CSV" > "$ROOT/work/$TAG/pack_select.log" 2>&1 \
  || { echo "pack failed, see pack_select.log"; tail -5 "$ROOT/work/$TAG/pack_select.log"; exit 1; }
LINE=$(grep "locally computed" "$ROOT/work/$TAG/pack_select.log"); echo "$LINE"
AUC=$(sed -E 's/.*AUC=([0-9.]+).*/\1/' <<<"$LINE"); SP=$(sed -E 's/.*SP-SR=([0-9.]+).*/\1/' <<<"$LINE")
if python3 -c "import sys; sys.exit(0 if ($AUC > $BEST_AUC + 1e-4 or $SP > $BEST_SP + 1e-4) else 1)"; then
  .venv/bin/python submit/v2d_submit.py "$CSV" --track "track_2_$TAG" -m "dry run" --dry-run || exit 1
  .venv/bin/python submit/v2d_submit.py "$CSV" --track "track_2_$TAG" \
    -m "$TAG best of 3 seeds per episode (96M)" --wait --receipt "$ROOT/work/$TAG/receipt_select.json"
else
  echo "not better than the current submission (AUC $BEST_AUC, SP-SR $BEST_SP): not uploaded"
fi
