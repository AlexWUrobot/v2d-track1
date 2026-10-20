#!/usr/bin/env bash
# Unattended end of a tier trained on two PCs (even episodes here, odd on REMOTE): wait for both
# training queues, evaluate each half where it was trained, collect the results, align the frame
# references to Tier 1's first frame (Tier 3), pack, dry run, and upload only if the local score beats
# the current submission (AUC, SP-SR or MP-SR higher, or MPPE lower).
#
#   COMMIT_URL=... BEST="0.0488 0.0333 0.0333 86.66" [MIX_VARIANTS="work/tier3 work/tier3_clean"] \
#     scripts/finalize_split.sh tier3_snap <local-pid> <remote-pid>
set -uo pipefail
TAG=${1:?tag}; LOCAL_PID=${2:?}; REMOTE_PID=${3:?}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KIT=$(cd "$ROOT/../../v2d_submission_kit" && pwd)
DATASET=$(cd "$ROOT/../../video_to_data_challenge" && pwd)
REMOTE=${REMOTE:-sean@192.168.0.90}
REMOTE_ROOT=${REMOTE_ROOT:-Documents/GitHub/v2d/v2d-track1/v2d_track2}
: "${COMMIT_URL:?}" "${BEST:?four numbers: AUC SP-SR MP-SR MPPE of the current submission}"
TIER=${TAG%%_*}
WORK="$ROOT/work/$TAG"
while kill -0 "$LOCAL_PID" 2>/dev/null || ssh -o BatchMode=yes "$REMOTE" "kill -0 $REMOTE_PID 2>/dev/null"; do sleep 120; done
echo "$(date +%T) training finished on both PCs"
ssh -o BatchMode=yes "$REMOTE" "cd $REMOTE_ROOT && FRAME_REFERENCES=\$PWD/work/$TAG/frame_references scripts/eval_tier.sh $TAG $(seq -s ' ' 1 2 29)" > "$WORK/eval_remote.log" 2>&1 &
FRAME_REFERENCES="$WORK/frame_references" "$ROOT/scripts/eval_tier.sh" "$TAG" $(seq -s ' ' 0 2 28) > "$WORK/eval_local.log" 2>&1
wait
rsync -a --exclude hydra "$REMOTE:$REMOTE_ROOT/work/$TAG/results/" "$WORK/results/"
n=$(ls "$WORK"/results/episode_*.parquet | wc -l); echo "$(date +%T) $n of 30 episodes evaluated"
[[ $n == 30 ]] || { echo "missing episodes; not packing"; exit 1; }
REFS="$WORK/frame_references"
if [[ $TIER == tier3 ]]; then
  "$KIT/.venv/bin/python" "$ROOT/scripts/align_frame_references.py" --refs "$REFS" \
    --tier1 "$DATASET/track_2/tier_1_multiview_caption" --out "$WORK/frame_references_aligned" > /dev/null
  REFS="$WORK/frame_references_aligned"
fi
RESULTS="$WORK/results"
if [[ -n "${MIX_VARIANTS:-}" ]]; then
  # per episode, keep whichever variant's policy tracks its own input best (mix_variants.py)
  "$KIT/.venv/bin/python" "$ROOT/scripts/mix_variants.py" --variants $MIX_VARIANTS "$WORK" \
    --refs "$(basename "$REFS")" --out "$WORK/mix"
  RESULTS="$WORK/mix/results"; REFS="$WORK/mix/$(basename "$REFS")"
fi
CSV="$WORK/track2_${TAG}.csv"
cd "$KIT"
.venv/bin/python tools/pack_submission.py --track "track_2_$TIER" --results "$RESULTS" --dataset-root "$DATASET" \
  --frame-references "$REFS" --code-commit "$COMMIT_URL" --skip-crosscheck -o "$CSV" > "$WORK/pack.log" 2>&1 \
  || { echo "pack failed"; tail -5 "$WORK/pack.log"; exit 1; }
LINE=$(grep "locally computed" "$WORK/pack.log"); echo "$LINE"
read -r B_AUC B_SP B_MP B_MPPE <<<"$BEST"
if python3 - "$LINE" "$B_AUC" "$B_SP" "$B_MP" "$B_MPPE" <<'EOF'
import re, sys
v = {k: float(x) for k, x in re.findall(r"(AUC|SP-SR|MP-SR|MPPE)=([0-9.]+)", sys.argv[1])}
best = [float(x) for x in sys.argv[2:]]
# each metric is its own Kaggle competition, which keeps the best score: any single improvement counts
better = [v[k] > b + 1e-4 for k, b in zip(("AUC", "SP-SR", "MP-SR"), best[:3])] + [v["MPPE"] < best[3] - 1e-3]
sys.exit(0 if any(better) else 1)
EOF
then
  .venv/bin/python submit/v2d_submit.py "$CSV" --track "track_2_$TIER" -m "dry run" --dry-run || exit 1
  .venv/bin/python submit/v2d_submit.py "$CSV" --track "track_2_$TIER" -m "$TAG (smoothed CARI4D, first-frame aligned)" \
    --wait --receipt "$WORK/receipt.json"
else
  echo "not better than the current submission ($BEST): not uploaded"
fi
