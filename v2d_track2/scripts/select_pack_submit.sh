#!/usr/bin/env bash
# After a seed round: pick per episode the seed whose policy tracks its own input best (select_seeds.py,
# over each run's repeated evaluations), pack, dry run, and upload only if the local leaderboard score
# beats the current submission on any metric (AUC/SP-SR/MP-SR higher or MPPE lower).
#
#   WAIT_PID=<pid> COMMIT_URL=... BEST="0.3126 0.2667 0.1000 45.58" RUNS="train train_s43 train_s44 train_s45" \
#     scripts/select_pack_submit.sh tier1
set -uo pipefail
TAG=${1:?tag}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KIT=$(cd "$ROOT/../../v2d_submission_kit" && pwd)
DATASET=$(cd "$ROOT/../../video_to_data_challenge" && pwd)
: "${COMMIT_URL:?}" "${BEST:?AUC SP-SR MP-SR MPPE of the current submission}" "${RUNS:?training runs to choose from}"
while [[ -n "${WAIT_PID:-}" ]] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 120; done
OUT=results_select_$(date +%m%d_%H%M)   # unique per run: receipts must not collide
"$KIT/.venv/bin/python" "$ROOT/scripts/select_seeds.py" --tag "$TAG" --runs $RUNS --base results_select --out "$OUT" | tail -2
CSV="$ROOT/work/$TAG/track2_${TAG}_${OUT}.csv"
cd "$KIT"
.venv/bin/python tools/pack_submission.py --track "track_2_${TAG%%_*}" --results "$ROOT/work/$TAG/$OUT" \
  --dataset-root "$DATASET" --code-commit "$COMMIT_URL" --skip-crosscheck -o "$CSV" > "$ROOT/work/$TAG/pack_$OUT.log" 2>&1 \
  || { echo "pack failed"; tail -5 "$ROOT/work/$TAG/pack_$OUT.log"; exit 1; }
LINE=$(grep "locally computed" "$ROOT/work/$TAG/pack_$OUT.log"); echo "$LINE"
if python3 - "$LINE" $BEST <<'EOF'
import re, sys
v = {k: float(x) for k, x in re.findall(r"(AUC|SP-SR|MP-SR|MPPE)=([0-9.]+)", sys.argv[1])}
b = [float(x) for x in sys.argv[2:]]
better = [v[k] > x + 1e-4 for k, x in zip(("AUC", "SP-SR", "MP-SR"), b[:3])] + [v["MPPE"] < b[3] - 1e-3]
sys.exit(0 if any(better) else 1)
EOF
then
  .venv/bin/python submit/v2d_submit.py "$CSV" --track "track_2_${TAG%%_*}" -m "dry run" --dry-run || exit 1
  .venv/bin/python submit/v2d_submit.py "$CSV" --track "track_2_${TAG%%_*}" -m "$TAG best of seeds ($RUNS)" \
    --wait --receipt "$ROOT/work/$TAG/receipt_$OUT.json"
else
  echo "not better than the current submission ($BEST): not uploaded"
fi
