#!/usr/bin/env bash
# One-screen progress report for the Track 3 training queue.
#   scripts/status.sh            # once
#   watch -n 60 scripts/status.sh
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$(readlink -f "$ROOT/outputs")"; RES="$(readlink -f "$ROOT/results")"
BATCH="$ROOT/logs/train_batch_evaluation.log"

echo "== $(date '+%F %T')   (machine up since $(uptime -s))"
if ps -eo args | grep -qE "^bash .*(train_batch.sh evaluation|pc1_seed43_queue|submit_when_ready)"; then echo "queue: running"; else echo "queue: NOT running"; fi
docker ps --format '   container {{.Names}}  {{.Status}}' | grep t3_ || echo "   no training container"

# The laptop's newest queue log (first queue, then the seed-43 second runs).
CUR_LOG=$(grep -l "=== .* train " $(ls -t "$BATCH" "$ROOT"/logs/train_batch_seed43_pc1.log 2>/dev/null) 2>/dev/null | head -1)
current=$(grep "=== .* train " "$CUR_LOG" 2>/dev/null | tail -1 | awk '{print $NF}')
if [[ -n "$current" ]]; then
  echo; echo "this PC, current: $current"
  grep "training progress" "$OUT/$current/train.log" 2>/dev/null | tail -1 | sed 's/^/   /'
fi
PC2=wendy@192.168.0.160
echo; echo "PC2 (RTX 5070 Ti):"
timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=5 "$PC2" '
  pgrep -f "train_batch.sh evaluation" >/dev/null && echo "   queue: running" || echo "   queue: NOT running"
  L=$(ls -t ~/Documents/GitHub/v2d_track3/logs/train_batch_*pc2.log | head -1)
  c=$(grep "=== .* train " $L | tail -1 | awk "{print \$NF}")
  echo "   current: $c"
  grep "training progress" /data/v2d_track3/outputs/$c/train.log 2>/dev/null | tail -1 | sed "s/^/   /"
  echo "   queue log: $(basename $L), done in it: $(grep -c "=== .* done " $L)"' 2>/dev/null || echo "   unreachable"
echo "   (PC2 checkpoints and curves are copied here every 30 min by logs/sync_pc2.sh)"

echo; echo "episodes  (best checkpoint by AUC against our reconstruction)"
printf '   %-24s %6s %10s %7s %7s %8s\n' run ckpts best_step AUC MP-SR MPPE_cm
for tsv in "$RES"/curve_evaluation_*_full250.tsv "$RES"/curve_evaluation_*_seed43.tsv; do
  [[ -f "$tsv" ]] || continue
  tag=$(basename "$tsv" .tsv | sed 's/^curve_//')
  n=$(($(wc -l < "$tsv") - 1))
  best=$(tail -n +2 "$tsv" | sort -t$'\t' -k2 -gr | head -1)
  if [[ -n "$best" ]]; then
    printf '   %-24s %6s %10s %7s %7s %8s\n' "$tag" "$n" $(echo "$best" | awk -F'\t' '{printf "%dM %s %s %s", $1/1e6, $2, $4, $6}')
  else
    printf '   %-24s %6s\n' "$tag" 0
  fi
done
done_here=$(grep -c '=== .* done ' "$BATCH" 2>/dev/null)
done_pc2=$(grep -c '=== .* done ' "$ROOT/logs/train_batch_evaluation_pc2.log" 2>/dev/null)
echo; echo "done: $((done_here + ${done_pc2:-0})) of 20 evaluation episodes (this PC $done_here, PC2 ${done_pc2:-0})"
grep -E "FAILED|exit [1-9]" "$BATCH" 2>/dev/null | sed 's/^/   problem: /'
