#!/usr/bin/env bash
# Laptop side: when both njmax2560 runs on the L40S have their 100M checkpoint scored, stop them if the
# spoon still is not tracked (AUC <= old best + 0.02) and pause the instance if nothing else uses it.
#   setsid nohup scripts/l40s/decide_at_100m.sh > logs/l40s_decide_100m.log 2>&1 &
set -uo pipefail
H=nvidia-cloud-gpu-l40s
declare -A BASE=([036]=0.088 [033]=0.0755)   # best AUC of all earlier runs
log() { echo "=== $(date '+%F %T') $*"; }
r() { timeout 60 ssh -o ConnectTimeout=20 -o BatchMode=yes "$H" "$@" 2>/dev/null; }

log "waiting for the 100M checkpoint of episodes ${!BASE[*]}"
while true; do
  n=$(r 'for e in 036 033; do f=/data/v2d_track3/results/curve_evaluation_${e}_njmax2560.tsv; [ -f $f ] && echo $(($(wc -l < $f)-1)) || echo 0; done' | sort -n | head -1)
  [[ "${n:-0}" -ge 10 ]] && break
  sleep 600
done
improved=0
for e in "${!BASE[@]}"; do
  best=$(r "tail -n +2 /data/v2d_track3/results/curve_evaluation_${e}_njmax2560.tsv | cut -f2 | sort -g | tail -1")
  log "episode $e: best AUC ${best:-?} over the first 100M (old best ${BASE[$e]})"
  awk -v b="${best:-0}" -v o="${BASE[$e]}" 'BEGIN {exit !(b > o + 0.02)}' && improved=1
done
if (( improved )); then log "IMPROVED: leaving both runs training (idle watchdog stops the VM after they finish)"; exit 0; fi

log "flat: stopping both runs (checkpoints kept in /data/v2d_track3/outputs)"
r 'for p in $(ps -eo pid,args | awk "\$2==\"bash\" && (\$3 ~ /train_batch.sh\$/ || \$3 ~ /watch_checkpoints.sh\$/) {print \$1}"); do kill $p; done
   docker rm -f t3_evaluation_036_njmax2560 t3_evaluation_033_njmax2560 >/dev/null; sleep 20
   echo "containers: $(docker ps -q | wc -l), gpu procs: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l), keep_alive: $(ls ~/KEEP_ALIVE 2>/dev/null | wc -l)"' | tee /tmp/l40s_state.txt
if grep -q "containers: 0, gpu procs: 0, keep_alive: 0" /tmp/l40s_state.txt; then
  brev stop "$H" && log "L40S paused" || log "brev stop FAILED"
else
  log "something else is using the L40S; left it running (idle watchdog will stop it later)"
fi
