#!/usr/bin/env bash
# First submission that does not depend on the public split (organizer notice 2026-10-23): every object
# mesh is reconstructed from its evaluation video (SAM3D), tracked with it, simulated with it, and
# submitted as our mesh. Waits for the redo runs (nopub on the PCs, nopub4k on the L40S), then submits the
# per-metric selections over the compliant runs only (v5 logic, VERSION=v6) and CD-O with the same meshes.
#
#   setsid nohup scripts/submit_compliant_v6.sh > logs/submit_v6.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KIT="$ROOT/../v2d_submission_kit_v2/v2d_submission_kit"
RES="$(readlink -f "$ROOT/results")"
RUNS="nopub nopub4k izz1e3 izz1e3s43"   # izz1e3*: spoon-only episodes 35-37, whose spoon mesh was always SAM3D
declare -A WAIT=([1]=nopub4k [3]=nopub4k [5]=nopub4k [6]=nopub4k [8]=nopub4k [10]=nopub4k [14]=nopub4k
                 [15]=nopub4k [16]=nopub4k [19]=nopub4k [20]=nopub [25]=nopub [28]=nopub [30]="nopub nopub4k"
                 [32]=nopub [33]=nopub [38]="nopub nopub4k" [35]=izz1e3 [36]=izz1e3 [37]=izz1e3)  # any listed run
log() { echo "=== $(date '+%F %T') $*"; }

log "waiting for the compliant runs of ${#WAIT[@]} episodes"
while true; do
  missing=()
  for ep in "${!WAIT[@]}"; do
    done_ep=0
    for run in ${WAIT[$ep]}; do
      tsv="$RES/curve_evaluation_$(printf %03d "$ep")_${run}.tsv"
      [[ -f "$tsv" && $(($(wc -l < "$tsv") - 1)) -ge 25 ]] && done_ep=1
    done
    (( done_ep )) || missing+=("$ep")
  done
  (( ${#missing[@]} == 0 )) && break
  echo "$(date '+%F %T') still training: ${missing[*]}"
  sleep 1800
done
sleep 2100   # one more sync cycle, so the last checkpoints' policies are here too
log "all compliant runs evaluated"

# CD-O rides on the AUC upload: v2d_submit derives it from the same file's meshes (ours, SAM3D).
VERSION=v6 RUNS="$RUNS" EPISODES="" AUC_METRICS="add_auc,cd_o_cm" "$ROOT/scripts/submit_per_metric_v5.sh" \
  || log "per-metric submission reported a failure"
log "done"
