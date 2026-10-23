#!/usr/bin/env bash
# On the Brev L40S (/data/v2d_track3/v2d_track3): train failing episodes with the canonical recipe's
# world count and replay size, which our 16 GB GPUs cannot hold. Tests whether the no-lift failures
# (episodes 5, 33, 35, 36: object never leaves the table) are a capacity problem.
#
#   setsid nohup scripts/l40s/l40s_full_recipe.sh 36 > logs/l40s_full_recipe.log 2>&1 &
#   WORLDS=2048 REPLAY=2097152 RUN=half2048 scripts/l40s/l40s_full_recipe.sh 36   # ~20 GB, shares the GPU
# Full size (4096 worlds, 4.2M replay) needs ~40 GB: run it only when the GPU is otherwise free.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export CUDA_COMPAT=1 WORLDS=${WORLDS:-4096} REPLAY=${REPLAY:-4194304} SEED=${SEED:-42}
RUN=${RUN:-full4096}
"$ROOT/scripts/train_batch.sh" evaluation "$RUN" "$@"
