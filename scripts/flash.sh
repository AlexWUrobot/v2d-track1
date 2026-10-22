#!/usr/bin/env bash
# Run one FlashCHORD command as its own detached container, so it survives the launching
# shell/session ending (docker exec into a shared container does not). Logs stream to a file.
#
#   scripts/flash.sh run <name> <log> <cmd...>   # detached; returns immediately
#   scripts/flash.sh wait <name>                 # block until it exits, print its exit code
#   scripts/flash.sh exec <cmd...>               # short foreground command (one-off container)
#
# Mounts the flash_chord checkout at /workspace, this project at its host path, and /data
# (recon/, motion/, outputs/, results/ are symlinks into /data/v2d_track3).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
V2D_RG=${V2D_RG:-$(cd "${ROOT}/../video_to_data/robotic_grounding" && pwd)}
IMAGE=${IMAGE:-flash_chord:latest}
IDMAP="${HOME}/.cache/flash_chord/v2d_track3"
mkdir -p "${IDMAP}"
printf 'root:x:0:0:root:/root:/bin/bash\nuser:x:%s:%s:user:/tmp:/bin/bash\n' "$(id -u)" "$(id -g)" > "${IDMAP}/passwd"
printf 'root:x:0:\nuser:x:%s:\n' "$(id -g)" > "${IDMAP}/group"
COMMON=(--runtime=nvidia --gpus "device=${GPU:-0}" --network host --user "$(id -u):$(id -g)"
  -e HOME=/tmp -e NVIDIA_DRIVER_CAPABILITIES=all -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl
  -v "${V2D_RG}/flash_chord:/workspace" -v "${V2D_RG}/source/robotic_grounding/robotic_grounding/assets:/v2d/assets:ro"
  -v "${ROOT}:${ROOT}" -v /data:/data -v "${IDMAP}/passwd:/etc/passwd:ro" -v "${IDMAP}/group:/etc/group:ro"
  -w /workspace --entrypoint /bin/bash)
# CUDA_COMPAT=1: the image's CUDA 13 forward-compat libcuda, for hosts whose driver is older (the Brev
# L40S has 565; datacenter GPUs only).
[[ -n "${CUDA_COMPAT:-}" ]] && COMMON+=(-e LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64)

CMD=${1:?usage: flash.sh run|wait|exec}; shift
case "${CMD}" in
  run)
    NAME=${1:?name}; LOG=${2:?log}; shift 2
    docker rm -f "${NAME}" >/dev/null 2>&1 || true
    docker run -d --name "${NAME}" "${COMMON[@]}" "${IMAGE}" -c "$(printf '%q ' "$@") > '${LOG}' 2>&1" >/dev/null
    echo "started ${NAME} (log ${LOG})"
    ;;
  wait)
    docker wait "${1:?name}"
    ;;
  exec)
    docker run --rm "${COMMON[@]}" "${IMAGE}" -c "$(printf '%q ' "$@")"
    ;;
  *) echo "unknown command ${CMD}" >&2; exit 2 ;;
esac
