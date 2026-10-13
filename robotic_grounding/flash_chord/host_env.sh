# Host (no-Docker) FlashCHORD environment for a single consumer GPU.
#   source host_env.sh   # from robotic_grounding/flash_chord
FLASH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_NV="${FLASH_ROOT}/.venv/lib/python3.11/site-packages/nvidia"
# onnxruntime-gpu (SONIC encoder/decoder) needs the pip CUDA 13 + cuDNN libs; the
# Docker image gets them from the CUDA base image. Drop host ROS libs from the path.
export LD_LIBRARY_PATH="${_NV}/cu13/lib:${_NV}/cudnn/lib"
export PYTHONNOUSERSITE=1
# JAX shares the GPU with Warp and ONNX Runtime; do not let it grab 75% up front.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PATH="${FLASH_ROOT}/.venv/bin:${PATH}"
unset _NV
