#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/dielectric-uv-cache}"
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_enable_command_buffer=+WHILE"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
wosx_source="${WOSX_ROOT:-/tmp/dielectric-wosx}"
wosx_commit=2716c27175bb6b5795749c539393d547fb3a6c2b
if [[ ! -d "$wosx_source/.git" ]]; then
    git clone https://github.com/nv-tlabs/wosx.git "$wosx_source"
    git -C "$wosx_source" checkout "$wosx_commit"
    git -C "$wosx_source" submodule update --init --recursive
fi
[[ "$(git -C "$wosx_source" rev-parse HEAD)" == "$wosx_commit" ]]
env_args=(--extra cuda --with "$wosx_source" --with shapely==2.2.0
    --with numpy==2.5.5 --with nvidia-cuda-nvrtc==13.2.86
    --config-setting cmake.define.WOSX_ENABLE_GPU_SUPPORT=ON
    --config-setting cmake.define.SLANG_RHI_ENABLE_VULKAN=OFF)
uv run "${env_args[@]}" python benchmarks/cuda_toolkit.py
export LD_LIBRARY_PATH="$PWD/benchmarks/results/cuda-toolkit/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec uv run "${env_args[@]}" python -u benchmarks/run.py --wosx-root "$wosx_source" "$@"
