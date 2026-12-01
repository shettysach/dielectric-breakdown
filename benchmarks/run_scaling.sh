#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/dielectric-uv-cache}"
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_enable_command_buffer=+WHILE"
solver_env=(--extra cuda --extra pallas --with /tmp/dielectric-wosx
    --with shapely==2.2.0 --with numpy==2.5.5 --with nvidia-cuda-nvrtc==13.2.86
    --config-setting cmake.define.WOSX_ENABLE_GPU_SUPPORT=ON
    --config-setting cmake.define.SLANG_RHI_ENABLE_VULKAN=OFF)
if [[ ! -d /tmp/dielectric-wosx/.git ]]; then
    git clone https://github.com/nv-tlabs/wosx.git /tmp/dielectric-wosx
    git -C /tmp/dielectric-wosx checkout 2716c27175bb6b5795749c539393d547fb3a6c2b
    git -C /tmp/dielectric-wosx submodule update --init --recursive
fi
[[ "$(git -C /tmp/dielectric-wosx rev-parse HEAD)" == 2716c27175bb6b5795749c539393d547fb3a6c2b ]]
uv run "${solver_env[@]}" python benchmarks/cuda_toolkit.py
export LD_LIBRARY_PATH="$PWD/benchmarks/results/cuda-toolkit/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
uv run "${solver_env[@]}" python -u benchmarks/prepare_scaling.py
uv run "${solver_env[@]}" python -u benchmarks/scaling.py
uv run "${solver_env[@]}" python -u benchmarks/scaling_diagnostics.py
uv run "${solver_env[@]}" python benchmarks/summarize_scaling.py
