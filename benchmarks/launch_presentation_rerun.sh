#!/usr/bin/env bash
set -euo pipefail
cd /home/sach/Desktop/dielectric-breakdown
export UV_CACHE_DIR=/tmp/dielectric-uv-cache
export UV_LINK_MODE=copy
export MPLCONFIGDIR=/tmp/dbm-matplotlib
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_enable_command_buffer=+WHILE
export LD_LIBRARY_PATH="$PWD/benchmarks/results/cuda-toolkit/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec uv run --extra cuda --extra pallas --with /tmp/dielectric-wosx --with shapely==2.2.0 --with numpy==2.5.5 --with nvidia-cuda-nvrtc==13.2.86 --with matplotlib --config-setting cmake.define.WOSX_ENABLE_GPU_SUPPORT=ON --config-setting cmake.define.SLANG_RHI_ENABLE_VULKAN=OFF python -u benchmarks/presentation_rerun.py
