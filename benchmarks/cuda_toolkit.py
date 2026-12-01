"""Expose uv CUDA wheels as a toolkit layout understood by Slang-RHI."""
import importlib.metadata
import os
from pathlib import Path


def prepare_cuda():
    cuda = Path(importlib.metadata.distribution("nvidia-cuda-runtime").locate_file("nvidia/cu13"))
    nvrtc = Path(importlib.metadata.distribution("nvidia-cuda-nvrtc").locate_file("nvidia/cu13"))
    toolkit = Path(__file__).resolve().parent / "results/cuda-toolkit"
    (toolkit / "lib").mkdir(parents=True, exist_ok=True)
    include = toolkit / "include"
    if include.is_symlink():
        include.unlink()
    include.symlink_to(cuda / "include", target_is_directory=True)
    for previous in (toolkit / "lib").glob("libnvrtc*"):
        previous.unlink()
    for lib in (nvrtc / "lib").glob("libnvrtc*.so*"):
        (toolkit / "lib" / lib.name).symlink_to(lib)
    (toolkit / "lib/libnvrtc.so").symlink_to(nvrtc / "lib/libnvrtc.so.13")
    os.environ["CUDA_PATH"] = str(toolkit)
    return toolkit


if __name__ == "__main__":
    print(prepare_cuda())
