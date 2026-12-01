"""Record a medium CUDA solve trace without rendering or visualization.

For loop capture, set XLA_FLAGS=--xla_gpu_enable_command_buffer=+WHILE
before invoking Python. Pass a different output directory for each variant.
"""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from dielectric_breakdown import off_lattice as dbm

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("benchmarks/results/profile"))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
assert jax.devices()[0].platform == "gpu"
data = np.load(Path(__file__).parent / "results/cluster-1024.npz")
p, q = jax.block_until_ready((jnp.array(data["positions"]), jnp.array(data["queries"])))
solve = jax.jit(lambda p, q, key: dbm.estimate_potential(
    p, jnp.int32(1024), q, key, outer_radius=320., walkers=128, max_hops=512))
compiled = solve.lower(p, q, jax.random.key(0)).compile()
(args.output / "optimized-hlo.txt").write_text(compiled.as_text())
for seed in range(3):
    jax.block_until_ready(compiled(p, q, jax.random.key(seed)))
keys = [jax.block_until_ready(jax.random.key(seed)) for seed in range(17003, 17008)]
with jax.profiler.trace(str(args.output), create_perfetto_trace=True):
    for index, key in enumerate(keys):
        with jax.profiler.TraceAnnotation("solve", step=index):
            jax.block_until_ready(compiled(p, q, key))
