"""Isolate distance-query scheduling costs on the saved CUDA inputs."""
import json
from pathlib import Path
import time
import subprocess
import types

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

OUT = Path(__file__).resolve().parent / "results"
# Keep the original experiment reproducible after production is optimized.
baseline_commit = json.loads((OUT / "metadata.json").read_text())["project_commit"]
dbm = types.ModuleType("baseline_off_lattice")
exec(subprocess.check_output([
    "git", "show", f"{baseline_commit}:src/dielectric_breakdown/off_lattice.py"
], text=True), dbm.__dict__)
original = dbm.active_cluster_distance
original_directions = dbm.directions


def angle_directions(key, shape):
    angle = jax.random.uniform(key, shape[:-1], minval=0., maxval=2*jnp.pi)
    return jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=-1)


def batched(batch_size):
    def distance(points, positions, count, active):
        indices = jnp.nonzero(active, size=len(points), fill_value=0)[0]
        batches = (jnp.sum(active) + batch_size - 1) // batch_size

        def batch(index, distances):
            selected = lax.dynamic_slice(indices, (index * batch_size,), (batch_size,))
            nearest = dbm.cluster_distance(points[selected], positions, count)
            return distances.at[selected].set(nearest)

        return lax.fori_loop(0, batches, batch, jnp.full(len(points), jnp.inf))
    return distance


assert jax.devices()[0].platform == "gpu"
results = {}
for count in (256, 1024, 1083):
    data = np.load(OUT / f"cluster-{count}.npz")
    positions, queries = jax.block_until_ready((jnp.array(data["positions"]), jnp.array(data["queries"])))
    variants = {"original_batch32": original,
                "full_parallel": lambda p, x, n, active: dbm.cluster_distance(p, x, n)}
    variants.update({f"batch{b}": batched(b) for b in (128, 256, 512, 1024)})
    variants["full_parallel_uniform_angle"] = variants["full_parallel"]
    results[str(count)] = {}
    expected = None
    for name, distance in variants.items():
        dbm.active_cluster_distance = distance
        dbm.directions = angle_directions if name.endswith("uniform_angle") else original_directions
        f = jax.jit(lambda p, q, key: dbm.estimate_potential(
            p, jnp.int32(count), q, key,
            outer_radius=320., walkers=128, max_hops=512, epsilon=.01))
        # Compile and warm; all variants use exactly the same seeds.
        for seed in (0, 1):
            jax.block_until_ready(f(positions, queries, jax.random.key(seed)))
        samples, output = [], []
        for seed in range(17003, 17013):
            key = jax.block_until_ready(jax.random.key(seed))
            start = time.perf_counter()
            answer = jax.block_until_ready(f(positions, queries, key))
            samples.append(time.perf_counter()-start)
            output.append(np.asarray(answer.potential))
            assert float(answer.unresolved.max()) == 0
        output = np.array(output)
        if expected is None:
            expected = output
        delta = float(np.max(np.abs(expected-output)))
        record = dict(median_ms=float(np.median(samples)*1000),
                      q25_ms=float(np.quantile(samples,.25)*1000),
                      q75_ms=float(np.quantile(samples,.75)*1000),
                      max_output_difference=delta, seconds=samples)
        reference = np.array(json.loads((OUT / "references.json").read_text())["jax"]["mean"])
        if count == 1024:
            record["rmse_vs_saved_reference"] = float(np.sqrt(np.mean((output-reference)**2)))
        results[str(count)][name] = record
        print(count, name, record["median_ms"], "output delta", delta, flush=True)
        (OUT / "distance-ablation.json").write_text(json.dumps(results, indent=2)+"\n")
dbm.active_cluster_distance = original
dbm.directions = original_directions
