"""Validate production estimates against saved baseline results and time them."""
import json
from pathlib import Path
import time
import subprocess
import types

import jax
import jax.numpy as jnp
import numpy as np

from dielectric_breakdown import off_lattice as dbm

OUT = Path(__file__).resolve().parent / "results"
assert jax.devices()[0].platform == "gpu"
results = {}
for count in (256, 1024, 1083):
    data = np.load(OUT / f"cluster-{count}.npz")
    p, q = jax.block_until_ready((jnp.array(data["positions"]), jnp.array(data["queries"])))
    f = jax.jit(lambda p, q, key: dbm.estimate_potential(
        p, jnp.int32(count), q, key, outer_radius=320.,
        walkers=128, max_hops=512, epsilon=.01, distance_backend="pallas"))
    for seed in (0, 1):
        jax.block_until_ready(f(p, q, jax.random.key(seed)))
    baseline = json.loads((OUT / f"timing-{count}.json").read_text())["jax"]
    runs = []
    for seed, old in zip(range(17003, 17013), baseline["runs"]):
        key = jax.block_until_ready(jax.random.key(seed))
        start = time.perf_counter()
        answer = jax.block_until_ready(f(p, q, key))
        elapsed = time.perf_counter()-start
        np.testing.assert_allclose(answer.potential, old["potential"], atol=.025)
        np.testing.assert_array_equal(answer.unresolved, old["unresolved"])

        runs.append(dict(seconds=elapsed, potential=np.asarray(answer.potential).tolist(),
                         unresolved=np.asarray(answer.unresolved).tolist(), hops=int(answer.hops)))
    reference_solve = jax.jit(lambda p, q, key: dbm.estimate_potential(
        p, jnp.int32(count), q, key, outer_radius=320.,
        walkers=128, max_hops=512, epsilon=.01))
    for seed in (0, 1):
        jax.block_until_ready(reference_solve(p, q, jax.random.key(seed)))
    reference_times = []
    for seed in range(17003, 17013):
        key = jax.block_until_ready(jax.random.key(seed))
        start = time.perf_counter()
        jax.block_until_ready(reference_solve(p, q, key))
        reference_times.append(time.perf_counter()-start)
    median = float(np.median([x["seconds"] for x in runs])*1000)
    results[str(count)] = dict(median_ms=median, runs=runs,
        speedup=baseline["median_ms"]/median,
        jax_median_ms=float(np.median(reference_times)*1000), max_voltage_difference=float(np.max(np.abs(np.array([r["potential"] for r in runs])-np.array([r["potential"] for r in baseline["runs"]])))))
    print(count, results[str(count)]["median_ms"], "ms; voltage check passed", flush=True)
    (OUT / "pallas-validation.json").write_text(json.dumps(results, indent=2)+"\n")

# Check the high-walk-count accuracy configuration as well.
data = np.load(OUT / "cluster-1024.npz")
p, q = jax.block_until_ready((jnp.array(data["positions"]), jnp.array(data["queries"])))
f = jax.jit(lambda p, q, key: dbm.estimate_potential(
    p, jnp.int32(1024), q, key, outer_radius=320.,
    walkers=8192, max_hops=2048, epsilon=.002, distance_backend="pallas"))
for seed, old in zip((17001, 17002), json.loads((OUT / "references.json").read_text())["jax"]["runs"]):
    answer = jax.block_until_ready(f(p, q, jax.random.key(seed)))
    np.testing.assert_allclose(answer.potential, old["potential"], atol=.0039)
    np.testing.assert_array_equal(answer.unresolved, old["unresolved"])

print("Both 8192-walk references passed voltage checks", flush=True)

