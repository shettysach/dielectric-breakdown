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
        walkers=128, max_hops=512, epsilon=.01))
    for seed in (0, 1):
        jax.block_until_ready(f(p, q, jax.random.key(seed)))
    baseline = json.loads((OUT / f"timing-{count}.json").read_text())["jax"]
    runs = []
    for seed, old in zip(range(17003, 17013), baseline["runs"]):
        key = jax.block_until_ready(jax.random.key(seed))
        start = time.perf_counter()
        answer = jax.block_until_ready(f(p, q, key))
        elapsed = time.perf_counter()-start
        np.testing.assert_array_equal(answer.potential, old["potential"])
        np.testing.assert_array_equal(answer.unresolved, old["unresolved"])
        assert int(answer.hops) == old["hops"]
        runs.append(dict(seconds=elapsed, potential=np.asarray(answer.potential).tolist(),
                         unresolved=np.asarray(answer.unresolved).tolist(), hops=int(answer.hops)))
    median = float(np.median([x["seconds"] for x in runs])*1000)
    results[str(count)] = dict(median_ms=median, runs=runs,
        speedup=baseline["median_ms"]/median, exact_match=True)
    print(count, results[str(count)]["median_ms"], "ms; exact baseline match", flush=True)
    (OUT / "production-optimization.json").write_text(json.dumps(results, indent=2)+"\n")

# Check the high-walk-count accuracy configuration as well.
data = np.load(OUT / "cluster-1024.npz")
p, q = jax.block_until_ready((jnp.array(data["positions"]), jnp.array(data["queries"])))
f = jax.jit(lambda p, q, key: dbm.estimate_potential(
    p, jnp.int32(1024), q, key, outer_radius=320.,
    walkers=8192, max_hops=2048, epsilon=.002))
for seed, old in zip((17001, 17002), json.loads((OUT / "references.json").read_text())["jax"]["runs"]):
    answer = jax.block_until_ready(f(p, q, jax.random.key(seed)))
    np.testing.assert_array_equal(answer.potential, old["potential"])
    np.testing.assert_array_equal(answer.unresolved, old["unresolved"])
    assert int(answer.hops) == old["hops"]
print("Both 8192-walk references match baseline exactly", flush=True)

# Compare complete growth, including rejected proposals and repeated field solves.
baseline_commit = json.loads((OUT / "metadata.json").read_text())["project_commit"]
baseline = types.ModuleType("baseline_off_lattice")
exec(subprocess.check_output([
    "git", "show", f"{baseline_commit}:src/dielectric_breakdown/off_lattice.py"
], text=True), baseline.__dict__)
growth = {}
answers = []
for name, module in (("baseline", baseline), ("optimized", dbm)):
    state = module.initialize(1024, seed=7)
    options = dict(steps=255, eta=.65, outer_radius=320., candidates=32,
                   walkers=128, max_hops=512, epsilon=.01)
    jax.block_until_ready(module.simulate(state, **options))
    times = []
    for _ in range(3):
        start = time.perf_counter()
        answer = jax.block_until_ready(module.simulate(state, **options))
        times.append(time.perf_counter()-start)
    answers.append(answer)
    growth[name] = dict(seconds=times, median_seconds=float(np.median(times)))
for old, new in zip(answers[0][0], answers[1][0]):
    if jax.dtypes.issubdtype(old.dtype, jax.dtypes.prng_key):
        old, new = jax.random.key_data(old), jax.random.key_data(new)
    np.testing.assert_array_equal(old, new)
for old, new in zip(answers[0][1], answers[1][1]):
    np.testing.assert_array_equal(old, new)
growth["exact_match"] = True
growth["count"] = int(answers[1][0].count)
growth["speedup"] = growth["baseline"]["median_seconds"] / growth["optimized"]["median_seconds"]
(OUT / "production-growth-optimization.json").write_text(json.dumps(growth, indent=2)+"\n")
print("Growth:", growth, flush=True)
