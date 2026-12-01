"""Interleaved before/after validation for Pallas's finished-group skipping."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
import types

import jax
import jax.numpy as jnp
import numpy as np

from dielectric_breakdown import off_lattice as dbm
from dielectric_breakdown import pallas

OUT = Path(__file__).parent / "results/pallas-active"
DATA = Path(__file__).parent / "results/scaling-2026-12-01"
commit = (OUT / "baseline-commit.txt").read_text().strip()
old = types.ModuleType("pallas_before_active")
old.__package__ = "dielectric_breakdown"
exec(subprocess.check_output(["git", "show", f"{commit}:src/dielectric_breakdown/pallas.py"], text=True), old.__dict__)
masked = pallas.cluster_distance
unmasked = lambda p, x, n, **kwargs: old.cluster_distance(p, x, n)


def save(name, data):
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=2)+"\n")


def compile_case(name, p, q, *, walkers=128, epsilon=.01, hops=512):
    # Resolve the chosen implementation at trace time, not during GPU execution.
    pallas.cluster_distance = unmasked if name == "before" else masked
    backend = "jax" if name == "jax" else "pallas"
    f = jax.jit(lambda p, q, key: dbm.estimate_potential(
        p, jnp.int32(len(p)), q, key, outer_radius=320., walkers=walkers,
        epsilon=epsilon, max_hops=hops, distance_backend=backend))
    compiled = f.lower(p, q, jax.random.key(0)).compile()
    pallas.cluster_distance = masked
    return compiled


def solve(f, p, q, seed):
    key = jax.block_until_ready(jax.random.key(seed))
    start = time.perf_counter()
    answer = jax.block_until_ready(f(p, q, key))
    elapsed = time.perf_counter()-start
    return dict(seconds=elapsed, potential=np.asarray(answer.potential).tolist(),
                unresolved=np.asarray(answer.unresolved).tolist(), hops=int(answer.hops))


def equal(a, b):
    for field in ("potential", "unresolved", "hops"):
        np.testing.assert_array_equal(a[field], b[field])


assert jax.devices()[0].platform == "gpu"
save("metadata", dict(baseline_commit=commit, device=str(jax.devices()),
    warmups=5, repeats=30, query_batches=3, seed=20261202,
    current_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    (Path("src/dielectric_breakdown/pallas.py"), Path("src/dielectric_breakdown/off_lattice.py"))},
    gpu=subprocess.check_output(["nvidia-smi"],text=True)))
rng = np.random.default_rng(20261202)
for count in (256,512,1024,2048,4096):
    data = np.load(DATA / f"cluster-{count}.npz")
    p = jax.block_until_ready(jnp.array(data["positions"]))
    batches, cases = [], {}
    for b, queries in enumerate(data["queries"]):
        q = jax.block_until_ready(jnp.array(queries))
        row = {}
        for name in ("before", "after", "jax"):
            f = compile_case(name,p,q)
            for seed in range(5):
                jax.block_until_ready(f(p,q,jax.random.key(seed)))
            cases[b,name] = (f,q)
            row[name] = []
        batches.append(row)
    order_log = []
    keys = list(cases)
    for repeat in range(30):
        order = [keys[i] for i in rng.permutation(len(keys))]
        order_log.append(order)
        for b, name in order:
            f,q = cases[b,name]
            batches[b][name].append(solve(f,p,q,20000+b*100000+repeat))
    for row in batches:
        for a,b in zip(row["before"],row["after"]):
            equal(a,b)
    medians = {name:float(np.median([r["seconds"] for b in batches for r in b[name]])*1000)
               for name in ("before", "after", "jax")}
    save(f"timing-{count}", dict(count=count, batches=batches, median_ms=medians,
                                order=order_log, exact_match=True))
    print("TIMING",count,medians,flush=True)
    cases.clear()
    refs = []
    for b, queries in enumerate(data["queries"]):
        q = jax.block_until_ready(jnp.array(queries))
        row = {}
        for name in ("before", "after"):
            f = compile_case(name,p,q,walkers=8192,epsilon=.002,hops=2048)
            row[name] = [solve(f,p,q,1000000+b*100000+i) for i in (1,2)]
        for a,b in zip(row["before"],row["after"]):
            equal(a,b)
        refs.append(row)
    save(f"references-{count}", refs)
    print("REFERENCES", count, "exact", flush=True)

# Check the full growth path with the same outer CUDA graph configuration.
growth = {}
answers = []
state = dbm.initialize(1024,seed=7)
options = dict(steps=255,eta=.65,outer_radius=320.,candidates=32,walkers=128,
               max_hops=512,epsilon=.01,distance_backend="pallas")
for name in ("before", "after"):
    pallas.cluster_distance = unmasked if name == "before" else masked
    f = jax.jit(lambda s: dbm.simulate.__wrapped__(s,**options)).lower(state).compile()
    pallas.cluster_distance = masked
    jax.block_until_ready(f(state))
    times = []
    for _ in range(5):
        start = time.perf_counter()
        answer = jax.block_until_ready(f(state))
        times.append(time.perf_counter()-start)
    growth[name] = dict(seconds=times,median_seconds=float(np.median(times)))
    answers.append(answer)
for a,b in zip(answers[0][0],answers[1][0]):
    if jax.dtypes.issubdtype(a.dtype,jax.dtypes.prng_key):
        a,b = jax.random.key_data(a),jax.random.key_data(b)
    np.testing.assert_array_equal(a,b)
for a,b in zip(answers[0][1],answers[1][1]):
    np.testing.assert_array_equal(a,b)
growth["exact_match"] = True
save("growth",growth)
print("GROWTH",growth,flush=True)
