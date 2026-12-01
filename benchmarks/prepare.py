"""Grow and checkpoint the seed-7 benchmark cluster on CUDA."""
import json
import time
from pathlib import Path

import jax
import numpy as np

from dielectric_breakdown import off_lattice as dbm

out = Path(__file__).parent / "results"
out.mkdir(exist_ok=True)
assert jax.devices()[0].platform == "gpu", jax.devices()
state = dbm.initialize(4096, seed=7)
start = time.perf_counter()
for target in (256, 1024, 2048, 4096):
    while int(state.count) < target and bool(state.active):
        steps = min(64, target - int(state.count))
        t = time.perf_counter()
        state, history = jax.block_until_ready(dbm.simulate(
            state, steps=steps, eta=0.65, outer_radius=320., candidates=32,
            walkers=128, max_hops=512, epsilon=0.01,
        ))
        print(json.dumps(dict(count=int(state.count), seconds=time.perf_counter()-t,
                              elapsed=time.perf_counter()-start,
                              unresolved=float(history.unresolved.max()))), flush=True)
    count = int(state.count)
    positions = np.asarray(state.positions)[:count]
    parents = np.asarray(state.parents)[:count]
    rng = np.random.default_rng(7 + count)
    queries = []
    query_parents = []
    for _ in range(1000000):
        parent = rng.integers(count)
        angle = rng.uniform(0, 2*np.pi)
        q = (positions[parent] + 2*np.array([np.cos(angle), np.sin(angle)])).astype(np.float32)
        if np.linalg.norm(q) + 1 >= 320:
            continue
        if np.min(np.linalg.norm(positions-q, axis=1)) < 2*(1-1e-5):
            continue
        queries.append(q)
        query_parents.append(parent)
        if len(queries) == 32:
            break
    assert len(queries) == 32
    np.savez(out / f"cluster-{count}.npz", positions=positions, parents=parents,
             queries=np.array(queries), query_parents=query_parents,
             key=jax.random.key_data(state.key), seed=7, eta=.65,
             preparation_seconds=time.perf_counter()-start)
    (out / "preparation-settings.json").write_text(json.dumps(dict(
        seed=7, eta=.65, allocated_capacity=4096, candidates=32, walkers=128,
        max_hops=512, epsilon=.01, max_proposals=8, geometry="radial",
        particle_radius=1., outer_radius=320., count=count,
        active=bool(state.active), seconds=time.perf_counter()-start), indent=2)+"\n")
    print(f"Saved snapshot {count}", flush=True)
    if not bool(state.active):
        break
