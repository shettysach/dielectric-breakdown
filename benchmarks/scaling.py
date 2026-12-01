"""Interleaved three-solver scaling benchmark on real seed-7 clusters."""
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import jax
import numpy as np

from run import JaxCase, WosxCase, diagnostic_root, summarize

OUT = Path(__file__).parent / "results/scaling-2026-12-01"
ROOT = Path("/tmp/dielectric-wosx")
NAMES = ("wosx", "jax", "pallas")
SIZES = (256, 512, 1024, 2048, 4096)
REPEATS = 30


def save(name, data):
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=2)+"\n")


def gpu_state():
    return subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,utilization.gpu", "--format=csv"], text=True)


def make(name, p, q, *, epsilon=.01, hops=512, walks=128, root=ROOT, refined=False):
    if name == "wosx":
        return WosxCase(root, p, q, epsilon=epsilon, hops=hops,
                        segments=128 if refined else 64,
                        outer_segments=4096 if refined else 2048)
    return JaxCase(p, q, epsilon=epsilon, hops=hops, walks=walks,
                   distance_backend="pallas" if name == "pallas" else "jax")


def validate(name, run, walks):
    values = np.asarray(run["potential"])
    assert np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()
    if name == "wosx":
        assert all(n == walks for n in run["estimate_counts"])
    else:
        assert max(run["unresolved"]) < .001, run


def main():
    started = time.perf_counter()
    assert jax.devices()[0].platform == "gpu"
    save("metadata", dict(date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        python=platform.python_version(), platform=platform.platform(),
        devices=str(jax.devices()), xla_flags=os.environ.get("XLA_FLAGS"),
        packages={n:metadata.version(n) for n in ("jax", "jaxlib", "wosx", "numpy", "shapely", "nvidia-cuda-nvrtc", "jax-cuda13-plugin", "jax-cuda13-pjrt")},
        wosx_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        project_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       (Path("src/dielectric_breakdown/off_lattice.py"), Path("src/dielectric_breakdown/pallas.py"), Path(__file__))},
        settings=dict(sizes=SIZES, seed=7, eta=.65, outer_radius=320., particle_radius=1.,
            queries=32, query_batches=3, walks=128, max_hops=512, epsilon=.01,
            warmups=5, repeats=REPEATS, randomized_order_seed=20261201,
            dtype="float32", persistent_threads=True, resident_threads=131072,
            russian_roulette=False, gradient_control=False, gradient_antithetic=False),
        gpu_start=gpu_state()))
    rng = np.random.default_rng(20261201)
    for count in SIZES:
        data = np.load(OUT / f"cluster-{count}.npz")
        p, batches = data["positions"], data["queries"]
        assert p.shape == (count, 2) and batches.shape == (3, 32, 2)
        for q in batches:
            assert np.all(np.linalg.norm(q[:,None]-p[None,:],axis=-1).min(axis=1) >= 2*(1-1e-5))
            assert np.all(np.linalg.norm(q,axis=1)+1 < 320)
        result = dict(count=count, capacity=count, gpu_before=gpu_state(), batches=[])
        cases = {}
        for b, q in enumerate(batches):
            row = {}
            for name in rng.permutation(NAMES):
                case = make(name, p, q)
                if name != "wosx":
                    case.index = b*100000
                cases[b,name] = case
                warmups = [case.run(128) for _ in range(5)]
                for run in warmups:
                    validate(name, run, 128)
                row[name] = dict(setup=case.info, warmups=warmups, runs=[])
            result["batches"].append(row)
        # Each round visits all batches/backends in a fresh random order.
        result["execution_order"] = []
        keys = list(cases)
        for repeat in range(REPEATS):
            order = [keys[i] for i in rng.permutation(len(keys))]
            result["execution_order"].append(order)
            for b, name in order:
                run = cases[b,name].run(128)
                validate(name, run, 128)
                result["batches"][b][name]["runs"].append(run)
        result["summary"] = {name:summarize([r for b in result["batches"] for r in b[name]["runs"]]) for name in NAMES}
        result["gpu_after"] = gpu_state()
        save(f"timing-{count}", result)
        print("TIMING", count, result["summary"], flush=True)
        cases.clear()
        del case

        # Independent high-walk-count references for every measured query batch.
        refs = []
        for b, q in enumerate(batches):
            row = {}
            for name in NAMES:
                case = make(name, p, q, epsilon=.002, hops=2048, walks=8192)
                if name != "wosx":
                    case.index = 1000000+b*100000
                runs = [case.run(8192) for _ in range(2)]
                for run in runs:
                    validate(name, run, 8192)
                row[name] = dict(setup=case.info, runs=runs,
                                  mean=np.mean([r["potential"] for r in runs],axis=0).tolist())
                print("REFERENCE", count, b, name, [r["seconds"] for r in runs], flush=True)
                del case
            refs.append(row)
            save(f"references-{count}", refs)
        # Diagnostic shader changes terminal contribution to unfinished indicator.
        diag = make("wosx", p, batches.reshape(-1,2), root=diagnostic_root(ROOT))
        diagnostic_runs = [diag.run(128) for _ in range(10)]
        assert max(max(r["potential"]) for r in diagnostic_runs) < .001
        save(f"unfinished-{count}", dict(setup=diag.info, runs=diagnostic_runs))
        del diag
        if count == 1024:
            sensitivity = {}
            for name in NAMES:
                case = make(name, p, batches[0], epsilon=.001, hops=2048, walks=8192)
                if name != "wosx":
                    case.index = 1000000
                sensitivity[name] = dict(setup=case.info, runs=[case.run(8192) for _ in range(2)])
                del case
            case = make("wosx", p, batches[0], epsilon=.002, hops=2048, walks=8192, refined=True)
            sensitivity["wosx_refined"] = dict(setup=case.info, runs=[case.run(8192) for _ in range(2)])
            save("sensitivity-1024", sensitivity)
            del case
    save("completion", dict(seconds=time.perf_counter()-started, gpu_end=gpu_state()))
    print("FINISHED", time.perf_counter()-started, flush=True)


if __name__ == "__main__":
    main()
