"""Remeasure both solvers with GPU loop capture enabled for JAX.

Run with the uv dependencies and XLA flag documented in device-loop-report.txt.
"""
import json
from pathlib import Path

import numpy as np

from run import JaxCase, WosxCase, summarize

out = Path(__file__).parent / "results"
results = {}
for count in (256, 1024, 1083):
    data = np.load(out / f"cluster-{count}.npz")
    p, q = data["positions"], data["queries"]
    result = {}
    for name, case in (
        ("jax", JaxCase(p, q)),
        ("wosx", WosxCase(Path("/tmp/dielectric-wosx"), p, q)),
    ):
        for _ in range(2):
            case.run(128)
        runs = [case.run(128) for _ in range(10)]
        if name == "jax":
            original = json.loads((out / f"timing-{count}.json").read_text())["jax"]["runs"]
            for actual, expected in zip(runs, original):
                np.testing.assert_array_equal(actual["potential"], expected["potential"])
                np.testing.assert_array_equal(actual["unresolved"], expected["unresolved"])
                assert actual["hops"] == expected["hops"]
        else:
            assert all(x["estimate_counts"] == [128]*32 for x in runs)
        result[name] = dict(setup=case.info, runs=runs, **summarize(runs))
        print(count, name, summarize(runs), flush=True)
    result["ratio"] = result["jax"]["median_ms"] / result["wosx"]["median_ms"]
    results[str(count)] = result
    (out / "device-loop-comparison.json").write_text(json.dumps(results, indent=2)+"\n")
