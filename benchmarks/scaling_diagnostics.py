"""Analytic voltage check and reference-budget WoSX truncation diagnostics."""
import numpy as np

from run import JaxCase, WosxCase, diagnostic_root
from scaling import OUT, ROOT, NAMES, SIZES, save

p = np.zeros((1, 2), np.float32)
q = np.array([[2., 0.], [4., 0.], [8., 0.]], np.float32)
analytic = dict(expected=[.25, .5, .75])
for name in NAMES:
    case = (WosxCase(ROOT, p, q, outer=16., epsilon=.002, hops=2048) if name == "wosx"
            else JaxCase(p, q, outer=16., epsilon=.002, hops=2048, walks=8192,
                         distance_backend="pallas" if name == "pallas" else "jax"))
    run = case.run(8192)
    assert np.max(np.abs(np.array(run["potential"])-analytic["expected"])) < .025
    analytic[name] = dict(setup=case.info, run=run)
    del case
save("analytic", analytic)
root = diagnostic_root(ROOT)
for count in SIZES:
    data = np.load(OUT / f"cluster-{count}.npz")
    case = WosxCase(root, data["positions"], data["queries"].reshape(-1,2),
                     epsilon=.002, hops=2048)
    runs = [case.run(8192) for _ in range(2)]
    for run in runs:
        assert run["estimate_counts"] == [8192]*96
        assert max(run["potential"]) < .001
    save(f"reference-unfinished-{count}", dict(setup=case.info, runs=runs))
    print("REFERENCE UNFINISHED", count, max(max(r["potential"]) for r in runs), flush=True)
    del case
