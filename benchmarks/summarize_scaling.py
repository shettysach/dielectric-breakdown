"""Summarize the three-solver scaling run without visualization."""
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "results/scaling-2026-12-01"
NAMES = ("wosx", "jax", "pallas")
SIZES = (256, 512, 1024, 2048, 4096)


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))


def ratio_ci(timing, numerator, denominator):
    # Resample query batches, then paired timing rounds within each batch.
    rng = np.random.default_rng(20261201)
    x = np.array([[r["seconds"] for r in b[numerator]["runs"]] for b in timing["batches"]])
    y = np.array([[r["seconds"] for r in b[denominator]["runs"]] for b in timing["batches"]])
    bs = rng.integers(0, 3, (5000, 3, 1))
    rs = rng.integers(0, 30, (5000, 3, 30))
    ratios = np.median(x[bs,rs], axis=(1,2))/np.median(y[bs,rs], axis=(1,2))
    return np.quantile(ratios, [.025, .975]).tolist()


meta = read("metadata")
summary = {}
lines = [
    "THREE-SOLVER SCALING BENCHMARK: 256 TO 4096 ACTUAL PARTICLES",
    f"Started {meta['date']}; completed in {read('completion')['seconds']:.2f} seconds (main run).",
    "NVIDIA GeForce RTX 5090, 595.99.02 driver, CUDA 13.2; shared desktop GPU.",
    "Python 3.12.13; JAX/jaxlib 0.12.1; WoSX 1.0; NumPy 2.5.5; Shapely 2.2.0;",
    "NVRTC pinned to 13.2.86. Full versions/source hashes/hardware samples: metadata.json.",
    "",
    "MEDIAN SOLVE LATENCY IN MILLISECONDS [Q25, Q75]",
    "Particles | WoSX | JAX | JAX + Pallas | Pallas speedup over JAX [95% bootstrap CI]",
]
for n in SIZES:
    t = read(f"timing-{n}")
    s = t["summary"]
    assert len(t["batches"]) == 3
    for batch in t["batches"]:
        for name in NAMES:
            assert len(batch[name]["runs"]) == 30 and len(batch[name]["warmups"]) == 5
    ci = ratio_ci(t, "jax", "pallas")
    ratio = s["jax"]["median_ms"]/s["pallas"]["median_ms"]
    cells = [f"{s[name]['median_ms']:.3f} [{s[name]['q25_ms']:.3f}, {s[name]['q75_ms']:.3f}]" for name in NAMES]
    lines.append(f"{n} | "+" | ".join(cells)+f" | {ratio:.3f}x [{ci[0]:.3f}, {ci[1]:.3f}]")
    summary[str(n)] = dict(latency=s, pallas_speedup=ratio, pallas_speedup_ci95=ci,
        jax_over_wosx=s["jax"]["median_ms"]/s["wosx"]["median_ms"],
        pallas_over_wosx=s["pallas"]["median_ms"]/s["wosx"]["median_ms"])
lines += [
    "",
    "90 timed solves per backend and size: three independent saved query batches",
    "with 30 timing rounds each. 1350 timed solves total, plus 225 warmups.",
    "Every round randomly permutes all nine batch/backend cases. Seeds and execution",
    "order are saved. JAX and Pallas use matching fresh seeds per batch and repeat;",
    "WoSX reseeds from its clock while resetting statistics outside timing.",
    "The confidence intervals resample query batches and paired rounds. They are",
    "conditional on this cluster seed and hardware session; they do not establish",
    "performance variability across independently grown clusters or GPUs.",
    "",
    "PER-QUERY-BATCH MEDIANS (ms; batches 0 / 1 / 2)",
]
for n in SIZES:
    t = read(f"timing-{n}")
    lines.append(str(n)+": "+"; ".join(name+" "+" / ".join(
        f"{np.median([r['seconds'] for r in b[name]['runs']])*1000:.3f}" for b in t["batches"])
        for name in NAMES))
lines += [
    "",
    "ACCURACY AT EVERY SIZE",
    "For each backend and each query batch, two independent reference solves use",
    "8192 walks/query, epsilon .002 and max_hops 2048. Their average is that backend's",
    "reference. 90 reference solves total, separate from timed solves.",
    "All three backends are scored against the SAME JAX reference (exact disks).",
    "This remains a Monte Carlo reference, not ground truth: worst-case SE .0039.",
    "Own-reference RMSE is also given. Reference disagreement includes MC noise and",
    "WoSX polygon geometry differences. JAX/Pallas references share seed streams and",
    "must not be treated as independent when estimating reference uncertainty.",
    "Count | Backend | Common-ref RMSE | Bias | Zero estimates | Own-ref RMSE | Ref repeat RMSE | Ref disagreement vs JAX",
]
for n in SIZES:
    t, refs = read(f"timing-{n}"), read(f"references-{n}")
    summary[str(n)]["accuracy"] = {}
    for name in NAMES:
        values = np.array([[r["potential"] for r in b[name]["runs"]] for b in t["batches"]])
        common = np.array([r["jax"]["mean"] for r in refs])[:,None,:]
        own = np.array([r[name]["mean"] for r in refs])[:,None,:]
        repeats = np.array([[r["potential"] for r in b[name]["runs"]] for b in refs])
        a = dict(rmse=rmse(values,common), mean_bias=float(np.mean(values-common)),
            zero_frequency=float(np.mean(values==0)), own_reference_rmse=rmse(values,own),
            reference_repeat_rmse=rmse(repeats[:,0],repeats[:,1]),
            reference_disagreement=rmse(own,common))
        summary[str(n)]["accuracy"][name] = a
        lines.append(f"{n} | {name} | {a['rmse']:.6f} | {a['mean_bias']:+.6f} | "
                     f"{a['zero_frequency']*100:.2f}% | {a['own_reference_rmse']:.6f} | "
                     f"{a['reference_repeat_rmse']:.6f} | {a['reference_disagreement']:.6f}")
lines += ["", "MAXIMUM OBSERVED UNFINISHED-WALK FRACTIONS (per query)",
          "Count | Timed JAX | Timed Pallas | WoSX diagnostic | Ref JAX | Ref Pallas | Ref WoSX diagnostic"]
for n in SIZES:
    t, refs = read(f"timing-{n}"), read(f"references-{n}")
    fractions = []
    for name in ("jax", "pallas"):
        fractions.append(max(max(r["unresolved"]) for b in t["batches"] for r in b[name]["runs"]))
    fractions.append(max(max(r["potential"]) for r in read(f"unfinished-{n}")["runs"]))
    for name in ("jax", "pallas"):
        fractions.append(max(max(r["unresolved"]) for b in refs for r in b[name]["runs"]))
    fractions.append(max(max(r["potential"]) for r in read(f"reference-unfinished-{n}")["runs"]))
    summary[str(n)]["unfinished"] = fractions
    lines.append(str(n)+" | "+" | ".join(f"{v:g}" for v in fractions))
lines += [
    "WoSX diagnostics use a separate shader copy whose terminal contribution is the",
    "indicator for ExceededMaxWalkLength. These are independent samples, not counters",
    "from the exact timed walks. All requested estimate counts were returned; no",
    "escaped/dropped walks. No hop extension was required. Observed zero is not a",
    "guarantee of a zero true probability. JAX truncates to zero; original WoSX",
    "projects unfinished walks onto the boundary.",
    "",
    "MEDIUM-CASE SENSITIVITY (batch 0)",
]
sens = read("sensitivity-1024")
refs = read("references-1024")[0]
for name in NAMES:
    tight = np.mean([r["potential"] for r in sens[name]["runs"]],axis=0)
    lines.append(f"{name}: epsilon .002 -> .001 reference change RMSE {rmse(tight,refs[name]['mean']):.6f}")
refined = np.mean([r["potential"] for r in sens["wosx_refined"]["runs"]],axis=0)
lines.append(f"WoSX 64 -> 128 particle segments / 2048 -> 4096 outer segments: change RMSE {rmse(refined,refs['wosx']['mean']):.6f}")
lines += ["", "ANALYTIC ANNULUS CHECK: radius-1 seed, radius-16 electrode, 8192 walks/query",
          "Query radii 2, 4, 8; expected 0.25, 0.5, 0.75."]
for name in NAMES:
    lines.append(name+": "+", ".join(f"{v:.6f}" for v in read("analytic")[name]["run"]["potential"]))
lines += [
    "",
    "GEOMETRY AND SETUP COSTS (mean seconds across three query batches)",
    "Count | boundary segments | JAX transfer/compile | Pallas transfer/compile | polygons | WoSX task/BVH/transfer | WoSX solver compile/validation",
]
for n in SIZES:
    batches = read(f"timing-{n}")["batches"]
    def mean(name, field):
        return np.mean([b[name]["setup"][field] for b in batches])
    segments = batches[0]["wosx"]["setup"]["segments"]
    summary[str(n)]["segments"] = segments
    lines.append(f"{n} | {segments} | {mean('jax','transfer_compile_s'):.4f} | "
        f"{mean('pallas','transfer_compile_s'):.4f} | {mean('wosx','polygon_construction_s'):.4f} | "
        f"{mean('wosx','task_bvh_compile_transfer_s'):.4f} | {mean('wosx','solver_compile_validation_s'):.4f}")
lines += [
    "Setup buckets contain multiple operations; individual transfer and compilation",
    "costs are not separately isolated. Internal CPU BVH build timings are in run.log.",
    "WoSX reset/RNG/upload costs are recorded per repeat outside solve timing.",
    "Resident inputs and explicit completion synchronization are used throughout.",
    "WoSX's internal per-solve global-counter reset is included in its solve call.",
    "Rendering, readback for reports and file output are outside solve timing.",
    "",
    "INPUTS AND FAIRNESS",
    "Actual active counts and JAX capacities: 256,512,1024,2048,4096. Pallas's padded",
    "capacity equals actual capacity at every size: there is no power-of-two padding",
    "cliff in these cases. Shapes and query locations change with growth, so these",
    "are workload scaling measurements, not an isolated particle-count microbenchmark.",
    "One radial cluster, seed 7, eta .65, particle radius 1, outer radius 320, grown",
    "in 64-step chunks using JAX. Snapshot-only retry budget increased from 8 to 256",
    "to avoid the previous stochastic sampling stop. No substitution of smaller sizes.",
    "Growth reached 4096 after ~10.83 s including compilation. Saved three batches",
    "of 32 valid contact-center queries at each size, NumPy default_rng(7+count).",
    "Input audit checks parent contacts, pairwise nonoverlap, candidate contacts,",
    "electrode clearance, shapes and SHA256 hashes. Positions/parents/queries/keys",
    "are retained in NPZ files. See input-audit.json and preparation-settings.json.",
    "Float32 scalar voltage; cluster=0, outer electrode=1; source=absorption=0.",
    "JAX and Pallas share the same walk and RNG implementation; CUDA graph loop",
    "capture enabled for both. Pallas specializes nearest-center distances only.",
    "WoSX uses CUDA Walk on Spheres, persistent threads ON, 131072 resident threads,",
    "Russian roulette OFF, gradient control and antithetic variates OFF.",
    "WoSX geometry: Boolean union of inscribed disk polygons with shared contact",
    "vertices, then subtraction from the outer polygon; oriented domain loops.",
    "All query batches pass Shapely and WoSX signed-distance inside checks; the seed",
    "center and an external electrode probe pass outside checks. Base circle counts",
    "are 64 particle / 2048 electrode segments; added contact vertices prevent gaps.",
    "JAX uses exact disks and steps .999 times the sphere radius; WoSX uses polygons",
    "and the full radius, with a different RNG. Geometry bias and MC uncertainty",
    "remain relevant when interpreting small accuracy differences.",
    "",
    "LIMITATIONS",
    "One growth seed, three query batches, one shared display GPU; no universal",
    "performance claim. Clocks/temperature/power samples are stored before/after",
    "each size; clocks were not locked. Random order reduces order effects but does",
    "not eliminate system noise. Heavy screening produces many zero estimates, so",
    "small aggregate absolute RMSE does not establish uniformly small relative error.",
    "Equal walk counts, not matched-error optimization. Full growth, dynamic polygon",
    "union updates and BVH update latency are not included in the solve comparison.",
    "No visualization was generated.",
    "",
    "REPRODUCE: bash benchmarks/run_scaling.sh",
    "Requires pinned WoSX source setup from benchmarks/run.sh. All Python/package",
    "installation and execution use uv; no pip. Complete raw inputs, repeated",
    "measurements, references, setup costs, diagnostics and metadata are retained.",
]
(OUT / "summary.json").write_text(json.dumps(summary,indent=2)+"\n")
(OUT / "report.txt").write_text("\n".join(lines)+"\n")
files = [p for p in OUT.iterdir() if p.is_file() and p.name != "checksums.sha256"]
(OUT / "checksums.sha256").write_text("".join(
    f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(files)))
print("\n".join(lines[:15]))
