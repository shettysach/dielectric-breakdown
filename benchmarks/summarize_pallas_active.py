"""Summarize the finished-group masking experiment."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "results/pallas-active"
lines = [
    "PALLAS FINISHED-GROUP SKIPPING",
    "RTX 5090; CUDA graph loop capture enabled for all variants.",
    "Same frozen inputs as the scaling benchmark: one cluster seed, three batches",
    "of 32 queries per size, 128 walks/query, epsilon .01, maximum 512 hops.",
    "Five warmups and 30 interleaved timing rounds per batch/backend; 90 timings",
    "per cell. Each round randomly permutes all batch/backend cases. The previous",
    "Pallas source is loaded from baseline-commit.txt; the baseline adapter ignores",
    "the new active hint. JAX is remeasured alongside both Pallas implementations.",
    "No geometry, sample budget, RNG or stopping criterion changes.",
    "",
    "Count | Before ms | After ms | JAX ms | Before/after [95% bootstrap CI]",
]
summary = {}
for n in (256,512,1024,2048,4096):
    data = json.loads((OUT / f"timing-{n}.json").read_text())
    before = np.array([[r["seconds"] for r in b["before"]] for b in data["batches"]])
    after = np.array([[r["seconds"] for r in b["after"]] for b in data["batches"]])
    rng = np.random.default_rng(20261202)
    b = rng.integers(0,3,(5000,3,1))
    r = rng.integers(0,30,(5000,3,30))
    ratios = np.median(before[b,r],axis=(1,2))/np.median(after[b,r],axis=(1,2))
    ci = np.quantile(ratios,[.025,.975])
    med = data["median_ms"]
    ratio = med["before"]/med["after"]
    summary[str(n)] = dict(median_ms=med,speedup=ratio,ci95=ci.tolist())
    lines.append(f"{n} | {med['before']:.3f} | {med['after']:.3f} | {med['jax']:.3f} | "
                 f"{ratio:.3f}x [{ci[0]:.3f}, {ci[1]:.3f}]")
growth = json.loads((OUT / "growth.json").read_text())
lines += [
    "",
    "Intervals resample query batches and paired rounds; they are conditional on",
    "this cluster seed, GPU and session, not universal performance guarantees.",
    "",
    "CORRECTNESS",
    "All 450 paired timed solves match the old Pallas potential, unfinished fraction",
    "and maximum hop count exactly. All 30 paired reference solves at 8192 walks,",
    "epsilon .002 and max_hops 2048 also match exactly, covering every saved query",
    "batch at every size. No hop extension or walk-budget reduction was used.",
    "The masked API returns infinity for inactive queries, including on fallback",
    "devices. Tests cover mixed masks, wholly finished groups, all-active/all-inactive",
    "batches, padded lengths, capacity masking, analytic voltage and seeded growth.",
    "All 14 simulation/CLI/Pallas tests pass on CPU and GPU.",
    "",
    "GROWTH",
    "255 attachments, capacity 1024, seed 7, eta .65, radius 1, outer radius 320,",
    "32 candidates, 128 walkers, epsilon .01, max_hops 512, Pallas backend.",
    "One warmup and five timed complete growth runs per variant; compilation excluded.",
    f"Median {growth['before']['median_seconds']:.6f} s -> {growth['after']['median_seconds']:.6f} s.",
    "All final state fields, RNG state and history arrays match exactly. The growth",
    "runs were measured sequentially, not interleaved; these timings are supporting",
    "evidence for this workload rather than a broad growth-speed claim.",
    "",
    "IMPLEMENTATION AND LIMITS",
    "A uniform GPU-block branch bypasses coordinate loads and distance reductions",
    "when all four walks in that block have finished. Mixed groups still compute",
    "their four distances. Query indices stay fixed: no compaction, no serial batching.",
    "Small-case Pallas overhead increased slightly; the default JAX backend remains",
    "unchanged. Benefits are larger at 4096 particles, where distance work costs more.",
    "No rendering or visualization was generated. The original scaling report remains",
    "a record of the earlier implementation and is not overwritten by this experiment.",
    "",
    "REPRODUCE",
    "XLA_FLAGS=--xla_gpu_enable_command_buffer=+WHILE UV_CACHE_DIR=/tmp/dielectric-uv-cache XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --extra cuda --extra pallas --no-sync python benchmarks/pallas_active.py",
    "UV_CACHE_DIR=/tmp/dielectric-uv-cache uv run --no-sync python benchmarks/summarize_pallas_active.py",
]
(OUT / "summary.json").write_text(json.dumps(summary,indent=2)+"\n")
(OUT / "report.txt").write_text("\n".join(lines)+"\n")
print("\n".join(lines[10:16]))
