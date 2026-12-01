"""Generate a plain text report from saved measurements; no visualization."""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results"


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def rmse(a, b):
    return float(np.sqrt(np.mean((np.array(a)-np.array(b))**2)))


meta = read("metadata")
lines = [
    "JAX / WoSX frozen-cluster CUDA benchmark",
    f"Measured {meta['date']}; NVIDIA GeForce RTX 5090, driver 595.99.02 (CUDA 13.2).",
    "Python 3.12.13; uv 0.12.21; JAX/jaxlib 0.12.1; WoSX 1.0; Slang 2026.16.1;",
    "NumPy 2.5.5; Shapely 2.2.0; NVRTC pinned to 13.2.86.",
    f"Project commit: {meta['project_commit']}",
    f"WoSX commit: {meta['wosx_commit']}",
    "Full dependency versions, OS and submodule commits: environment.json.",
    "",
    "RESULTS (solve latency only, milliseconds)",
    "Actual count / JAX capacity | JAX median [Q25, Q75] | WoSX median [Q25, Q75] | ratio JAX/WoSX | segments",
]
for n in (256, 1024, 1083):
    d = read(f"timing-{n}")
    j, w = d["jax"], d["wosx"]
    lines.append(f"{n:4} / {n:4} | {j['median_ms']:.3f} [{j['q25_ms']:.3f}, {j['q75_ms']:.3f}] | "
                 f"{w['median_ms']:.3f} [{w['q25_ms']:.3f}, {w['q75_ms']:.3f}] | "
                 f"{j['median_ms']/w['median_ms']:.2f}x | {w['setup']['segments']}")
lines += [
    "",
    "Every case: 32 saved valid candidate centers; 128 walks/candidate; 512 hops;",
    "epsilon 0.01 absolute; float32; cluster voltage 0; outer electrode voltage 1;",
    "zero source and absorption; two warmups and ten timed repeats per implementation.",
    "WoSX: CUDA, Walk on Spheres, persistent threads ON, 131072 resident threads,",
    "Russian roulette OFF, gradient control and antithetic variates OFF.",
    "Each repeat uses fresh RNG state and reset accumulators. JAX seeds are explicit;",
    "WoSX re-populates samples to reseed from its clock and reset all statistics.",
    "Inputs are resident before timing; both sides synchronize completion.",
    "WoSX solve includes its own global-counter reset and synchronous dispatch;",
    "sample upload/RNG seeding/statistics reset and output readback are excluded.",
    "JAX timings include Python dispatch and block_until_ready. No rendering or plots.",
    "",
    "INPUT PREPARATION AND DEVIATIONS",
    "No saved snapshots were available. Grew one radial cluster with seed 7, eta 0.65,",
    "radius 1, outer radius 320; capacity 4096, 32 candidates, 128 walkers, 512 hops,",
    "epsilon 0.01 and max_proposals 8, using the existing simulate implementation.",
    "Growth stopped at count 1083 after ~12.29 seconds (including compilation).",
    "Maximum center radius was 76.914, far short of the electrode: this is the",
    "documented sampling failure, not physical arrest. Saved 256, 1024 and 1083.",
    "The 4096 target and 2048 fallback remain unmeasured; 1083 is the actual early-stop",
    "large case, and must not be interpreted as a 4096-particle measurement.",
    "Query RNG: NumPy default_rng(7+count). Uniform parent and angle proposals at",
    "contact distance 2; reject overlap below 2*(1-1e-5) or radius(query)+1 >= 320.",
    "Saved positions, parents, query parents, queries and growth PRNG keys in NPZ.",
    "The same saved queries and positions were used by both implementations.",
    "",
    "GEOMETRY ADAPTER",
    "Inscribed circles start with 64 particle segments and 2048 outer segments.",
    "All parent contacts get shared midpoint vertices, removing inscribed-polygon",
    "gaps. Near-contact perturbation is <=1e-5; Boolean disk-polygon union removes",
    "internal edges. Domain loops are oriented outer CCW / holes CW.",
    "All 32 queries tested inside by Shapely and WoSX signed distance; the seed",
    "center and a point outside the electrode tested outside. Every parent bond",
    "and query contact was validated. Contact counts were N-1 at all sizes.",
    "Additional contact vertices account for segment counts above 64*N+2048.",
    "",
    "ACCURACY (1024 snapshot, absolute voltage units)",
    "References: two independent 8192-walk estimates per solver, epsilon 0.002,",
    "2048 hops; reference is their average. Worst-case standard error ~0.0039.",
]
refs = read("references")
sens = read("sensitivity")
common = np.mean([refs[s]["mean"] for s in ("jax", "wosx")], axis=0)
for name in ("jax", "wosx"):
    d = refs[name]
    base = np.array(d["mean"])
    runs = [x["potential"] for x in d["runs"]]
    tight = np.mean([x["potential"] for x in sens[name+"_epsilon_001"]["runs"]], axis=0)
    timed = np.array([x["potential"] for x in read("timing-1024")[name]["runs"]])
    lines += [f"{name}: RMSE {d['rmse']:.7f}; mean bias {d['mean_bias']:+.7f}; "
              f"zero-estimate frequency {100*d['zero_frequency']:.3f}% (320 estimates).",
              f"  Reference repeat RMSE {rmse(*runs):.7f}; tighter epsilon 0.001 change RMSE "
              f"{rmse(base, tight):.7f}; RMSE vs pooled two-solver reference {rmse(timed,common):.7f}.",
              "  Reference solve seconds: "+", ".join(f"{x['seconds']:.4f}" for x in d["runs"])+"."]
refined = np.mean([x["potential"] for x in sens["wosx_refined"]["runs"]], axis=0)
lines += [
    f"Between-solver reference RMSE: {rmse(refs['jax']['mean'], refs['wosx']['mean']):.7f}.",
    f"WoSX 128 particle / 4096 outer segment refinement change RMSE: {rmse(refined, refs['wosx']['mean']):.7f}.",
    f"Refined medium boundary segments: {sens['wosx_refined']['setup']['segments']}.",
    "Many candidate centers lie in heavily screened regions. The aggregate absolute",
    "RMSE therefore does not imply uniformly low relative error or a general 1% target.",
    "",
    "ANALYTIC NORMALIZATION CHECK",
    "One radius-1 seed, radius-16 electrode; query radii 2,4,8; 8192 walks/query.",
    "Expected: 0.2500000, 0.5000000, 0.7500000.",
]
for name in ("jax", "wosx"):
    lines.append(name+": "+", ".join(f"{v:.7f}" for v in read("analytic")[name]["run"]["potential"])+".")
lines += ["Differences are consistent with Monte Carlo uncertainty at this walk count.",
          "", "UNFINISHED WALKS"]
for n in (256, 1024, 1083):
    j = max(max(x["unresolved"]) for x in read(f"timing-{n}")["jax"]["runs"])
    w = max(max(x["potential"]) for x in read(f"diagnostic-timing-{n}")["wosx"]["runs"])
    lines.append(f"{n}: JAX maximum observed per-query fraction {j:g}; WoSX diagnostic {w:g}.")
lines += [
    "References, tighter-tolerance checks and WoSX refinement also had zero observed",
    "unfinished walks. No hop-limit extension was needed. This is an observed count,",
    "not a guarantee that the true unfinished probability is exactly zero.",
    "WoSX lacks a public unfinished-count statistic. A separate source-tree copy",
    "replaces only estimateSolution's terminal contribution with the indicator for",
    "ExceededMaxWalkLength. All tested estimate counts equal the requested walk count,",
    "so no walks escaped/dropped. Its fresh-seed results are diagnostic estimates,",
    "not counters from the exact timed walks. Original shader timings are untouched.",
    "Patch: unfinished-diagnostic.patch; raw diagnostic files have diagnostic- prefix.",
    "JAX assigns unfinished walks zero; original WoSX projects them to the boundary.",
    "",
    "SETUP COSTS (seconds; separate from solves)",
    "Count | JAX transfer+compile | polygon construction | WoSX task/BVH/transfer | solver compile+validation",
]
for n in (256, 1024, 1083):
    d = read(f"timing-{n}"); j=d["jax"]["setup"]; w=d["wosx"]["setup"]
    lines.append(f"{n} | {j['transfer_compile_s']:.4f} | {w['polygon_construction_s']:.4f} | "
                 f"{w['task_bvh_compile_transfer_s']:.4f} | {w['solver_compile_validation_s']:.4f}")
lines += [
    "WoSX's internal CPU BVH construction log: 0.00284554 s (256),",
    "0.0111097 s (1024), 0.0118003 s (1083). Table buckets also contain shader",
    "compilation, validation and uploads; these were not individually isolated.",
    "Per-repeat sample upload, RNG seed and reset costs are in raw timing files.",
    "WoSX build/integration took approximately nine minutes before successful",
    "comparison; main measurements took 24.16 s; diagnostic pass 11.03 s.",
    "NVRTC 13.5 initially failed with unsupported PTX on the CUDA 13.2 driver;",
    "13.2.86 fixes this. Vulkan disabled to avoid an unnecessary X11 build dependency.",
    "",
    "INTERPRETATION",
    "This pilot shows lower WoSX solve latency at equal walk counts on these frozen",
    "inputs. It does not establish a matched-accuracy speedup, robust scaling to",
    "4096 particles, or an end-to-end cluster-growth speedup. Dynamic union and BVH",
    "updates would be needed at every attachment and were not benchmarked.",
    "Single cluster seed, ten repeats, shared display GPU, and different analytic",
    "disk versus polygon distances limit the result. No visualization was generated.",
    "JAX steps 0.999 times the sphere radius; WoSX uses the full radius and different",
    "RNG/direction sampling. Fresh seeds are independent within each reference pair.",
    "",
    "REPRODUCE (from project root; uv only, no pip)",
    "  UV_CACHE_DIR=/tmp/dielectric-uv-cache uv sync --locked --extra cuda",
    "  XLA_PYTHON_CLIENT_PREALLOCATE=false UV_CACHE_DIR=/tmp/dielectric-uv-cache uv run --extra cuda --no-sync python -u benchmarks/prepare.py",
    "  bash benchmarks/run.sh > benchmarks/results/run.log 2>&1",
    "  bash benchmarks/run.sh --diagnostic > benchmarks/results/diagnostic.log 2>&1",
    "  UV_CACHE_DIR=/tmp/dielectric-uv-cache uv run --no-sync python benchmarks/summarize.py",
    "run.sh clones pinned WoSX/submodules if absent, builds CUDA bindings using uv,",
    "pins NumPy/Shapely/NVRTC, and exposes the toolkit library aliases locally.",
    "GPU access and network during initial source/dependency setup are required.",
    "Raw timing/accuracy outputs, environment inventory and NPZ inputs are retained.",
]
(OUT / "report.txt").write_text("\n".join(lines)+"\n")
print(OUT / "report.txt")
