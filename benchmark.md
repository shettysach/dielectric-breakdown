# One-hour JAX and WoSX benchmark

Compare JAX `estimate_potential` with WoSX Walk on Spheres on the same NVIDIA
GPU using frozen 2D clusters. This is a preliminary comparison of solve latency
and voltage error. The one-hour budget starts once WoSX is installed and the
shared geometry/query adapter works. Build and integration time need a separate
budget. Runtime estimates remain unmeasured on the RTX 5090.

## Parameters

| Parameter | Setting | Reason |
| --- | --- | --- |
| Layout | `radial` | Simple, shared boundary conditions |
| Particle radius / outer radius | 1 / 320 | Matches the scale of our larger examples |
| Active particles, including seed | 256, 1024, 4096 | Three workload sizes |
| JAX allocated capacity | Equal to active count | Makes the distance workload explicit |
| Valid candidate centers per solve | 32 | Matches our usual proposal budget |
| Walks per candidate | 128 | Matches our usual simulation setting |
| Maximum hops | 512 | Allows longer walks to finish |
| Boundary tolerance | 0.01 absolute | Matches the current default |
| Cluster seed | 7 | One reproducible shape per size |
| Warmups / timed solves | 2 / 10 per case | A small repeat set for latency estimates |

There are three cases per implementation, giving 60 timed solves and 12 warmups
in total. Each solve launches 4096 walks. Use the same saved candidate batch for
each implementation, with a fresh random seed and reset accumulators per repeat.

Reuse existing snapshots where possible. Otherwise grow one radial cluster with
`eta=0.65` and save it at the three sizes. Record actual counts if it stops early.
Preparing a large cluster can dominate the budget. If the 4096-particle snapshot
is unavailable, use a saved 2048-particle snapshot and report the substitution.

Generate query centers at contact distance 2 from a parent. Reject overlaps and
points outside the electrode. Save 32 valid centers per snapshot. This represents
a full batch of valid proposals; an ordinary growth step can reject some proposals.

## One-hour allocation

| Work | Time allowance |
| --- | --- |
| Load shared inputs and check boundary values | 5 minutes |
| Compile and warm up both solvers | 10 minutes |
| Time the three sizes | 15 minutes |
| Check voltage accuracy | 20 minutes |
| Summarize results and allow for retries | 10 minutes |

Treat these as time limits for a pilot. If setup or the large case exceeds its
allowance, finish the smaller cases and report which cases remain unmeasured.
Use the first 1024-particle solve to estimate the remaining runtime before
starting the larger accuracy checks.

## Accuracy checks

First use one seed of radius 1 inside an electrode of radius 16. At query radii
2, 4, and 8, compare against `V(r) = log(r) / log(16)` using 8192 walks per query.
This checks scale, boundary voltages, and normalization.

For the 1024-particle snapshot, run two independent reference estimates per
implementation with 8192 walks per candidate, epsilon 0.002, and up to 2048 hops.
Average the two estimates. The worst-case Monte Carlo standard error of that
average is about 0.0039. Check agreement between references, remaining unfinished
walks, and changes under a tighter tolerance before interpreting small errors.

Report RMSE, mean bias, and zero-estimate frequency of the ten timed estimates
against the reference on this snapshot. Also report maximum unfinished-walk
fraction for every size. Aim for a fraction below 0.001; our JAX estimator counts
unfinished walks as zero. Extend the hop limit if needed and record the change.

The pilot measures runtime at equal walk counts and checks accuracy at one size.
A speedup claim at matched accuracy requires both solvers to reach the same
measured error. At 128 walks, worst-case standard error of one voltage estimate
is about 0.044, so a 1% voltage error target can require a larger walk budget.

## Fair comparison

Use float32 scalar voltage, cluster potential 0, outer electrode potential 1,
zero source, and zero absorption. Select `solverType="wos"` and the CUDA backend
in WoSX. Disable Russian roulette and gradient control/antithetic variates for
this initial comparison. Record its persistent-thread setting.
[WoSX demo and solver options](https://github.com/nv-tlabs/wosx/blob/main/demo_apps/basic_2d/gpu_demo.py)

WoSX uses line-segment boundaries. Begin with 64 segments per particle circle
and 2048 for the outer circle, and check refinement on the medium snapshot.
Construct the boundary of the disk union, preserving contacts between particles.
Independent inscribed polygons can introduce gaps between touching disks.
Validate orientation and inside/outside queries as part of adapter preparation.
[WoSX geometry representation](https://github.com/nv-tlabs/wosx#capabilities)

Keep inputs resident on the GPU and synchronize before and after each solve.
Use `jax.block_until_ready` for JAX and equivalent completion synchronization for
WoSX. Report median latency, interquartile range, and the ratio of medians for
each size. Measure compilation, geometry/BVH construction, and transfers as
setup costs. Cluster growth changes the boundary after each attachment, so BVH
update costs matter when applying these results to full simulation runtime.

Record hardware, software versions/commits, active particle count, JAX capacity,
boundary segment count, and all solver settings. Rendering and file output stay
outside solve timings. Results from one cluster seed are preliminary.
