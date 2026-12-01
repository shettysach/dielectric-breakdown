# Benchmark plan

Compare WoSX, JAX, and JAX + Pallas on the same NVIDIA GPU. Measure warmed
potential-solve latency, voltage accuracy, and the costs of using the solver
inside cluster growth. Extend the [existing results](benchmarks/results/presentation-rerun/report.txt)
with larger clusters and a small set of workload sweeps.

## Baseline

| Parameter | Setting |
| --- | --- |
| Geometry | 2D radial; cluster voltage 0, electrode voltage 1 |
| Particle radius / outer radius | 1 / 320 |
| Growth parameters | `eta=0.65`, 32 candidates, 128 walks per candidate |
| Cluster seeds | 7, 17, 27 |
| Query points per solve | 32 valid candidate centers touching the cluster |
| Walks per query | 128 (4,096 walks per solve) |
| Maximum hops / boundary tolerance | 512 / 0.01 absolute |
| Query batches | 3 independently sampled sets per snapshot |
| Warmups / timed repeats | 5 / 30 per batch and solver |
| Precision | float32 |

A query batch is one set of candidate positions. Timing repeats reuse those
positions with fresh random walks. Independent cluster seeds test variation in
shape; more timing repeats cannot replace them.

Use frozen snapshots and identical query positions across solvers. Set JAX
capacity equal to active particle count for the main comparison. Record Pallas
padding separately. Disable WoSX Russian roulette and variance-reduction
options; record persistent-thread settings. Keep inputs resident on the GPU and
use explicit completion synchronization. Enable the same JAX CUDA command-buffer
settings for every run.

## Experiments

Run these in order. Vary one parameter at a time; a full Cartesian product is
unnecessary.

| Experiment | Values | Hold fixed / purpose |
| --- | --- | --- |
| Particle scaling | 256, 512, 1,024, 2,048, 4,096, 8,192, 16,384 | Baseline settings, all three cluster seeds; check larger-size scaling |
| Query-count scaling | 8, 32, 128, 512 points per solve | 4,096 particles, 128 walks/query; measure throughput as parallel work increases |
| Walk-count scaling | 32, 128, 512, 2,048 walks/query | 4,096 particles, 32 queries; measure the latency–accuracy tradeoff |
| Capacity overhead | Capacity = active count, 2×, 4× | 4,096 active particles; quantify preallocation and padding costs |
| Stopping sensitivity | Hops: 128, 512, 2,048; tolerance: 0.01, 0.002, 0.001 | 4,096 particles; change hops and tolerance separately and check bias |

For the smaller sweeps, start with seed 7 and repeat the endpoints on seeds 17
and 27. Reuse query subsets for the query-count sweep. All solvers receive the
same inputs for each case.

Pilot growth to 16,384 before committing to the large cases. Keep outer radius
320 if every seed can reach the requested counts with electrode clearance.
If a larger domain is needed, choose one radius and regenerate all particle
sizes for that separate series. Report actual counts and early stops; do not
silently substitute smaller clusters. Shapes and query locations change as a
cluster grows, so particle scaling includes those workload changes.

## Timing and reporting

- Compile and warm up each case before timing. Randomize and interleave solver
  and query-batch order to reduce drift from GPU temperature or background work.
- Report median latency and the 25th–75th percentiles in milliseconds. For query
  and walk sweeps, also report queries/second and launched walks/second.
- Show results by cluster seed, then summarize speedup ratios with a bootstrap
  that resamples clusters, query batches, and paired timing rounds. With three
  cluster seeds, treat uncertainty across shapes as preliminary.
- Measure setup separately: compilation, geometry construction, BVH build or
  update, transfers, and RNG/reset work. Identify operations that cannot be
  isolated. Exclude rendering and file output from solve timing.
- Record peak GPU memory where available, failures, and out-of-memory cases.
  Pilot each new maximum size; stop extending a sweep when memory or runtime
  becomes impractical and report the limit.

## Accuracy checks

Check each solver against the analytic annulus solution for a radius-1 seed
inside a radius-16 electrode: `V(r) = log(r) / log(16)` at radii 2, 4, and 8.

For each particle size and the walk-count sweep, score estimates against a
shared exact-disk JAX reference: average two independent runs with 8,192 walks
per query, tolerance 0.002, and up to 2,048 hops. Check reference repeat
agreement; increase the budget if its uncertainty obscures a claimed difference.
Report voltage RMSE, bias, zero-estimate frequency, and unfinished-walk fraction.
Use a separate diagnostic if a backend does not expose unfinished counts.

Aim for an observed unfinished fraction below 0.001 per query. If exceeded,
increase the hop limit for all solvers in that comparison and rerun. Check WoSX
polygon refinement (64 → 128 segments per particle, 2,048 → 4,096 for the outer
circle) and reference tolerance sensitivity on a representative case.

Report equal-walk latency first. Claim a speedup at matched accuracy only when
the walk-count sweep reaches comparable measured RMSE for both solvers. High
zero-estimate frequency can hide weak potentials in screened regions, so retain
per-query errors as well as the aggregate RMSE.

## Growth and reproducibility

For JAX and JAX + Pallas, time full growth to 1,024 and 4,096 particles using
all three seeds and identical settings. Report compilation separately, warmed
runtime, actual particles added, and early-stop reasons. Divergent random
trajectories can produce different shapes, so interpret these alongside the
frozen-input comparison. A WoSX full-growth comparison requires boundary/BVH
updates after each attachment; include those costs if implemented.

Save inputs, random seeds, raw timings, accuracy diagnostics, execution order,
source hashes, package versions, GPU/driver details, and relevant environment
flags in a new results directory. Record background GPU activity and clocks /
temperature before and after the run. Produce one particle-scaling table, a
latency–accuracy plot, and a short summary of setup and growth costs.

Run the current presentation subset with `bash benchmarks/run.sh`: particle
scaling from 256 to 16,384, a walk-count/accuracy sweep, and full cluster growth.
It uses isolated workers, GPU warmup and telemetry, and resumes completed cases.
This subset does not implement every sweep in the broader plan above.

The three plots and report are in `benchmarks/results/presentation-rerun/`.
`raw.zip` contains per-case measurements, inputs, accuracy references, telemetry
and logs. Regenerate the plots with `uv run --with matplotlib python benchmarks/analyze.py`. The HLO exporter lives at `docs/hlo/export.py`.
