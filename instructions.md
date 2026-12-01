# Dielectric breakdown

An off-lattice dielectric breakdown model (DBM) in JAX:

```sh
nix develop
uv sync --extra render
uv run --extra render dielectric-breakdown --steps 256 --seed 7 --no-warmup --output off-lattice.png
```

For a denser cluster in a larger PNG, increase the step budget and give the
cluster room to grow. A smaller `--eta` gives weaker branches a better chance
to grow.

```sh
uv run --extra render dielectric-breakdown --steps 1536 --eta 0.8 --seed 7 \
  --outer-radius 192 --candidates 32 --walkers 64 --no-warmup \
  --resolution 6144 --width 0.18 --output off-lattice-large.png
```

Use a `.json` output filename to save cluster data and `dielectric-render` to
render that file again later. Glow scales with output resolution.

### Electrode layouts

Choose a layout with `--geometry`. Each works in 2D and 3D.

<table>
  <tr>
    <td><code>radial</code> (default)<br><img src="docs/images/radial.webp" width="420" alt="Radial fractal growing from a central seed toward a circular electrode"></td>
    <td><code>strike</code><br><img src="docs/images/strike.webp" width="420" alt="Branching discharge growing downward toward a ground plane"></td>
  </tr>
  <tr>
    <td><code>tree</code><br><img src="docs/images/tree.webp" width="420" alt="Branching discharge growing upward toward a plane"></td>
    <td><code>spark</code><br><img src="docs/images/spark.webp" width="420" alt="Branching discharge growing toward a small, diagonally offset electrode"></td>
  </tr>
</table>

```sh
uv run --extra render dielectric-breakdown --geometry strike --eta 2 \
  --steps 768 --outer-radius 128 --walkers 64 --no-warmup --output strike.png
```

### NVIDIA GPU setup

On Linux, install the project's CUDA 13 and PNG dependencies with uv. CUDA 13
requires an NVIDIA driver at version 580 or newer and a GPU with compute
capability 7.5 or newer. [JAX installation guide](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)

```sh
uv sync --extra cuda --extra render
uv run --extra cuda python -c 'import jax; print(jax.devices("cuda"))'
uv run --extra cuda --extra render dielectric-breakdown --steps 1536 --eta 0.8 --seed 7 \
  --outer-radius 192 --candidates 32 --walkers 64 --no-warmup \
  --resolution 6144 --width 0.18 --output off-lattice-large.png
```

### Model

Particles have continuous positions and recorded parent bonds. Each step proposes
new centers at contact distance in random isotropic directions, rejects overlaps,
and estimates the Laplace potential at valid centers using **walk on spheres**.
The conducting cluster is a union of disks at potential zero. The target
electrode is at potential one. Growth is sampled with weights `potential ** eta`.
No coordinate smoothing or cosmetic jitter is used for rendering.

This is a finite-particle approximation to off-lattice DBM: the potential at a new
particle center is a finite-offset proxy for the boundary field. Candidate
sampling and Monte Carlo potential estimates also affect growth probabilities,
especially after applying a nonlinear exponent. It is not an exact continuum
DBM sampler. The field estimator follows the Dirichlet walk-on-spheres method in
[Monte Carlo Geometry Processing](https://www.cs.cmu.edu/~kmcrane/Projects/MonteCarloGeometryProcessing/index.html).
Tests compare its values with analytic concentric-circle and concentric-sphere
solutions.

`--particle-radius 1` sets the physical scale. `--outer-radius 64` sets the
distance from the origin to the target electrode, or to the center of the spark
target. Increasing `--candidates` (default 64) and `--walkers` (default
32 per candidate) improves sampling at a computational cost. `--epsilon 0.01`
sets the absolute boundary stopping distance; `--max-hops 128` limits each walk.
Unfinished walks contribute zero; their fractions are saved in JSON and reported
by the CLI. These fractions measure truncation, not Monte Carlo uncertainty or
total field error. Check sensitivity to all four sampling parameters before
using the result quantitatively. Increasing walkers is particularly important
for strongly screened regions and larger eta.

Growth stops at the requested step limit, within three particle radii of the
target electrode, or if `--max-proposals 8` proposal batches fail to produce a
positive sampled weight. The latter is a sampling failure, not physical arrest.
JSON records the exact positions, parents, selected potential estimates, sampling
settings, and diagnostics. The renderer uses these bonds directly. Branch width
is a fraction of particle diameter.

Use `--dimensions 3` for the same algorithm with balls and 3D electrodes.
If a run reports unfinished walks, increase `--max-hops` (for example to 512).
All simulation work uses standard JAX operations: `jit`/`scan` for growth,
`while_loop` for walks, and `vmap` for distance queries or independent simulations.
Positions use fixed-capacity arrays. Distance queries currently check every
particle, so large runs become expensive; no spatial acceleration is implemented.
Distance queries run in parallel across all field walks at each hop.
AMD and TPU benchmarking require the appropriate JAX installation on each
target. CPU and NVIDIA GPU solver checks have been run; see the preliminary
comparison in `benchmarks/results/presentation-rerun/report.txt`.

Warmup is enabled by default, compiling and then running the entire simulation
once before the timed run. For previews use `--no-warmup`, as above; leave warmup
enabled for steady-state performance measurements. Compilation and output are
excluded from the simulation timing. Keep particle capacity and sampling settings
identical when comparing devices, and also report actual particles added.

The CLI captures NVIDIA GPU walk loops in CUDA graphs to avoid a CPU round trip
at every hop. For library calls, enable the same optimization before starting
Python with `XLA_FLAGS="--xla_gpu_enable_command_buffer=+WHILE"`. This adds loop
capture to XLA's default command buffers; it does not change walk counts, random
seeds, stopping criteria, or voltage estimates.
[XLA command buffer options](https://openxla.org/xla/command_buffer_tutorial)

An experimental Pallas distance backend is available with Python 3.12+ and
JAX 0.12.1+. Install with `uv sync --extra cuda --extra pallas`, then pass
`--distance-backend pallas` to the CLI, or `distance_backend="pallas"` to
`simulate` / `estimate_potential`. It uses a small Mosaic GPU kernel for float32
2D CUDA distance queries with capacity at least 128. On TPU, a separate Pallas
kernel streams 128-particle tiles against 128-query tiles and keeps running
distance minima in vector memory. CPU, other devices, small clusters and 3D
retain the JAX implementation. Mosaic GPU needs a supported
NVIDIA architecture (tested here on the RTX 5090). JAX remains the default:
the Pallas prototype has not shown a consistent solve-time advantage. Rounding
differences can change hop counts, so exact seeded trajectories are not promised.
The CUDA Pallas kernel skips particle loads for groups of four finished walks without
compacting the query batch. Its standalone `cluster_distance` accepts an optional
`active` mask and returns infinity for inactive queries on every device.

For TPU, install TPU-enabled JAX in the TPU environment along with the Pallas
extra, then use the same `--distance-backend pallas` option. TPU dispatch selects
the tiled kernel automatically; it masks inactive queries but does not yet skip
their particle searches. The TPU kernel has CPU interpreter coverage and TPU
v6e lowering checks; hardware execution and performance remain unverified.
Run `python -m unittest tests.test_pallas -v` on TPU to exercise the hardware
distance check as well as the interpreter tests.

Import the simulation with `from dielectric_breakdown import off_lattice`.
Use `off_lattice.initialize(capacity, dimensions=2, seed=0)` to start a run and
`off_lattice.simulate(state, steps=...)` to grow it. Pass the returned state back
to `simulate` to continue growing within the original capacity.

```sh
uv run --extra render python -m unittest -v
ruff check .
ty check
```

The renderer bins projected parent bonds into 32×32 tiles on the CPU. JAX draws
occupied tiles in batches, antialiases the strokes, and applies glow across the
image. Pillow writes the PNG. 3D clusters use an angled orthographic projection.
Use `--palette cosmic` (default), `--palette mako`, `--palette rocket`,
`--palette magma`, or `--palette viridis` to color branches by distance from
their seed. The gradients are sampled for drawing on a black background.
[CMasher cosmic](https://cmasher.readthedocs.io/user/sequential/cosmic.html) · [Seaborn color palettes](https://seaborn.pydata.org/tutorial/color_palettes.html) · [Matplotlib colormaps](https://matplotlib.org/stable/users/explain/colors/colormaps.html#sequential)
Adjust `--resolution 1024`, `--width 0.22`, `--supersample 2`, or `--glow 0.2`
to change the output. The renderer uses JAX's default device. To force CPU
rendering, set `JAX_PLATFORMS=cpu` before running the command.

For in-process rendering, import `rasterize` from `dielectric_breakdown.render`
and pass `state.positions[:count]` and `state.parents[:count]`, where `count`
is the number of active particles. It returns an RGB JAX array. Pass the
simulation's `particle_radius` if it differs from the default. Rendering is
excluded from simulation benchmarks.
