# Dielectric breakdown

An off-lattice dielectric breakdown model (DBM) in JAX:

```sh
nix develop
uv sync --extra render
uv run dielectric-breakdown --steps 256 --eta 1 --seed 7 --candidates 32 --no-warmup --output off-lattice.json
uv run --extra render dielectric-render off-lattice.json --output off-lattice.png
```

For a larger, finer example with the default `mako` palette:

```sh
uv run dielectric-breakdown --steps 1536 --eta 1 --seed 7 --outer-radius 192 --candidates 32 --walkers 32 --no-warmup --output off-lattice-large.json
uv run --extra render dielectric-render off-lattice-large.json --resolution 6144 --width 0.18 --output off-lattice-large.png
```

Glow scales with output resolution.

### NVIDIA GPU setup

On Linux, install the project's CUDA 13 and PNG dependencies with uv. CUDA 13
requires an NVIDIA driver at version 580 or newer and a GPU with compute
capability 7.5 or newer. [JAX installation guide](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)

```sh
uv sync --extra cuda --extra render
uv run --extra cuda python -c 'import jax; print(jax.devices("cuda"))'
JAX_PLATFORMS=cuda uv run --extra cuda --extra render dielectric-render off-lattice-large.json --resolution 6144 --output off-lattice-large.png
```

Use `JAX_PLATFORMS=cuda uv run --extra cuda dielectric-breakdown` with the
simulation arguments above to grow the cluster on the GPU as well.

### Model

Particles have continuous positions and recorded parent bonds. Each step proposes
new centers at contact distance in random isotropic directions, rejects overlaps,
and estimates the Laplace potential at valid centers using **walk on spheres**.
The conducting cluster is a union of disks at potential zero, inside an outer
circle at potential one. Growth is sampled with weights `potential ** eta`.
No coordinate smoothing or cosmetic jitter is used for rendering.

This is a finite-particle approximation to off-lattice DBM: the potential at a new
particle center is a finite-offset proxy for the boundary field. Candidate
sampling and Monte Carlo potential estimates also affect growth probabilities,
especially after applying a nonlinear exponent. It is not an exact continuum
DBM sampler. The field estimator follows the Dirichlet walk-on-spheres method in
[Monte Carlo Geometry Processing](https://www.cs.cmu.edu/~kmcrane/Projects/MonteCarloGeometryProcessing/index.html).
Tests compare its values with analytic concentric-circle and concentric-sphere
solutions.

`--particle-radius 1` sets the physical scale; `--outer-radius 64` sets the outer
electrode radius. Increasing `--candidates` (default 64) and `--walkers` (default
32 per candidate) improves sampling at a computational cost. `--epsilon 0.01`
sets the absolute boundary stopping distance; `--max-hops 128` limits each walk.
Unfinished walks contribute zero; their fractions are saved in JSON and reported
by the CLI. These fractions measure truncation, not Monte Carlo uncertainty or
total field error. Check sensitivity to all four sampling parameters before
using the result quantitatively. Increasing walkers is particularly important
for strongly screened regions and larger eta.

Growth stops at the requested particle capacity, within three particle radii of
the outer electrode, or if `--max-proposals 8` proposal batches fail to produce a
positive sampled weight. The latter is a sampling failure, not physical arrest.
JSON records the exact positions, parents, selected potential estimates, sampling
settings, and diagnostics. The renderer uses these bonds directly. Branch width
is a fraction of particle diameter.

Use `--dimensions 3` for the same algorithm with balls in a spherical domain.
For the larger escape probabilities in 3D, some walks can take longer to finish;
increase `--max-hops` (for example to 512) if unresolved fractions are nonzero.
All simulation work uses standard JAX operations: `jit`/`scan` for growth,
`while_loop` for walks, and `vmap` for distance queries or independent simulations.
Positions use fixed-capacity arrays. Distance queries currently check every
particle, so large runs become expensive; no spatial acceleration is implemented.
Finished field walks are skipped when batching distance queries.
AMD and TPU benchmarking require the appropriate JAX installation on each
target. Only CPU execution has been checked here.

Warmup is enabled by default, compiling and then running the entire simulation
once before the timed run. For previews use `--no-warmup`, as above; leave warmup
enabled for steady-state performance measurements. Compilation and output are
excluded from the simulation timing. Keep particle capacity and sampling settings
identical when comparing devices, and also report actual particles added.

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
Use `--palette mako` (default), `--palette rocket`, or `--palette icefire` to
color branches by distance from the seed. The gradients are adapted for a black
background. [Seaborn color palettes](https://seaborn.pydata.org/tutorial/color_palettes.html)
Adjust `--resolution 1024`, `--width 0.22`, `--supersample 2`, or `--glow 0.2`
to change the output. The renderer uses JAX's default device. To force CPU
rendering, set `JAX_PLATFORMS=cpu` before running the command.

For in-process rendering, import `rasterize` from `dielectric_breakdown.render`
and pass `state.positions[:count]` and `state.parents[:count]`, where `count`
is the number of active particles. It returns an RGB JAX array. Pass the
simulation's `particle_radius` if it differs from the default. Rendering is
excluded from simulation benchmarks.
