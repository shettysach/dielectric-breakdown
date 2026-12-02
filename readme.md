# Dielectric Breakdown

Off-lattice dielectric breakdown is a model of how a branching electrical discharge grows. A dielectric is an insulator. Under a strong enough electric field, it can break down and let current flow along a path. The model grows that path one small piece at a time.

Original paper - https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.52.1033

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

## JAX

[JAX](https://github.com/jax-ml/jax) lets us express the simulation as tensor operations and compile
it for an accelerator. We use `jax.jit` to compile the computation, `vmap` to
batch independent work, and `lax.while_loop` / `lax.scan` to run loops on the
device. `jax.grad` also lets us differentiate the growth probabilities with
respect to η for a fixed candidate batch.

JAX provides the Python frontend: it traces array operations into a computation that XLA compiles for the target hardware.
[XLA](https://github.com/openxla/xla) optimizes the computation, for example by fusing operations, and generates code for the target CPU, GPU, or TPU.

CPU path

```text
Python / JAX
  → jaxpr
  → StableHLO (MLIR)
  → Optimized XLA HLO
  → XLA:CPU
  → LLVM IR
  → LLVM target code generation
  → Native CPU machine code (x86-64 / ARM64)
```

NVIDIA RTX 5090 path

```text
Python / JAX
  → jaxpr
  → StableHLO (MLIR)
  → Optimized XLA HLO
  → GPU code generation (XLA:GPU / Triton / Mosaic GPU)
  → LLVM IR / NVVM
  → PTX
  → ptxas
  → cubin (SASS)
```

Google TPU v5e path

```text
Python / JAX
  → jaxpr
  → StableHLO (MLIR)
  → Optimized XLA HLO
  → TPU code generation (XLA:TPU / Mosaic TPU)
  → LLO
  → VLIW
```

These are simplified paths: a compiled GPU solve can also call existing
libraries. LLO and VLIW describe the TPU lowering and instruction format;
they are not exact equivalents of NVIDIA's PTX and SASS names. See the
[XLA GPU architecture](https://openxla.org/xla/gpu_architecture) and
[TPU compiler pipeline](https://docs.cloud.google.com/tpu/docs/jax-ai-stack#xla_the_hardware_independent_compiler_centric_engine).

JAX uses the [XLA backend for the selected hardware](https://openxla.org/xla/architecture).
The array computation and device loops can target the TPU; the custom Pallas
kernel needs its separate TPU implementation. The benchmark results below are
from the RTX 5090 and one TPU v5 lite device on Google Colab.

## Algorithm

1. **Initialize the domain and boundary conditions.** Set the central seed to voltage 0 and the circular electrode to voltage 1. Preallocate fixed-size arrays for particle positions and parents so JAX can reuse the compiled loop as the cluster grows.
2. **Generate off-lattice growth candidates.** Propose particles touching the cluster at random angles. Reject overlaps and proposals outside the electrode. Generate candidates in a batch and use `vmap` to check distances across the batch.
3. **Estimate the harmonic potential.** Use Walk on Spheres to estimate the voltage at each candidate. Advance many independent walks in parallel and use `lax.while_loop` to keep the hop loop on the device.
4. **Assign growth weights and sample an attachment.** Use voltage as a proxy for field strength, raise it to the power η, and sample according to those weights. Compute the weights together and sample with `jax.random.categorical`. For a fixed batch, `jax.grad` can measure how η changes the attachment probabilities.
5. **Update the cluster and repeat.** Attach the chosen particle and repeat until the cluster nears the electrode or reaches the target size. Compile the sequential growth loop with `jax.jit` and `lax.scan`. Use `vmap` across independent runs to grow multiple clusters in parallel.

## Optimizations

The repeated work is finding the nearest particle for every walk at every hop.
With 32 queries and 128 walks per query, each hop searches the cluster from
4,096 walk positions. We optimize both how that work is expressed and how the
GPU executes it.

| Optimization | Purpose |
| --- | --- |
| Batch candidates and walks | Expose independent work to the GPU instead of looping over it in Python. |
| Compile the hop and growth loops | Keep repeated computation on the device and reduce host dispatch. |
| Preallocate particle arrays | Keep array shapes fixed as the cluster grows, allowing reuse of the compiled loop. |
| Fuse the distance calculation | Combine arithmetic and reduction without storing the full pairwise difference array between operations. |
| Use a custom Pallas distance kernel | Reuse particle loads across four walks and skip groups whose walks have all finished. |

### HLO fusion

For each walk position $ (x_i, y_i) $, compute the distance to the nearest
occupied particle center $ (x_j, y_j) $:

$$
d_i = \sqrt{\min_{j \in \mathrm{occupied}} \left[(x_i - x_j)^2 + (y_i - y_j)^2\right]}.
$$

XLA fuses the nearest-particle distance calculation into one `kInput` fusion.
The graphs below use XLA’s native renderer on distance subgraphs extracted
from the saved GPU HLO.
The left panel shows the distance subgraph before optimization; the right
expands the actual `%fused_reduce.1` computation after optimization.

<table>
  <tr>
    <th>Before optimization</th>
    <th>After optimization</th>
  </tr>
  <tr>
    <td width="50%"><a href="docs/hlo/distance-native-before.svg"><img src="docs/hlo/distance-native-before.png" alt="Native XLA graph of the distance calculation before optimization" width="100%"></a></td>
    <td width="50%"><a href="docs/hlo/distance-native-after.svg"><img src="docs/hlo/distance-native-after.png" alt="Native XLA graph of the optimized distance fusion" width="100%"></a></td>
  </tr>
</table>

The fused computation includes subtraction, squaring, coordinate summation,
masking, minimum reduction, and square root. Its logical
`f32[4096,4096,2]` difference array represents 128 MiB, but remains internal to
the fusion rather than becoming a separate output buffer between operations.
The before graph is compiler IR; its nodes do not imply separate GPU launches.

Click either image to open its SVG and zoom in. Native Graphviz sources:
[before](docs/hlo/distance-native-before.dot) and
[after](docs/hlo/distance-native-after.dot). Full compiler dumps:
[before optimization](docs/hlo/jax-before.hlo) and
[after optimization](docs/hlo/jax-optimized.hlo).

### Pallas distance kernel

Pallas lowers the distance calculation to a `mosaic_gpu_v2` custom call.
These native XLA graphs show the inputs to that call before and after
optimization, using the same 4,096 particles and 4,096 walks as above.
External walk positions, particle positions, and walk statuses are exposed as
parameters in the extracted subgraphs.

<table>
  <tr>
    <th>Before optimization</th>
    <th>After optimization</th>
  </tr>
  <tr>
    <td width="50%"><a href="docs/hlo/pallas-native-before.svg"><img src="docs/hlo/pallas-native-before.png" alt="Native XLA graph of Pallas distance inputs before optimization" width="100%"></a></td>
    <td width="50%"><a href="docs/hlo/pallas-native-after.svg"><img src="docs/hlo/pallas-native-after.png" alt="Native XLA graph of the optimized Pallas distance custom call and active-mask fusion" width="100%"></a></td>
  </tr>
</table>

At this size, no padding is needed: XLA removes the three identity padding
calls. The particle transpose is represented by a layout-aware bitcast at the
call boundary, and the walk-status comparison (`status < 0`) and integer
conversion become one loop fusion. The custom distance kernel remains a
separate call; its arithmetic is not expanded in this HLO graph.

Inside the [Pallas kernel](src/dielectric_breakdown/pallas.py), each block
handles four walks, reuses particle-coordinate loads, and skips the search
when all four walks have finished. Those behaviors are specified in the
kernel source rather than introduced by the HLO fusion pass.

Click either image for its SVG. The [native graph generator](docs/hlo/pallas_native.py)
retains extracted HLO and DOT beside the images. Full compiler dumps:
[before optimization](docs/hlo/pallas-before.hlo) and
[after optimization](docs/hlo/pallas-optimized.hlo).

## Benchmark

1. **Particle scaling**
We use frozen clusters from **256 to 16,384 particles**, with **128 walks per query**. For every walk hop, the solver needs to find the nearest particle, so larger clusters make that search more expensive. Each point summarizes timings across three cluster seeds.

2. **Latency versus accuracy** 
Here the cluster stays fixed at **4,096 particles**. We increase the walks per query from **32 to 2,048**. More walks generally reduce Monte Carlo sampling error, but also increase the time spent solving.

### NVIDIA GeForce RTX 5090

We compare **[WoSX](https://github.com/nv-tlabs/wosx)** (the CUDA baseline), **JAX** (the compiled array
implementation), and **JAX + Pallas** (the same JAX solver with the custom
distance kernel). Solve timing uses frozen clusters and identical query
positions, with inputs resident on the accelerator. Compilation and warmup are excluded;
timed calls are synchronized to measure completed work.


#### Particle scaling

Median solve latency on an NVIDIA GeForce RTX 5090 across cluster seeds 7, 17,
and 27, with 32 query points and 128 walks per query. Each cell summarizes 270
timed solves across three query batches per seed. Brackets show the 25th and
75th percentiles in milliseconds.

| Active particles | WoSX (ms) | JAX (ms) | JAX + Pallas (ms) |
| ---: | ---: | ---: | ---: |
| 256 | 0.751 [0.702, 0.823] | 0.812 [0.752, 0.911] | 0.886 [0.822, 0.993] |
| 512 | 0.729 [0.690, 0.783] | 0.798 [0.739, 0.883] | 0.861 [0.799, 0.954] |
| 1024 | 0.723 [0.679, 0.788] | 0.834 [0.759, 0.943] | 0.857 [0.783, 0.967] |
| 2048 | 0.740 [0.704, 0.796] | 0.898 [0.836, 0.988] | 0.887 [0.828, 0.976] |
| 4096 | 0.748 [0.713, 0.788] | 1.235 [1.140, 1.322] | 0.934 [0.870, 0.999] |
| 8192 | 0.762 [0.729, 0.805] | 1.874 [1.734, 2.109] | 1.050 [0.983, 1.161] |
| 16384 | 0.775 [0.738, 0.821] | 8.829 [8.174, 9.631] | 1.627 [1.537, 1.737] |

The custom distance kernel matters most as the cluster grows. Pallas reaches 5.43× the solve throughput of JAX at 16,384 particles. WoSX has
the lowest baseline solve median at every particle count.

![Particle scaling](benchmarks/results/presentation-rerun/particle-scaling.png)

#### Latency versus accuracy

At 4,096 particles, we vary the number of walks per query: 32, 128, 512, and
2,048, using cluster seed 7 and 32 queries per solve. Each point pairs median
solve time with voltage RMSE against a shared, higher-budget Monte Carlo
reference. **Lower latency and lower RMSE are better.** More walks generally
reduce sampling error but take longer.

At 2,048 walks per query, Pallas takes **2.69 ms**, JAX **9.98 ms**, and WoSX
**31.52 ms**. Their measured RMSE is 0.00066–0.00075. JAX and Pallas have the
same measured errors in this sweep because they use the same walks and replace
only the distance calculation.

![Solve latency versus voltage RMSE at 4,096 particles](benchmarks/results/presentation-rerun/latency-accuracy.png)

### Google Colab TPU v5 lite

The TPU run uses **one JAX device** on Colab's free tier, with JAX/jaxlib
0.12.1 and libtpu 0.0.53.2. It reuses the GPU benchmark's frozen clusters,
query positions, walk budgets, and saved accuracy references. Both TPU solvers
use their TPU compilation paths; the Pallas distance kernel is a separate
implementation from the GPU kernel.

Each batch has five warmups followed by two seconds of continuous warmup,
then 30 interleaved timing rounds. Compilation, input transfers, and RNG-key
creation are excluded. Each timed solve is explicitly synchronized.

#### Particle scaling

With 32 queries and 128 walks per query, each entry pools 270 solves across
three query batches and cluster seeds 7, 17, and 27. Brackets show the 25th
and 75th percentiles in milliseconds; the plot shades the same interval.

| Active particles | JAX (ms) | JAX + Pallas (ms) |
| ---: | ---: | ---: |
| 256 | 1.475 [1.379, 1.627] | 2.466 [2.297, 2.748] |
| 512 | 1.558 [1.458, 1.698] | 3.733 [3.460, 4.108] |
| 1024 | 2.116 [1.954, 2.314] | 6.347 [5.823, 7.102] |
| 2048 | 3.216 [2.978, 3.469] | 11.562 [10.658, 12.612] |
| 4096 | 6.095 [5.665, 6.588] | 21.917 [20.055, 23.522] |
| 8192 | 26.925 [25.257, 30.364] | 41.492 [38.922, 46.837] |
| 16384 | 51.425 [47.486, 56.777] | 80.606 [74.423, 89.087] |

Ordinary JAX is faster at every measured particle count. At 16,384 particles,
the Pallas implementation takes **1.57× as long**. The initial TPU kernel
streams particle tiles through a running minimum and computes distances for
finished walks before masking their outputs. Its design differs from the GPU
kernel's four-walk load reuse and finished-group skipping. These are tuning
opportunities; profiling is needed to attribute the measured slowdown.

![TPU particle scaling](benchmarks/results/tpu-colab/particle-scaling.png)

#### Latency versus accuracy

This sweep fixes 4,096 particles and seed 7, with 32 queries and 90 timed
solves per backend and walk count. Point labels show walks per query.
Both TPU implementations produce the same
measured RMSE in this run, but Pallas takes longer.

| Walks per query | JAX (ms) | JAX + Pallas (ms) | Voltage RMSE, both |
| ---: | ---: | ---: | ---: |
| 32 | 1.719 | 5.140 | 0.005778 |
| 128 | 6.301 | 22.396 | 0.002834 |
| 512 | 63.901 | 99.451 | 0.001437 |
| 2048 | 282.407 | 442.421 | 0.000751 |

![TPU solve latency versus voltage RMSE at 4,096 particles](benchmarks/results/tpu-colab/latency-accuracy.png)

### Measurement limits and reproducibility

No unfinished walks were observed in either TPU sweep. The shared accuracy
references have finite Monte Carlo uncertainty, and many queries in screened
regions yield zero estimates. The TPU accuracy sweep uses one cluster seed;
the particle sweep uses three. These are warmed solve timings, not compilation
or full simulation timings. No full-growth TPU benchmark series was collected.
The Colab run did not record hardware telemetry or clock control, and the TPU
Pallas implementation has not been tuned to establish a hardware performance
limit.

The GPU run used isolated processes with GPU warmup and sampled telemetry;
clocks were not locked. WoSX used its default CUDA scheduling configuration.
See the [GPU report](benchmarks/results/presentation-rerun/report.txt) and
[TPU report](benchmarks/results/tpu-colab/report.txt) for details.

TPU [metadata](benchmarks/results/tpu-colab/metadata.json),
[raw measurements](benchmarks/results/tpu-colab/raw.zip), and CSV tables
([particle scaling](benchmarks/results/tpu-colab/particle-scaling.csv),
[latency–accuracy](benchmarks/results/tpu-colab/latency-accuracy.csv)) are saved
alongside the plots. Regenerate the TPU figures with
`uv run --with matplotlib python benchmarks/analyze_tpu.py`.

In Colab, select **Runtime → Change runtime type → TPU**, then check
`jax.devices()` to record the assigned hardware. Free-tier accelerator
[availability and limits vary](https://research.google.com/colaboratory/faq.html),
so record the TPU model, device count, and JAX version with the results. Compare
the same frozen inputs and walk budgets, warm up before timing, and synchronize
with `block_until_ready()` to measure completed solves.

## Related resources, frameworks, compilers, and languages

[How To Scale Your Model book](https://jax-ml.github.io/scaling-book/) by by Google Deepmind

### Contemporaries

- **[PyTorch + TorchInductor](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler.html):** `torch.compile` captures PyTorch computations and uses TorchInductor by default to generate optimized code.
- **[tinygrad](https://github.com/tinygrad/tinygrad):** A compact tensor framework with autograd and its own intermediate representation and compiler.
- **[Luminal](https://github.com/luminal-ai/luminal):** An inference compiler that also integrates as a PyTorch compiler backend.
- **[Vx](https://github.com/vx-lang/Vx):** A systems programming language for heterogeneous computing that expresses hardware placement and parallel computation in the language.

### DSLs

- **[Triton](https://triton-lang.org/main/index.html):** A language and compiler for GPU kernels. XLA and TorchInductor can both use Triton in their GPU code-generation paths.
- **[Pallas](https://docs.jax.dev/en/latest/pallas/):** JAX's kernel-writing DSL, used here for custom nearest-particle kernels on GPU and TPU.

### XLA frontends

- **[PyTorch/XLA](https://docs.pytorch.org/xla/):** Connects PyTorch to XLA, allowing PyTorch computations to run on XLA-supported devices including TPUs.
- **[TensorFlow + XLA](https://openxla.org/xla):** TensorFlow was the original XLA frontend.

