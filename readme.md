# Dielectric Breakdown

Off-lattice dielectric breakdown is a model of how a branching electrical discharge grows. A dielectric is an insulator. Under a strong enough electric field, it can break down and let current flow along a path. The model grows that path one small piece at a time.

Original paper - https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.52.1033

## Algorithm

1. **Initialize the domain and boundary conditions.** Set the central seed to voltage 0 and the circular electrode to voltage 1. Preallocate fixed-size arrays for particle positions and parents so JAX can reuse the compiled loop as the cluster grows.
2. **Generate off-lattice growth candidates.** Propose particles touching the cluster at random angles. Reject overlaps and proposals outside the electrode. Generate candidates in a batch and use `vmap` to check distances across the batch.
3. **Estimate the harmonic potential.** Use Walk on Spheres to estimate the voltage at each candidate. Advance many independent walks in parallel and use `lax.while_loop` to keep the hop loop on the device.
4. **Assign growth weights and sample an attachment.** Use voltage as a proxy for field strength, raise it to the power η, and sample according to those weights. Compute the weights together and sample with `jax.random.categorical`. For a fixed batch, `jax.grad` can measure how η changes the attachment probabilities.
5. **Update the cluster and repeat.** Attach the chosen particle and repeat until the cluster nears the electrode or reaches the target size. Compile the sequential growth loop with `jax.jit` and `lax.scan`. Use `vmap` across independent runs to grow multiple clusters in parallel.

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

## Benchmark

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

Pallas reaches 5.43× the solve throughput of JAX at 16,384 particles. WoSX has
the lowest baseline solve median at every particle count. At 4,096 particles
and 2,048 walks per query, Pallas takes 2.69 ms versus 9.98 ms for JAX and
31.52 ms for WoSX, with measured RMSE of 0.00066–0.00075. Full growth to
4,096 particles takes about 6.44 s with Pallas and 8.76 s with JAX across the three
seeds, excluding compilation.

![Particle scaling](benchmarks/results/presentation-rerun/particle-scaling.png)

![Solve latency versus voltage RMSE at 4,096 particles](benchmarks/results/presentation-rerun/latency-accuracy.png)

![Full cluster growth time](benchmarks/results/presentation-rerun/growth-time.png)

All 40 controlled rerun jobs completed without failures in isolated processes,
with GPU warmup, sampled GPU telemetry and host-memory safeguards. All requested
counts were reached and no unfinished walks were observed. Clocks were not
locked; 250 ms telemetry sampling misses some short timing windows. Accuracy
references have finite Monte Carlo uncertainty, and screened regions produce
many zero estimates. WoSX uses its default CUDA scheduling configuration.

See the [controlled rerun report](benchmarks/results/presentation-rerun/report.txt)
for measurements, telemetry and limitations.

## HLO fusion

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
