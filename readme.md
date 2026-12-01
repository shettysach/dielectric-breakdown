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

Median solve latency on an NVIDIA GeForce RTX 5090 for frozen radial clusters,
with 32 query points and 128 walks per query. Each value summarizes 90 timed
solves; brackets show the 25th and 75th percentiles in milliseconds.

| Active particles | WoSX (ms) | JAX (ms) | JAX + Pallas (ms) |
| ---: | ---: | ---: | ---: |
| 256 | 0.786 [0.751, 0.848] | 0.805 [0.751, 0.915] | 0.864 [0.806, 0.973] |
| 512 | 0.734 [0.686, 0.777] | 0.858 [0.760, 0.937] | 0.907 [0.806, 0.995] |
| 1024 | 0.763 [0.719, 0.821] | 0.854 [0.768, 0.926] | 0.885 [0.795, 0.966] |
| 2048 | 0.710 [0.678, 0.745] | 0.843 [0.792, 0.966] | 0.852 [0.800, 0.966] |
| 4096 | 0.769 [0.737, 0.813] | 1.270 [1.173, 1.408] | 1.071 [0.986, 1.183] |

These are solve-only timings for one cluster seed and GPU session; setup costs
are excluded. See the [full benchmark report](benchmarks/results/scaling-2026-12-01/report.txt)
for methodology, accuracy checks, and setup costs.

