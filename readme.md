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

