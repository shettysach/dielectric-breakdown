# Project plan for GPU-accelerated lightning simulation

Demonstrate JAX and XLA on a stochastic scientific workload by growing a downward stepped lightning leader in continuous 3D. The simulator returns one channel tree for the desktop viewer, browser viewer, and image and animation exports.

## Simulation

Each active tip keeps its heading, takes irregular steps, and can spawn a shorter-lived fork. A simplified field combines a uniform downward component with forces from the existing channel and its mirror across the ground plane. Growth stops at ground contact or at the step limit. [Model walkthrough](docs/leader-approach.md)

## JAX experiments

- Benchmark the compiled field kernel and whole-strike generation separately. Report lowering, compilation, and warmed execution times.
- Inspect StableHLO and optimized HLO to see which field calculations fuse. Use device traces to measure GPU launches and utilization.
- Compare the compiled growth loop's single-strike latency with ensemble throughput using `vmap` over independent strikes.
- Explore autodiff for fitting steering or branching parameters from recorded growth.
- Compare JAX, PyTorch, and Tinygrad against the same field calculation and strike workload when those backends are available.

Check the force calculation, ground contact, reproducibility, and branch geometry as the implementation changes.
