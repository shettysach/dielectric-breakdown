"""Run and benchmark off-lattice DBM simulations."""

import argparse
import json
import math
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp

from dielectric_breakdown import off_lattice, render


def timed_run(function, state, kwargs, warmup):
    # Capture the walk loop itself, avoiding a host round trip at every hop.
    # Keep this scoped to the outer CUDA compilation; CPU uses JAX defaults.
    compiler_options = {}
    if "NVIDIA" in state.positions.device.device_kind:
        compiler_options["xla_gpu_enable_command_buffer"] = "FUSION,CONDITIONAL,WHILE"
    start = time.perf_counter()
    run = jax.jit(
        partial(function, **kwargs), compiler_options=compiler_options
    ).lower(state).compile()
    compile_seconds = time.perf_counter() - start
    if warmup:
        jax.block_until_ready(run(state))
    start = time.perf_counter()
    final, history = jax.block_until_ready(run(state))
    return final, history, compile_seconds, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=int, choices=(2, 3), default=2)
    parser.add_argument(
        "--geometry",
        choices=off_lattice.GEOMETRIES,
        default="radial",
        help="Electrode layout",
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("pattern.json"),
        help="Save a PNG directly with a .png filename, or save cluster JSON",
    )
    parser.add_argument(
        "--warmup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Warm up before timing; --no-warmup is useful for previews",
    )
    parser.add_argument("--particle-radius", type=float, default=1.0)
    parser.add_argument(
        "--outer-radius",
        type=float,
        default=64.0,
        help="Distance from the origin to the target electrode (or spark target center)",
    )
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--walkers", type=int, default=32)
    parser.add_argument("--max-hops", type=int, default=128)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--max-proposals", type=int, default=8)
    parser.add_argument("--distance-backend", choices=("jax", "pallas"), default="jax")
    render.add_png_arguments(parser)
    args = parser.parse_args()
    if args.steps < 1 or not math.isfinite(args.eta) or args.eta < 0:
        parser.error("Require steps >= 1 and finite eta >= 0.")
    if (
        not all(
            math.isfinite(value)
            for value in (args.particle_radius, args.outer_radius, args.epsilon)
        )
        or not 0 < args.epsilon < args.particle_radius
        or args.outer_radius <= 4 * args.particle_radius
        or min(args.candidates, args.walkers, args.max_hops, args.max_proposals) < 1
    ):
        parser.error(
            "Require 0 < epsilon < particle-radius, outer-radius > 4 * particle-radius, and positive sampling counts."
        )
    png_settings = None
    if args.output.suffix.lower() == ".png":
        try:
            png_settings = render.png_options(args)
            render.require_png_encoder()
        except (RuntimeError, ValueError) as error:
            parser.error(str(error))

    state = off_lattice.initialize(args.steps + 1, args.dimensions, args.seed)
    kwargs = {
        "steps": args.steps,
        "eta": args.eta,
        "particle_radius": args.particle_radius,
        "outer_radius": args.outer_radius,
        "geometry": args.geometry,
        "candidates": args.candidates,
        "walkers": args.walkers,
        "max_hops": args.max_hops,
        "epsilon": args.epsilon,
        "max_proposals": args.max_proposals,
        "distance_backend": args.distance_backend,
    }
    final, history, compile_seconds, seconds = timed_run(
        off_lattice.simulate, state, kwargs, args.warmup
    )
    count = int(final.count)
    print(f"Device: {jax.devices()[0]}")
    print(
        f"Compilation: {compile_seconds:.3f}s; simulation: {seconds:.3f}s; particles added: {count - 1}"
    )
    print(
        f"Maximum unfinished field-walk fraction: {float(history.unresolved.max()):.3%}"
    )
    if bool(jnp.any((history.proposal_batches > 0) & ~history.added)):
        print("Stopped: no positive-weight valid proposal after the sampling limit.")
    elif count < args.steps + 1:
        print("Stopped: cluster approached the target electrode.")

    positions, parents = final.positions[:count], final.parents[:count]
    if png_settings is not None:
        try:
            render.render(
                positions,
                parents,
                args.output,
                particle_radius=args.particle_radius,
                **png_settings,
            )
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
    else:
        data = {
            "model": "off-lattice-dbm",
            "geometry": args.geometry,
            "eta": args.eta,
            "seed": args.seed,
            "positions": positions.tolist(),
            "parents": parents.tolist(),
            "particle_radius": args.particle_radius,
            "outer_radius": args.outer_radius,
            "sampling": {
                key: kwargs[key]
                for key in (
                    "candidates",
                    "walkers",
                    "max_hops",
                    "epsilon",
                    "max_proposals",
                    "distance_backend",
                )
            },
            "selected_potentials": history.potential.tolist(),
            "max_unresolved_fractions": history.unresolved.tolist(),
            "proposal_batches": history.proposal_batches.tolist(),
            "compile_seconds": compile_seconds,
            "simulation_seconds": seconds,
        }
        args.output.write_text(json.dumps(data) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
