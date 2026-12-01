"""Off-lattice particle DBM with a walk-on-spheres Laplace estimator.

The cluster is a union of touching disks (2D) or balls (3D), held at zero
potential. The target electrode is held at one. Candidate particle centers
are sampled continuously at contact distance. Their finite-offset potentials
approximate the local growth field. Monte Carlo estimates raised to eta introduce
sampling bias; this is a prototype, not an exact continuum DBM sampler.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

GEOMETRIES = ("radial", "strike", "tree", "spark", "multi")


class State(NamedTuple):
    positions: jax.Array
    parents: jax.Array
    count: jax.Array
    key: jax.Array
    active: jax.Array


class Estimate(NamedTuple):
    potential: jax.Array
    unresolved: jax.Array
    hops: jax.Array


class History(NamedTuple):
    added: jax.Array
    potential: jax.Array
    unresolved: jax.Array
    proposal_batches: jax.Array


def seed_count(geometry):
    if geometry not in GEOMETRIES:
        raise ValueError(f"Unknown electrode geometry {geometry!r}.")
    return 3 if geometry == "multi" else 1


def initialize(capacity, dimensions=2, seed=0, *, geometry="radial", outer_radius=64.0):
    count = seed_count(geometry)
    if capacity < count or dimensions not in (2, 3):
        raise ValueError(f"Require capacity >= {count} and dimensions 2 or 3.")
    positions = jnp.zeros((capacity, dimensions), dtype=jnp.float32)
    if geometry == "multi":
        positions = positions.at[:count, 0].set(
            outer_radius * jnp.array([-0.5, 0, 0.5])
        )
    return State(
        positions,
        jnp.full(capacity, -1, dtype=jnp.int32),
        jnp.int32(count),
        jax.random.key(seed),
        jnp.array(capacity > count),
    )


def directions(key, shape):
    vectors = jax.random.normal(key, shape)
    return vectors / jnp.maximum(
        jnp.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12
    )


def cluster_distance(points, positions, count):
    """Distance to the nearest occupied particle center; ignore unused slots."""
    occupied = jnp.arange(len(positions)) < count
    # Squared distances preserve nearest-neighbor ordering. Take one square
    # root per query, rather than one per query/particle pair.
    return jax.vmap(
        lambda point: jnp.sqrt(
            jnp.min(
                jnp.where(occupied, jnp.sum((positions - point) ** 2, axis=-1), jnp.inf)
            )
        )
    )(points)


def active_cluster_distance(points, positions, count, active):
    """Batch only unfinished queries; retain fixed shapes on every backend."""
    if len(positions) < 128:
        return cluster_distance(points, positions, count)
    batch_size = min(32, len(points))
    indices = jnp.nonzero(active, size=len(points), fill_value=0)[0]
    batches = (jnp.sum(active) + batch_size - 1) // batch_size

    def batch(index, distances):
        selected = lax.dynamic_slice(indices, (index * batch_size,), (batch_size,))
        nearest = cluster_distance(points[selected], positions, count)
        return distances.at[selected].set(nearest)

    return lax.fori_loop(0, batches, batch, jnp.full(len(points), jnp.inf))


def _electrode_clearances(points, outer_radius, particle_radius, geometry):
    """Return distances to the unit-voltage target and zero-voltage enclosure."""
    if geometry == "radial":
        return outer_radius - jnp.linalg.norm(points, axis=-1), jnp.inf
    if geometry == "spark":
        target = jnp.zeros(points.shape[-1], dtype=points.dtype)
        target = target.at[:2].set(outer_radius * jnp.array([0.6, -0.8]))
        target_radius = jnp.maximum(particle_radius, 0.1 * outer_radius)
        return (
            jnp.linalg.norm(points - target, axis=-1) - target_radius,
            outer_radius - jnp.linalg.norm(points - target / 2, axis=-1),
        )
    if geometry not in ("strike", "tree", "multi"):
        raise ValueError(f"Unknown electrode geometry {geometry!r}.")
    forward = points[..., 1] if geometry == "tree" else -points[..., 1]
    lateral = jnp.abs(points[..., 0])
    if points.shape[-1] == 3:
        lateral = jnp.maximum(lateral, jnp.abs(points[..., 2]))
    back_wall = jnp.maximum(4 * particle_radius, 0.08 * outer_radius)
    return outer_radius - forward, jnp.minimum(
        back_wall + forward, outer_radius - lateral
    )


def estimate_potential(
    positions,
    count,
    queries,
    key,
    *,
    particle_radius=1.0,
    outer_radius=64.0,
    geometry="radial",
    walkers=32,
    max_hops=128,
    epsilon=0.01,
):
    """Estimate the probability of hitting the target before a zero-voltage boundary.

    epsilon is in position units. Unfinished walks contribute zero, so truncation
    gives a lower estimate; `unresolved` bounds the missing fraction per query.
    """
    starts = jnp.repeat(queries, walkers, axis=0)

    def classify(points, status):
        inner = (
            active_cluster_distance(points, positions, count, status < 0)
            - particle_radius
        )
        outer, enclosure = _electrode_clearances(
            points, outer_radius, particle_radius, geometry
        )
        if geometry != "radial":
            inner = jnp.minimum(inner, enclosure)
        status = jnp.where((status < 0) & (inner <= epsilon), 0, status)
        status = jnp.where((status < 0) & (outer <= epsilon), 1, status)
        return status, jnp.maximum(jnp.minimum(inner, outer), 0)

    status, radius = classify(starts, jnp.full(len(starts), -1, dtype=jnp.int32))

    def condition(carry):
        _, status, _, _, hops = carry
        return jnp.any(status < 0) & (hops < max_hops)

    def hop(carry):
        points, status, radius, key, hops = carry
        key, move_key = jax.random.split(key)
        moved = points + (0.999 * radius[:, None]) * directions(move_key, points.shape)
        points = jnp.where((status < 0)[:, None], moved, points)
        status, radius = classify(points, status)
        return points, status, radius, key, hops + 1

    _, status, _, _, hops = lax.while_loop(
        condition, hop, (starts, status, radius, key, jnp.int32(0))
    )
    status = status.reshape(len(queries), walkers)
    return Estimate(jnp.mean(status == 1, axis=1), jnp.mean(status < 0, axis=1), hops)


@partial(
    jax.jit,
    static_argnames=(
        "steps",
        "geometry",
        "candidates",
        "walkers",
        "max_hops",
        "max_proposals",
    ),
)
def simulate(
    state,
    *,
    steps,
    eta=1.0,
    particle_radius=1.0,
    outer_radius=64.0,
    geometry="radial",
    candidates=64,
    walkers=32,
    max_hops=128,
    epsilon=0.01,
    max_proposals=8,
):
    """Grow sequentially, sampling isotropic contact proposals and phi**eta.

    For a new run, give initialize capacity for both seeds and growth steps.
    Use matching geometry and outer_radius values for both calls. Parameters must satisfy eta >= 0,
    0 < epsilon < particle_radius, outer_radius > 4 * particle_radius, and positive
    sample/iteration counts. Stop at capacity, near the electrode, or after
    max_proposals batches with no positive sampled growth weight.
    """

    def inside_electrodes(points):
        if geometry == "radial":
            return jnp.linalg.norm(points, axis=-1) + particle_radius < outer_radius
        target, enclosure = _electrode_clearances(
            points, outer_radius, particle_radius, geometry
        )
        return jnp.minimum(target, enclosure) > particle_radius

    def short_of_target(point):
        if geometry == "radial":
            return jnp.linalg.norm(point) + 3 * particle_radius < outer_radius
        target, _ = _electrode_clearances(
            point, outer_radius, particle_radius, geometry
        )
        return target > 3 * particle_radius

    def grow(state):
        def propose(carry):
            key, _, _, _, _, batches = carry
            key, parent_key, direction_key, walk_key = jax.random.split(key, 4)
            parents = jax.random.randint(parent_key, (candidates,), 0, state.count)
            points = state.positions[parents] + 2 * particle_radius * directions(
                direction_key, (candidates, state.positions.shape[1])
            )
            valid = (
                cluster_distance(points, state.positions, state.count)
                >= 2 * particle_radius * (1 - 1e-5)
            ) & inside_electrodes(points)

            def field(_):
                # Invalid proposals start inside the seed and terminate immediately.
                queries = jnp.where(valid[:, None], points, state.positions[0])
                return estimate_potential(
                    state.positions,
                    state.count,
                    queries,
                    walk_key,
                    particle_radius=particle_radius,
                    outer_radius=outer_radius,
                    geometry=geometry,
                    walkers=walkers,
                    max_hops=max_hops,
                    epsilon=epsilon,
                )

            estimate = lax.cond(
                eta == 0,
                lambda _: Estimate(
                    jnp.zeros(candidates), jnp.zeros(candidates), jnp.int32(0)
                ),
                field,
                operand=None,
            )
            positive = valid & ((estimate.potential > 0) | (eta == 0))
            logits = jnp.where(
                positive,
                eta * jnp.log(jnp.maximum(estimate.potential, 1e-30)),
                -jnp.inf,
            )
            return key, points, parents, logits, estimate, batches + 1

        def retry(carry):
            return ~jnp.any(jnp.isfinite(carry[3])) & (carry[-1] < max_proposals)

        initial = (
            state.key,
            jnp.zeros((candidates, state.positions.shape[1])),
            jnp.zeros(candidates, dtype=jnp.int32),
            jnp.full(candidates, -jnp.inf),
            Estimate(jnp.zeros(candidates), jnp.zeros(candidates), jnp.int32(0)),
            jnp.int32(0),
        )
        key, points, parents, logits, estimate, batches = lax.while_loop(
            retry, propose, initial
        )
        added = jnp.any(jnp.isfinite(logits))
        key, sample_key = jax.random.split(key)

        def attach(_):
            chosen = jax.random.categorical(sample_key, logits).astype(jnp.int32)
            point = points[chosen]
            positions = state.positions.at[state.count].set(point)
            parents_out = state.parents.at[state.count].set(parents[chosen])
            count = state.count + 1
            active = (count < len(positions)) & short_of_target(point)
            return State(
                positions, parents_out, count, key, active
            ), estimate.potential[chosen]

        state, potential = lax.cond(
            added,
            attach,
            lambda _: (
                state._replace(key=key, active=jnp.array(False)),
                jnp.float32(0),
            ),
            operand=None,
        )
        return state, History(added, potential, jnp.max(estimate.unresolved), batches)

    def step(state, _):
        return lax.cond(
            state.active,
            grow,
            lambda state: (
                state,
                History(jnp.array(False), jnp.float32(0), jnp.float32(0), jnp.int32(0)),
            ),
            state,
        )

    return lax.scan(step, state, xs=None, length=steps)
