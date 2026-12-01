import unittest
from functools import partial

import jax
import jax.numpy as jnp

from dielectric_breakdown import off_lattice as dbm


class OffLatticeTests(unittest.TestCase):
    def test_active_distance_batches_match_full_search(self):
        state = dbm.initialize(128)
        state = state._replace(
            positions=state.positions.at[1].set(jnp.array([3.0, 0.0])),
            count=jnp.int32(2),
        )
        queries = jax.random.normal(state.key, (67, 2))
        full = dbm.cluster_distance(queries, state.positions, state.count)
        for active in (
            jnp.ones(67, dtype=bool),
            jnp.arange(67) % 3 == 0,
            jnp.arange(67) == 66,
            jnp.zeros(67, dtype=bool),
        ):
            batched = jax.jit(dbm.active_cluster_distance)(
                queries, state.positions, state.count, active
            )
            self.assertTrue(bool(jnp.allclose(batched[active], full[active])))

    def test_potential_matches_concentric_circle_solution(self):
        state = dbm.initialize(1)
        radii = jnp.array([2.0, 4.0, 8.0])
        queries = jnp.stack((radii, jnp.zeros_like(radii)), axis=1)
        estimate = jax.jit(partial(dbm.estimate_potential, walkers=8192, max_hops=256))(
            state.positions,
            state.count,
            queries,
            state.key,
            outer_radius=16.0,
            epsilon=0.002,
        )
        expected = jnp.log(radii) / jnp.log(16.0)
        self.assertTrue(bool(jnp.all(jnp.abs(estimate.potential - expected) < 0.025)))
        self.assertLess(float(estimate.unresolved.max()), 0.005)

    def test_potential_matches_concentric_sphere_solution(self):
        state = dbm.initialize(1, dimensions=3)
        queries = jnp.array([[2.0, 0, 0], [4.0, 0, 0]])
        estimate = jax.jit(partial(dbm.estimate_potential, walkers=8192, max_hops=256))(
            state.positions,
            state.count,
            queries,
            state.key,
            outer_radius=16.0,
            epsilon=0.002,
        )
        expected = (1 - 1 / queries[:, 0]) / (1 - 1 / 16)
        self.assertTrue(bool(jnp.all(jnp.abs(estimate.potential - expected) < 0.025)))

    def test_boundary_values_and_unfinished_walks(self):
        state = dbm.initialize(1)
        queries = jnp.array([[1.0, 0], [16.0, 0], [2.0, 0]])
        estimate = dbm.estimate_potential(
            state.positions,
            state.count,
            queries,
            state.key,
            outer_radius=16.0,
            walkers=4,
            max_hops=0,
        )
        self.assertEqual(estimate.potential.tolist(), [0, 1, 0])
        self.assertEqual(estimate.unresolved.tolist(), [0, 0, 1])

    def test_directional_geometry_boundary_values(self):
        state = dbm.initialize(1)
        strike_queries = jnp.array(
            [[0, 0], [0, -16], [0, 4], [16, -8], [2, -2]], dtype=jnp.float32
        )
        for geometry, queries in (
            ("strike", strike_queries),
            ("tree", strike_queries * jnp.array([1, -1])),
            ("multi", strike_queries),
            ("spark", jnp.array([[0, 0], [9.6, -12.8], [-32, 0], [32, 0], [2, -2]])),
        ):
            with self.subTest(geometry=geometry):
                estimate = dbm.estimate_potential(
                    state.positions,
                    state.count,
                    queries,
                    state.key,
                    geometry=geometry,
                    outer_radius=16.0,
                    walkers=1,
                    max_hops=0,
                )
                self.assertEqual(estimate.potential.tolist(), [0, 1, 0, 0, 0])
                self.assertEqual(estimate.unresolved.tolist(), [0, 0, 0, 0, 1])

    def test_multi_grows_from_three_seeds(self):
        initial = dbm.initialize(7, dimensions=3, geometry="multi", outer_radius=20.0)
        final, history = dbm.simulate(
            initial,
            steps=4,
            geometry="multi",
            outer_radius=20.0,
            eta=0.0,
            candidates=16,
            walkers=1,
        )
        self.assertEqual(int(history.added.sum()), 4)
        self.assertEqual(final.positions[:3, 0].tolist(), [-10, 0, 10])
        self.assertEqual(final.parents[:3].tolist(), [-1, -1, -1])
        self.assertTrue(bool(jnp.all(final.parents[3:] >= 0)))

    def test_growth_records_touching_nonoverlapping_particles(self):
        initial = dbm.initialize(17, seed=3)
        options = {"steps": 16, "candidates": 16, "walkers": 16, "max_hops": 128}
        final, history = dbm.simulate(initial, **options)
        again, _ = dbm.simulate(initial, **options)
        self.assertTrue(bool(jnp.array_equal(final.positions, again.positions)))
        chunk_options = options | {"steps": 8}
        first, _ = dbm.simulate(initial, **chunk_options)
        continued, _ = dbm.simulate(first, **chunk_options)
        self.assertTrue(bool(jnp.array_equal(final.positions, continued.positions)))
        self.assertTrue(bool(jnp.array_equal(final.parents, continued.parents)))
        count = int(final.count)
        self.assertEqual(count, 17)
        self.assertEqual(int(history.added.sum()), 16)
        points = final.positions[:count]
        parents = final.parents[1:count]
        self.assertTrue(bool(jnp.all(parents < jnp.arange(1, count))))
        self.assertTrue(
            bool(
                jnp.allclose(
                    jnp.linalg.norm(points[1:] - points[parents], axis=1),
                    2.0,
                    atol=1e-5,
                )
            )
        )
        distances = jnp.linalg.norm(points[:, None] - points[None, :], axis=-1)
        distances = distances + jnp.eye(count) * 100
        self.assertGreaterEqual(float(distances.min()), 2 * (1 - 1e-5))
        self.assertTrue(bool(jnp.any(jnp.abs(points - jnp.round(points)) > 0.1)))

    def test_stopping_and_batched_3d_growth(self):
        state = dbm.initialize(9)
        final, history = dbm.simulate(
            state, steps=8, eta=0.0, outer_radius=4.1, candidates=8, walkers=1
        )
        self.assertEqual(int(final.count), 2)
        self.assertFalse(bool(final.active))
        self.assertEqual(int(history.added.sum()), 1)
        state = dbm.initialize(5, dimensions=3)
        keys = jax.random.split(state.key, 2)
        batch = jax.vmap(
            lambda key: dbm.simulate(
                state._replace(key=key), steps=4, eta=0.0, candidates=16, walkers=1
            )[0]
        )(keys)
        self.assertEqual(batch.positions.shape, (2, 5, 3))
        self.assertEqual(batch.count.tolist(), [5, 5])


if __name__ == "__main__":
    unittest.main()
