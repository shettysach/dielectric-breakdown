import unittest
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from dielectric_breakdown import off_lattice as dbm
try:
    from dielectric_breakdown.pallas import cluster_distance
except ImportError:
    cluster_distance = None


@unittest.skipIf(cluster_distance is None, "Requires the Pallas extra and Python 3.12+")
class PallasTests(unittest.TestCase):
    def test_distance_masks_capacity_and_pads_queries(self):
        positions = jnp.zeros((129, 2)).at[:2].set(jnp.array([[10., 0.], [13., 0.]]))
        queries = jnp.array([[0., 0.], [11., 0.], [13., 4.], [13., 0.], [-2., 0.]])
        distance = jax.jit(cluster_distance)
        np.testing.assert_allclose(distance(queries, positions, jnp.int32(2)),
                                   [10., 1., 4., 0., 12.], rtol=1e-6)
        self.assertTrue(bool(jnp.all(jnp.isinf(distance(queries, positions, jnp.int32(0))))))

    def test_3d_fallback(self):
        positions = jnp.zeros((3, 3))
        queries = jnp.array([[1., 2., 2.], [0., 0., 0.]])
        np.testing.assert_array_equal(
            jax.jit(cluster_distance)(queries, positions, jnp.int32(1)), [3., 0.])

    def test_active_mask_handles_finished_groups_and_padding(self):
        positions = jnp.zeros((129, 2)).at[:2].set(jnp.array([[10., 0.], [13., 0.]]))
        queries = jnp.arange(18, dtype=jnp.float32).reshape(9, 2)
        expected = dbm.cluster_distance(queries, positions, jnp.int32(2))
        for active in (
            jnp.ones(9, dtype=bool),
            jnp.zeros(9, dtype=bool),
            jnp.arange(9) % 3 == 0,
            jnp.arange(9) == 8,
        ):
            actual = jax.jit(cluster_distance)(queries, positions, jnp.int32(2), active=active)
            np.testing.assert_allclose(actual[active], expected[active], rtol=2e-6)
            self.assertTrue(bool(jnp.all(jnp.isinf(actual[~active]))))

    def test_random_distances_match_reference(self):
        key1, key2 = jax.random.split(jax.random.key(9))
        positions = jax.random.normal(key1, (193, 2))
        queries = jax.random.normal(key2, (67, 2))
        for count in (1, 117, 193):
            n = jnp.int32(count)
            np.testing.assert_allclose(
                jax.jit(cluster_distance)(queries, positions, n),
                dbm.cluster_distance(queries, positions, n), rtol=2e-6, atol=1e-6)

    def test_growth_matches_jax(self):
        state = dbm.initialize(129, seed=7)
        options = dict(steps=8, candidates=8, walkers=8, max_hops=128)
        expected = jax.block_until_ready(dbm.simulate(state, **options))
        actual = jax.block_until_ready(dbm.simulate(state, distance_backend="pallas", **options))
        np.testing.assert_array_equal(actual[0].positions, expected[0].positions)
        np.testing.assert_array_equal(actual[0].parents, expected[0].parents)
        for a, b in zip(actual[1], expected[1]):
            np.testing.assert_array_equal(a, b)

    def test_analytic_potential(self):
        estimate = jax.jit(partial(dbm.estimate_potential, distance_backend="pallas",
                                   walkers=8192, max_hops=256, outer_radius=16., epsilon=.002))
        radii = jnp.array([2., 4., 8.])
        answer = estimate(jnp.zeros((1, 2)), jnp.int32(1),
                          jnp.stack((radii, jnp.zeros_like(radii)), axis=1), jax.random.key(0))
        np.testing.assert_allclose(answer.potential, jnp.log(radii)/jnp.log(16.), atol=.025)
        self.assertLess(float(answer.unresolved.max()), .005)


if __name__ == "__main__":
    unittest.main()
