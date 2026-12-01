import unittest
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from dielectric_breakdown import off_lattice as dbm

try:
    from dielectric_breakdown.pallas import _tpu_distance, cluster_distance
except ImportError:
    cluster_distance = None


@unittest.skipIf(cluster_distance is None, "Requires the Pallas extra and Python 3.12+")
class PallasTests(unittest.TestCase):
    def test_tpu_lowering_without_hardware(self):
        from jax import export

        mesh = jax.sharding.AbstractMesh(
            (1,), ("device",),
            abstract_device=jax.sharding.AbstractDevice(
                device_kind="TPU v6 lite", num_cores=1, platform="tpu"
            ),
        )
        args = (
            jax.ShapeDtypeStruct((137, 2), jnp.float32),
            jax.ShapeDtypeStruct((193, 2), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((137,), jnp.int32),
        )
        distance = cluster_distance
        assert distance is not None
        with jax.sharding.use_abstract_mesh(mesh):
            # Export the public dispatcher too: a fallback-only implementation
            # must not accidentally pass this test.
            lowered = export.export(jax.jit(
                lambda q, p, n, a: distance(q, p, n, active=a)
            ), platforms=("tpu",))(*args)
        self.assertIn("tpu_cluster_distance", lowered.mlir_module())

    def test_tpu_tiles_match_reference_in_interpreter(self):
        # Exercise the TPU kernel itself, rather than the CPU fallback. Both
        # axes span multiple tiles, with partially occupied and padded tails.
        key1, key2 = jax.random.split(jax.random.key(21))
        positions = jax.random.normal(key1, (193, 2))
        queries = jax.random.normal(key2, (137, 2))
        distance = jax.jit(partial(_tpu_distance, interpret=True))
        for count in (0, 1, 117, 129, 193):
            for active in (jnp.ones(137, dtype=jnp.int32),
                           (jnp.arange(137) >= 128).astype(jnp.int32),
                           jnp.zeros(137, dtype=jnp.int32)):
                with self.subTest(count=count, active=int(active.sum())):
                    expected = jnp.where(
                        active != 0,
                        dbm.cluster_distance(queries, positions, jnp.int32(count)),
                        jnp.inf,
                    )
                    actual = distance(queries, positions, jnp.int32(count), active)
                    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-6)

    @unittest.skipUnless(any(d.platform == "tpu" for d in jax.devices()), "Requires TPU")
    def test_tpu_compiled_distance(self):
        assert cluster_distance is not None
        positions = jax.random.normal(jax.random.key(1), (193, 2))
        queries = jax.random.normal(jax.random.key(2), (137, 2))
        active = (jnp.arange(137) % 3 != 0).astype(jnp.int32)
        actual = jax.jit(cluster_distance)(queries, positions, jnp.int32(129), active=active)
        expected = jnp.where(
            active != 0, dbm.cluster_distance(queries, positions, jnp.int32(129)), jnp.inf
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-6)

    def test_distance_masks_capacity_and_pads_queries(self):
        assert cluster_distance is not None
        positions = jnp.zeros((129, 2)).at[:2].set(jnp.array([[10., 0.], [13., 0.]]))
        queries = jnp.array([[0., 0.], [11., 0.], [13., 4.], [13., 0.], [-2., 0.]])
        distance = jax.jit(cluster_distance)
        np.testing.assert_allclose(distance(queries, positions, jnp.int32(2)),
                                   [10., 1., 4., 0., 12.], rtol=1e-6)
        self.assertTrue(bool(jnp.all(jnp.isinf(distance(queries, positions, jnp.int32(0))))))

    def test_3d_fallback(self):
        assert cluster_distance is not None
        positions = jnp.zeros((3, 3))
        queries = jnp.array([[1., 2., 2.], [0., 0., 0.]])
        np.testing.assert_array_equal(
            jax.jit(cluster_distance)(queries, positions, jnp.int32(1)), [3., 0.])

    def test_active_mask_handles_finished_groups_and_padding(self):
        assert cluster_distance is not None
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
        assert cluster_distance is not None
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
        options = {"steps": 8, "candidates": 8, "walkers": 8, "max_hops": 128}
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
