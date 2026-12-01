import unittest

import numpy as np

from dielectric_breakdown.render import particle_geometry, rasterize


class RenderTests(unittest.TestCase):
    def test_single_seed_and_3d_positions(self):
        points, edges = particle_geometry([[0, 0]], [-1], 1.0)
        self.assertEqual(points.tolist(), [[0, 0]])
        self.assertEqual(edges.shape, (0, 2))
        seed = rasterize([[0, 0]], [-1], resolution=33, glow=0)
        np.testing.assert_array_equal(seed[16, 16], (45, 23, 67))
        coordinates = np.array([[0, 0, 0], [0, 2, 0], [0, 2, 2]])
        points, edges = particle_geometry(coordinates, [-1, 0, 1], 1.0)
        self.assertTrue(np.array_equal(points, coordinates))
        self.assertEqual(edges.tolist(), [[0, 1], [1, 2]])
        pixels = rasterize(coordinates, [-1, 0, 1], resolution=33)
        self.assertEqual(pixels.shape, (33, 33, 3))
        self.assertGreater(int(pixels.max()), 0)

    def test_tiled_stroke_matches_reference_across_tile_boundary(self):
        y, x = np.indices((65, 65)) + 0.5
        # The ten-unit viewport centers this two-unit horizontal segment.
        distance = np.hypot(x - np.clip(x, 26, 39), y - 32.5)
        coverage = np.clip(0.22 * 6.5 + 0.5 - distance, 0, 1)
        for palette, midpoint in (
            ("cosmic", (53, 122, 221)),
            ("mako", (52, 135, 166)),
            ("rocket", (218, 41, 73)),
            ("magma", (210, 66, 111)),
            ("viridis", (33, 145, 140)),
        ):
            with self.subTest(palette=palette):
                pixels = rasterize(
                    [[0, 0], [2, 0]],
                    [-1, 0],
                    resolution=65,
                    supersample=1,
                    glow=0,
                    palette=palette,
                )
                expected = np.rint(coverage[..., None] * midpoint).astype(np.uint8)
                np.testing.assert_array_equal(pixels, expected)

    def test_crowded_tile_draws_bonds_in_later_chunks(self):
        positions = [(2 * index, 0) for index in range(41)]
        pixels = rasterize(
            positions,
            list(range(-1, 40)),
            resolution=32,
            width=0.7,
            supersample=1,
            glow=0,
        )
        self.assertGreater(int(pixels[15, 30, 1]), 0)

    def test_off_lattice_geometry_uses_recorded_bonds(self):
        positions = np.array([[0, 0], [1.2, 1.6], [2.4, 3.2]])
        points, edges = particle_geometry(positions, [-1, 0, 1], 1.0)
        self.assertTrue(np.allclose(points, positions))
        self.assertEqual(edges.tolist(), [[0, 1], [1, 2]])
        with self.assertRaises(ValueError):
            particle_geometry(positions, [-1, 2, 0], 1.0)
        with self.assertRaises(ValueError):
            particle_geometry(positions * 2, [-1, 0, 1], 1.0)

    def test_multiple_seed_geometry_renders_an_isolated_seed(self):
        positions = [[-4, 0], [4, 0], [-2, 0]]
        parents = [-1, -1, 0]
        _, edges = particle_geometry(positions, parents, 1.0)
        self.assertEqual(edges.tolist(), [[0, 2]])
        pixels = rasterize(positions, parents, resolution=120, glow=0)
        np.testing.assert_array_equal(pixels[60, 100], (45, 23, 67))
        self.assertGreater(int(pixels[60, 25, 2]), 0)


if __name__ == "__main__":
    unittest.main()
