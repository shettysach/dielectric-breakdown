"""Rasterize off-lattice DBM clusters with JAX."""

import argparse
import json
import math
from collections import defaultdict
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

TILE_SIZE = 32
TILE_BATCH = 32
BONDS_PER_CHUNK = 16
DEFAULT_PALETTE = "cosmic"
# Sampled CMasher, Seaborn, and Matplotlib gradients for drawing on black.
PALETTES = {
    # CMasher cosmic sampled from 18% to 100%. See the adjacent license.
    "cosmic": (
        (45, 23, 67),
        (75, 24, 130),
        (97, 7, 211),
        (79, 78, 230),
        (53, 122, 221),
        (32, 158, 216),
        (16, 190, 215),
        (7, 223, 214),
        (95, 253, 208),
    ),
    "mako": (
        (48, 32, 64),
        (62, 51, 101),
        (64, 76, 145),
        (55, 105, 159),
        (52, 135, 166),
        (54, 163, 172),
        (71, 191, 174),
        (124, 214, 176),
        (192, 234, 205),
    ),
    "rocket": (
        (56, 27, 65),
        (93, 31, 82),
        (136, 31, 92),
        (179, 25, 88),
        (218, 41, 73),
        (239, 83, 63),
        (245, 131, 91),
        (247, 174, 134),
        (249, 213, 189),
    ),
    "magma": (
        (34, 17, 80),
        (79, 18, 123),
        (123, 35, 130),
        (166, 49, 125),
        (210, 66, 111),
        (243, 101, 92),
        (253, 152, 105),
        (254, 204, 143),
        (252, 253, 191),
    ),
    "viridis": (
        (68, 1, 84),
        (71, 45, 123),
        (59, 82, 139),
        (44, 114, 142),
        (33, 145, 140),
        (39, 173, 129),
        (92, 200, 99),
        (170, 220, 50),
        (253, 231, 37),
    ),
}


def particle_geometry(positions, parents, particle_radius):
    """Use recorded off-lattice bonds directly, without coordinate changes."""
    positions = np.asarray(positions, dtype=np.float32)
    parents = np.asarray(parents)
    if (
        positions.ndim != 2
        or positions.shape[1] not in (2, 3)
        or not len(positions)
        or not np.all(np.isfinite(positions))
        or parents.shape != (len(positions),)
        or parents[0] != -1
        or not np.issubdtype(parents.dtype, np.integer)
        or np.any(parents[1:] < -1)
        or np.any(parents[1:] >= np.arange(1, len(positions)))
    ):
        raise ValueError(
            "Expected finite 2D/3D positions and -1 for a seed or an earlier parent index."
        )
    children = np.flatnonzero(parents >= 0)
    edges = np.column_stack((parents[children], children)).astype(np.int32)
    lengths = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
    if (
        not math.isfinite(particle_radius)
        or particle_radius <= 0
        or not np.allclose(lengths, 2 * particle_radius, rtol=1e-4, atol=1e-5)
    ):
        raise ValueError(
            "Off-lattice bonds must connect touching particles of the recorded radius."
        )
    return positions, edges


def _root_distances(positions, edges):
    if len(edges) == len(positions) - 1:
        return np.linalg.norm(positions - positions[0], axis=1)
    roots = np.arange(len(positions))
    for parent, child in edges:
        roots[child] = roots[parent]
    return np.linalg.norm(positions - positions[roots], axis=1)


def _project(positions, resolution, particle_radius, width):
    if positions.shape[1] == 3:
        # Orthographic view from the same direction as the previous 3D camera.
        view = np.array([2.4, 1.8, 2.4])
        right = np.cross([0.0, 1.0, 0.0], view)
        right /= np.linalg.norm(right)
        up = np.cross(view / np.linalg.norm(view), right)
        positions = positions @ np.column_stack((right, up))
    minimum = positions.min(axis=0)
    maximum = positions.max(axis=0)
    radius = width * particle_radius
    margin = max(2 * particle_radius, 1.5 * radius)
    extent = max(float((maximum - minimum).max()) + 2 * margin, 10 * particle_radius)
    scale = resolution / extent
    centered = positions - (minimum + maximum) / 2
    pixels = centered * np.array([scale, -scale]) + resolution / 2
    return pixels.astype(np.float32), radius * scale


def _tile_batches(starts, ends, reach, tiles_per_side):
    """Group occupied tiles by the number of fixed-size bond chunks they need."""
    lower = np.floor((np.minimum(starts, ends) - reach) / TILE_SIZE).astype(int)
    upper = np.floor((np.maximum(starts, ends) + reach) / TILE_SIZE).astype(int)
    lower = np.clip(lower, 0, tiles_per_side - 1)
    upper = np.clip(upper, 0, tiles_per_side - 1)
    bins = defaultdict(list)
    for bond, ((x0, y0), (x1, y1)) in enumerate(zip(lower, upper, strict=True)):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                bins[y * tiles_per_side + x].append(bond)

    groups = defaultdict(list)
    for tile, bonds in bins.items():
        chunks = (len(bonds) + BONDS_PER_CHUNK - 1) // BONDS_PER_CHUNK
        groups[chunks].append((tile, bonds))
    for chunks, rows in groups.items():
        indices = np.empty(len(rows), dtype=np.int32)
        bond_ids = np.full((len(rows), chunks, BONDS_PER_CHUNK), -1, dtype=np.int32)
        for row, (tile, bonds) in enumerate(rows):
            indices[row] = tile
            bond_ids[row].ravel()[: len(bonds)] = bonds
        yield indices, bond_ids


@partial(jax.jit, static_argnames=("supersample", "tiles_per_side"))
def _rasterize_tiles(
    indices, bond_ids, starts, ends, colors, radius, *, supersample, tiles_per_side
):
    samples_per_side = TILE_SIZE * supersample
    coord = (jnp.arange(samples_per_side, dtype=jnp.float32) + 0.5) / supersample
    x, y = jnp.meshgrid(coord, coord, indexing="xy")
    offsets = jnp.stack((x.ravel(), y.ravel()), axis=-1)

    def draw_tile(tile_data):
        tile, chunks = tile_data
        origin = TILE_SIZE * jnp.stack((tile % tiles_per_side, tile // tiles_per_side))
        samples = offsets + origin

        def nearest(carry, chunk):
            best_distance, best_bond = carry
            ids = jnp.maximum(chunk, 0)
            delta = ends[ids] - starts[ids]
            length_squared = jnp.sum(delta * delta, axis=-1)
            to_sample = samples[:, None, :] - starts[ids][None, :, :]
            projection = jnp.sum(to_sample * delta, axis=-1)
            along = jnp.clip(
                projection / jnp.where(length_squared > 0, length_squared, 1.0),
                0.0,
                1.0,
            )
            offset = to_sample - along[..., None] * delta
            distances = jnp.sum(offset * offset, axis=-1)
            distances = jnp.where(chunk >= 0, distances, jnp.inf)
            winner = jnp.argmin(distances, axis=-1)
            distance = jnp.take_along_axis(distances, winner[:, None], axis=-1)[:, 0]
            closer = distance < best_distance
            return (
                jnp.where(closer, distance, best_distance),
                jnp.where(closer, ids[winner], best_bond),
            ), None

        initial = (
            jnp.full(offsets.shape[0], jnp.inf, dtype=jnp.float32),
            jnp.zeros(offsets.shape[0], dtype=jnp.int32),
        )
        (distance_squared, bond), _ = lax.scan(nearest, initial, chunks)
        coverage = jnp.clip(
            (radius - jnp.sqrt(distance_squared)) * supersample + 0.5, 0, 1
        )
        rgb = (colors[bond] * coverage[:, None]).reshape(
            TILE_SIZE, supersample, TILE_SIZE, supersample, 3
        )
        return jnp.rint(rgb.mean(axis=(1, 3))).astype(jnp.uint8)

    return lax.map(draw_tile, (indices, bond_ids), batch_size=TILE_BATCH)


@partial(jax.jit, static_argnames=("resolution",))
def _assemble_tiles(indices, tiles, resolution):
    side = (resolution + TILE_SIZE - 1) // TILE_SIZE
    canvas = jnp.zeros((side * side, TILE_SIZE, TILE_SIZE, 3), dtype=jnp.uint8)
    canvas = canvas.at[indices].set(tiles, unique_indices=True)
    return (
        canvas.reshape(side, side, TILE_SIZE, TILE_SIZE, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(side * TILE_SIZE, side * TILE_SIZE, 3)[:resolution, :resolution]
    )


def _gaussian_blur(image, sigma):
    radius = math.ceil(3 * sigma)
    offsets = jnp.arange(-radius, radius + 1, dtype=jnp.float32)
    weights = jnp.exp(-0.5 * (offsets / sigma) ** 2)
    weights = weights / jnp.sum(weights)
    horizontal = jnp.broadcast_to(weights[None, :, None, None], (1, len(weights), 1, 3))
    vertical = horizontal.swapaxes(0, 1)
    for kernel in (horizontal, vertical):
        image = lax.conv_general_dilated(
            image,
            kernel,
            (1, 1),
            "SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            feature_group_count=3,
        )
    return image


@jax.jit
def _apply_glow(strokes, strength):
    resolution = strokes.shape[0]
    scale = max(1, resolution // 1024)
    if scale > 1:
        # Pool at the scale of the glow so the two blurs stay small at 6K.
        pad = (0, -resolution % scale)
        coarse = (
            lax.reduce_window(
                strokes.astype(jnp.float32),
                0.0,
                lax.add,
                (scale, scale, 1),
                (scale, scale, 1),
                (pad, pad, (0, 0)),
            )
            / scale**2
        )
    else:
        coarse = strokes.astype(jnp.float32)
    sigma = resolution / (1024 * scale)
    halo = (
        _gaussian_blur(coarse[None], 2 * sigma)
        + 0.5 * _gaussian_blur(coarse[None], 6 * sigma)
    )[0]
    # Interpolate the halo in row batches, keeping float work bounded.
    coords = (jnp.arange(resolution, dtype=jnp.float32) + 0.5) / scale - 0.5
    coords = jnp.clip(coords, 0, halo.shape[0] - 1)
    lower = coords.astype(jnp.int32)
    upper = jnp.minimum(lower + 1, halo.shape[0] - 1)
    fraction = coords - lower
    horizontal = (
        halo[:, lower] + (halo[:, upper] - halo[:, lower]) * fraction[None, :, None]
    )

    def blend_row(row_data):
        row, low, high, weight = row_data
        glow = horizontal[low] + (horizontal[high] - horizontal[low]) * weight
        return jnp.rint(jnp.clip(row + strength * glow, 0, 255)).astype(jnp.uint8)

    return lax.map(blend_row, (strokes, lower, upper, fraction), batch_size=TILE_SIZE)


def _validate_png_options(resolution, width, supersample, glow):
    if (
        resolution < 1
        or supersample < 1
        or not math.isfinite(width)
        or width <= 0
        or not math.isfinite(glow)
        or glow < 0
    ):
        raise ValueError(
            "Require positive resolution, width and supersample, and finite glow >= 0."
        )


def rasterize(
    positions,
    parents,
    *,
    resolution=1024,
    width=0.22,
    supersample=2,
    glow=0.2,
    particle_radius=1.0,
    palette: str = DEFAULT_PALETTE,
):
    """Return an RGB uint8 JAX array from a cluster's active positions and parents."""
    _validate_png_options(resolution, width, supersample, glow)
    rgb_stops = PALETTES.get(palette)
    if rgb_stops is None:
        raise ValueError(
            f"Unknown palette {palette!r}. Choose from {', '.join(PALETTES)}."
        )
    positions, edges = particle_geometry(positions, parents, particle_radius)
    points, radius = _project(positions, resolution, particle_radius, width)
    radial = _root_distances(positions, edges)
    attached = np.zeros(len(points), dtype=bool)
    attached[edges.ravel()] = True
    isolated = np.flatnonzero(~attached).astype(np.int32)
    edges = np.concatenate((edges, np.column_stack((isolated, isolated))))
    starts, ends = points[edges[:, 0]], points[edges[:, 1]]
    shades = radial[edges].mean(axis=1) / max(float(radial.max()), 1.0)
    stops = jnp.linspace(0, 1, len(rgb_stops))
    colors = jax.vmap(jnp.interp, in_axes=(None, None, 1), out_axes=1)(
        shades, stops, jnp.array(rgb_stops, dtype=jnp.float32)
    )
    starts_device, ends_device = jnp.asarray(starts), jnp.asarray(ends)
    side = (resolution + TILE_SIZE - 1) // TILE_SIZE
    tile_indices, tile_images = [], []
    for indices, bonds in _tile_batches(starts, ends, radius + 0.5 / supersample, side):
        indices = jnp.asarray(indices)
        tile_indices.append(indices)
        tile_images.append(
            _rasterize_tiles(
                indices,
                jnp.asarray(bonds),
                starts_device,
                ends_device,
                colors,
                radius,
                supersample=supersample,
                tiles_per_side=side,
            )
        )
    strokes = _assemble_tiles(
        jnp.concatenate(tile_indices), jnp.concatenate(tile_images), resolution
    )
    return _apply_glow(strokes, glow) if glow else strokes


def require_png_encoder():
    """Load the optional PNG encoder before starting an image export."""
    try:
        from PIL import Image
    except ModuleNotFoundError as error:
        if error.name != "PIL":
            raise
        raise RuntimeError(
            "Install the render extra with uv run --extra render to save PNGs."
        ) from error
    return Image


def render(positions, parents, output, **options):
    """Rasterize and save a cluster as a PNG."""
    image = require_png_encoder()
    pixels = rasterize(positions, parents, **options)
    image.fromarray(np.asarray(pixels)).save(output, format="PNG")


def add_png_arguments(parser):
    group = parser.add_argument_group("PNG rendering options")
    group.add_argument("--resolution", type=int, default=1024)
    group.add_argument(
        "--palette",
        choices=tuple(PALETTES),
        default=DEFAULT_PALETTE,
        help="Branch color palette, defaults to %(default)s",
    )
    group.add_argument(
        "--width",
        type=float,
        default=0.22,
        help="Branch width as a fraction of the particle diameter",
    )
    group.add_argument("--supersample", type=int, default=2, help="Antialiasing scale")
    group.add_argument(
        "--glow", type=float, default=0.2, help="Glow intensity; 0 disables it"
    )


def png_options(args):
    _validate_png_options(args.resolution, args.width, args.supersample, args.glow)
    return {
        "resolution": args.resolution,
        "width": args.width,
        "supersample": args.supersample,
        "glow": args.glow,
        "palette": args.palette,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="JSON produced by dielectric-breakdown"
    )
    parser.add_argument("--output", type=Path, default=Path("pattern.png"))
    add_png_arguments(parser)
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text())
        if data.get("model") != "off-lattice-dbm":
            raise ValueError(
                "Expected saved off-lattice DBM data from dielectric-breakdown."
            )
        render(
            data["positions"],
            data["parents"],
            args.output,
            particle_radius=data.get("particle_radius", 1.0),
            **png_options(args),
        )
    except (
        AttributeError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        parser.error(str(error))
    print(f"Device: {jax.devices()[0]}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
