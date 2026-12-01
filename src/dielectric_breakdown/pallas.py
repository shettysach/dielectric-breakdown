"""Optional Pallas distance queries; other devices and 3D use ordinary JAX."""

import jax
import jax.numpy as jnp
from jax import lax
from jax import pallas as pl
from jax.pallas import mosaic_gpu as mgpu

from .off_lattice import cluster_distance as reference_distance


def _cuda_distance(points, positions, count):
    capacity = pl.next_power_of_2(len(positions))
    queries = (len(points) + 3) // 4 * 4
    # Contiguous coordinate vectors let each block reuse its particle loads.
    centers = jnp.pad(positions.T, ((0, 0), (0, capacity - len(positions))))
    starts = jnp.pad(points, ((0, queries - len(points)), (0, 0)))

    @mgpu.kernel(
        out_type=jax.ShapeDtypeStruct((queries,), points.dtype),
        grid=(queries // 4,),
        grid_names=("query_group",),
    )
    def kernel(q, p, n, out):
        group = lax.axis_index("query_group")
        x, y = p[0, :], p[1, :]
        occupied = jnp.arange(capacity) < n[()]
        for offset in range(4):
            index = 4 * group + offset
            dx, dy = x - q[index, 0], y - q[index, 1]
            squared = jnp.where(occupied, dx * dx + dy * dy, jnp.inf)
            out[index] = jnp.sqrt(jnp.min(squared))

    return kernel(starts, centers, count)[:len(points)]


def cluster_distance(points, positions, count):
    """Nearest occupied center distance, using Mosaic GPU for float32 2D CUDA."""
    if (
        points.shape[-1] != 2
        or points.dtype != jnp.float32
        or positions.dtype != jnp.float32
        or len(positions) < 128
        or not len(points)
    ):
        return reference_distance(points, positions, count)
    return lax.platform_dependent(
        points, positions, count, cuda=_cuda_distance, default=reference_distance
    )
