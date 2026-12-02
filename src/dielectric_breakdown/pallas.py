"""Optional CUDA and TPU Pallas distance queries; 3D uses ordinary JAX."""

import jax
import jax.numpy as jnp
from jax import lax
from jax import pallas as pl

from .off_lattice import cluster_distance as reference_distance


def _cuda_distance(points, positions, count, active):
    from jax.pallas import mosaic_gpu as mgpu

    capacity = pl.next_power_of_2(len(positions))
    queries = (len(points) + 3) // 4 * 4
    # Contiguous coordinate vectors let each block reuse its particle loads.
    centers = jnp.pad(positions.T, ((0, 0), (0, capacity - len(positions))))
    starts = jnp.pad(points, ((0, queries - len(points)), (0, 0)))
    active = jnp.pad(active, (0, queries - len(points)))

    @mgpu.kernel(
        out_type=jax.ShapeDtypeStruct((queries,), points.dtype),
        grid=(queries // 4,),
        grid_names=("query_group",),
    )
    def kernel(q, p, n, live, out):
        group = lax.axis_index("query_group")
        for offset in range(4):
            out[4 * group + offset] = jnp.inf

        # Uniform block branch: finished groups never load particle coordinates.
        @pl.when(sum(live[4 * group + i] for i in range(4)) != 0)
        def search():
            x, y = p[0, :], p[1, :]
            occupied = jnp.arange(capacity) < n[()]
            for offset in range(4):
                index = 4 * group + offset
                dx, dy = x - q[index, 0], y - q[index, 1]
                squared = jnp.where(occupied, dx * dx + dy * dy, jnp.inf)
                out[index] = jnp.where(
                    live[index] != 0, jnp.sqrt(jnp.min(squared)), jnp.inf
                )

    return kernel(starts, centers, count, active)[: len(points)]


def _tpu_distance(points, positions, count, active, *, interpret=False):
    """Stream particle tiles, keeping one running minimum per query in VMEM.

    ``interpret`` executes the same kernel on CPU for numerical tests. Actual
    TPU compilation and performance must be checked on TPU hardware.
    """
    from jax.pallas import tpu as pltpu

    tile = 128
    capacity = pl.cdiv(len(positions), tile) * tile
    queries = pl.cdiv(len(points), tile) * tile
    centers = jnp.pad(positions, ((0, capacity - len(positions)), (0, 0)))
    starts = jnp.pad(points, ((0, queries - len(points)), (0, 0)))
    live = jnp.pad(active, (0, queries - len(points)))
    particle_tiles = capacity // tile

    def kernel(n, qx, qy, px, py, live, out, minimum):
        @pl.when(pl.program_id(1) == 0)
        def initialize():
            minimum[...] = jnp.full((tile,), jnp.inf, dtype=points.dtype)

        # Rows are particles, columns are queries; only this tile is expanded.
        dx = px[...][:, None] - qx[...][None, :]
        dy = py[...][:, None] - qy[...][None, :]
        occupied = pl.program_id(1) * tile + jnp.arange(tile) < n[()]
        # Broadcast float penalties: Mosaic cannot reshape this i1 mask.
        penalty = jnp.where(occupied, jnp.float32(0), jnp.float32(jnp.inf))
        squared = dx * dx + dy * dy + penalty[:, None]
        minimum[...] = jnp.minimum(minimum[...], jnp.min(squared, axis=0))

        @pl.when(pl.program_id(1) == particle_tiles - 1)
        def finish():
            out[...] = jnp.where(live[...] != 0, jnp.sqrt(minimum[...]), jnp.inf)

    query_spec = pl.BlockSpec((tile,), lambda q, p, n: (q,))
    particle_spec = pl.BlockSpec((tile,), lambda q, p, n: (p,))
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((queries,), points.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(queries // tile, particle_tiles),
            in_specs=(query_spec, query_spec, particle_spec, particle_spec, query_spec),
            out_specs=query_spec,
            scratch_shapes=(pltpu.VMEM((tile,), points.dtype),),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")
        ),
        interpret=interpret,
        name="tpu_cluster_distance",
    )(count, starts[:, 0], starts[:, 1], centers[:, 0], centers[:, 1], live)[
        : len(points)
    ]


def _reference_distance(points, positions, count, active):
    return jnp.where(active != 0, reference_distance(points, positions, count), jnp.inf)


def cluster_distance(points, positions, count, *, active=None):
    """Nearest occupied center distance; inactive queries return infinity."""
    if active is None:
        active = jnp.ones(len(points), dtype=jnp.int32)
    else:
        active = jnp.asarray(active, dtype=jnp.int32)
    if (
        points.shape[-1] != 2
        or points.dtype != jnp.float32
        or positions.dtype != jnp.float32
        or len(positions) < 128
        or not len(points)
    ):
        return _reference_distance(points, positions, count, active)
    return lax.platform_dependent(
        points,
        positions,
        count,
        active,
        cuda=_cuda_distance,
        tpu=_tpu_distance,
        default=_reference_distance,
    )
