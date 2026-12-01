"""Shared JAX and WoSX adapters for the scaling benchmark."""
import ctypes
from pathlib import Path
import shutil
import time

import jax
import jax.numpy as jnp
import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
import wosx

from dielectric_breakdown import off_lattice as dbm

import importlib.metadata
import os

def prepare_cuda():
    cuda = Path(importlib.metadata.distribution("nvidia-cuda-runtime").locate_file("nvidia/cu13"))
    nvrtc = Path(importlib.metadata.distribution("nvidia-cuda-nvrtc").locate_file("nvidia/cu13"))
    toolkit = Path(__file__).resolve().parent / "results/cuda-toolkit"
    (toolkit / "lib").mkdir(parents=True, exist_ok=True)
    include = toolkit / "include"
    if include.is_symlink():
        include.unlink()
    include.symlink_to(cuda / "include", target_is_directory=True)
    for previous in (toolkit / "lib").glob("libnvrtc*"):
        previous.unlink()
    for lib in (nvrtc / "lib").glob("libnvrtc*.so*"):
        (toolkit / "lib" / lib.name).symlink_to(lib)
    (toolkit / "lib/libnvrtc.so").symlink_to(nvrtc / "lib/libnvrtc.so.13")
    os.environ["CUDA_PATH"] = str(toolkit)
    return toolkit


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
prepare_cuda()
CUDA = ctypes.CDLL("libcuda.so.1")
assert CUDA.cuInit(0) == 0


def sync():
    assert CUDA.cuCtxSynchronize() == 0


def boundary(positions, segments=64, outer_segments=2048, outer=320.):
    """Union inscribed disks with shared vertices at all near-tangent contacts.

    Accepted growth overlaps are at most 2e-5. Snap near-contact vertices to
    their shared midpoint; this perturbation is far below the shell tolerance.
    Add true intersection vertices for larger overlaps. Boolean union removes
    internal edges, and subtraction gives consistently oriented domain loops.
    """
    p = positions.astype(np.float64)
    extra = [[] for _ in p]
    contacts = 0
    for i in range(len(p)):
        for j in np.flatnonzero(np.linalg.norm(p[i+1:]-p[i], axis=1) <= 2.00002)+i+1:
            delta = p[j]-p[i]
            d = np.linalg.norm(delta)
            mid = (p[i]+p[j])/2
            if d >= 1.99998:
                shared = [mid]
            else:
                offset = np.sqrt(1-d*d/4)*np.array([-delta[1], delta[0]])/d
                shared = [mid+offset, mid-offset]
            extra[i].extend(shared)
            extra[j].extend(shared)
            contacts += 1
    angle = np.arange(segments)*2*np.pi/segments
    unit = np.column_stack((np.cos(angle), np.sin(angle)))
    disks = []
    for center, added in zip(p, extra):
        pts = np.concatenate((center+unit, np.asarray(added).reshape(-1, 2)))
        theta = np.arctan2(*(pts-center)[:, ::-1].T)
        disks.append(Polygon(pts[np.argsort(theta)]))
    union = shapely.union_all(disks)
    a = np.arange(outer_segments)*2*np.pi/outer_segments
    electrode = Polygon(outer*np.column_stack((np.cos(a), np.sin(a))))
    domain = electrode.difference(union)
    assert domain.is_valid
    polygons = [domain] if domain.geom_type == "Polygon" else list(domain.geoms)
    vertices, edges = [], []
    for poly in polygons:
        poly = orient(poly, sign=1.)
        for ring in (poly.exterior, *poly.interiors):
            pts = np.asarray(ring.coords)[:-1]
            offset = len(vertices)
            vertices.extend(pts)
            edges.extend((offset+i, offset+(i+1) % len(pts)) for i in range(len(pts)))
    return (np.asarray(vertices, dtype=np.float32), np.asarray(edges, dtype=np.int32),
            domain, dict(segments=len(edges), contact_pairs=contacts,
                         disk_segments=segments, outer_segments=outer_segments))


class PDE(wosx.Core.GPUPDE):
    def __init__(self, split):
        super().__init__()
        self.split = split

    def allocate(self, context):
        pass

    def set_resources(self, cursor, print_logs):
        cursor["mSplitRadius"].set_data_float(self.split)

    def get_reflection_type(self):
        return "BenchmarkPDE"

    def get_type(self):
        return wosx.Core.GPUPDEType.Poisson


class WosxCase:
    def __init__(self, root, positions, queries, *, outer=320., segments=64,
                 outer_segments=2048, epsilon=.01, hops=512):
        t = time.perf_counter()
        vertices, edges, domain, self.info = boundary(positions, segments, outer_segments, outer)
        self.info["polygon_construction_s"] = time.perf_counter()-t
        assert all(domain.contains(Point(q)) for q in queries)
        assert not domain.contains(Point(positions[0]))
        assert not domain.contains(Point(outer+1, 0))
        t = time.perf_counter()
        self.handler = wosx.Utils.GPUFcpwDirichletBoundaryHandler(
            wosx.FloatNList(vertices, dim=2), wosx.IntNList(edges, dim=2), dim=2)
        self.empty = wosx.Core.GPUEmptyReflectingBoundaryHandler()
        self.geo = wosx.Core.GPUGeometricQueries(self.handler, self.empty,
            np.array([-outer, -outer], np.float32), np.array([outer, outer], np.float32),
            True, dim=2)
        self.pde = PDE((np.linalg.norm(positions, axis=1).max()+1+outer)/2)
        self.task = wosx.GPUTaskHandle(str(root), str(HERE), "cuda", dim=2, channels=1)
        self.task.set_geometric_queries(self.geo)
        self.task.set_pde(self.pde)
        self.task.init()
        self.info["task_bvh_compile_transfer_s"] = time.perf_counter()-t
        t = time.perf_counter()
        distance = wosx.Utils.GPUDistanceQueries(self.task, dim=2, channels=1)
        a, b = wosx.FloatList(), wosx.FloatList()
        probes = np.concatenate((queries, positions[:1], [[outer+1, 0]])).astype(np.float32)
        distance.compute_dist_to_boundary(probes, a, b)
        signed = np.array(a)
        assert np.all(signed[:len(queries)] < 0), signed
        assert np.all(signed[len(queries):] > 0), signed
        self.info["signed_distance_probes"] = signed.tolist()
        self.samples = wosx.Solvers.GPUSamplePointList(dim=2)
        for q, dist in zip(queries, signed):
            pt = wosx.Solvers.GPUSamplePoint(dim=2)
            pt.pt = wosx.GPUFloat2(float(q[0]), float(q[1]))
            pt.type = wosx.Solvers.SampleType.InDomain
            pt.estimation_quantity = wosx.Solvers.EstimationQuantity.Solution
            pt.dist_to_absorbing_boundary = abs(float(dist))
            pt.dist_to_reflecting_boundary = float("inf")
            self.samples.append(pt)
        self.settings = wosx.Solvers.GPUWalkSettings()
        for k, v in dict(epsilon_shell_for_absorbing_boundary=epsilon,
            epsilon_shell_for_reflecting_boundary=0., silhouette_precision=0.,
            russian_roulette_threshold=0., max_walk_length=hops,
            steps_before_using_maximal_spheres=0, solve_double_sided=0,
            use_gradient_control_variates=0, use_gradient_antithetic_variates=0,
            ignore_absorbing_boundary_contribution=0,
            ignore_reflecting_boundary_contribution=1, ignore_source_contribution=1).items():
            setattr(self.settings, k, v)
        self.solver = wosx.Solvers.GPUWalkOnSpheresSolver(
            self.task, self.settings, 131072, True, False, dim=2, channels=1)
        self.info["solver_compile_validation_s"] = time.perf_counter()-t
        assert self.solver.using_persistent_threads()

    def run(self, walks):
        # Re-population resets accumulators and seeds new RNGs from the clock.
        # Uploads, RNG initialization and reset are outside solve timing.
        t = time.perf_counter()
        self.solver.populate_sample_points(self.samples, 1, False)
        sync()
        reset_s = time.perf_counter()-t
        t = time.perf_counter()
        self.solver.solve(walks)  # Slang-RHI runShader waits on its host queue.
        sync()
        latency = time.perf_counter()-t
        stats = wosx.Solvers.GPUSampleStatisticsList(dim=2, channels=1)
        self.solver.get_sample_statistics(stats)
        return dict(seconds=latency, reset_seed_upload_s=reset_s,
            potential=[s.get_estimated_solution() for s in stats],
            estimate_counts=[s.get_solution_estimate_count() for s in stats],
            mean_hops=[s.get_mean_walk_length() for s in stats])


class JaxCase:
    def __init__(self, positions, queries, *, outer=320., epsilon=.01, hops=512, walks=128,
                 distance_backend="jax"):
        t = time.perf_counter()
        self.p, self.q = jax.block_until_ready((jnp.array(positions), jnp.array(queries)))
        self.count = jnp.int32(len(positions))
        self.f = jax.jit(lambda p, q, key: dbm.estimate_potential(
            p, self.count, q, key, outer_radius=outer, epsilon=epsilon,
            max_hops=hops, walkers=walks, distance_backend=distance_backend))
        self.f = self.f.lower(self.p, self.q, jax.random.key(0)).compile()
        self.info = dict(transfer_compile_s=time.perf_counter()-t)
        self.index = 0

    def run(self, walks=None):
        self.index += 1
        key = jax.block_until_ready(jax.random.key(17000+self.index))
        sync()
        t = time.perf_counter()
        estimate = jax.block_until_ready(self.f(self.p, self.q, key))
        latency = time.perf_counter()-t
        return dict(seconds=latency, potential=np.asarray(estimate.potential).tolist(),
                    unresolved=np.asarray(estimate.unresolved).tolist(), hops=int(estimate.hops))


def diagnostic_root(root):
    target = Path("/tmp/dielectric-wosx-diagnostic")
    if not target.exists():
        shutil.copytree(root / "include", target / "include")
        (target / "deps").mkdir()
        (target / "deps/fcpw").symlink_to(root / "deps/fcpw", target_is_directory=True)
    shader_path = Path("include/wosx/gpu/point-estimation/walk-on-spheres.slang")
    original = (root / shader_path).read_text()
    old = "T terminalContribution = getTerminalContribution(code, state);"
    assert original.count(old) == 2
    (target / shader_path).write_text(original.replace(old,
        "T terminalContribution = T(code == WalkCompletionCode::ExceededMaxWalkLength ? 1.0 : 0.0);", 1))
    return target
