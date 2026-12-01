"""Frozen-cluster CUDA solver benchmark. See README.md for uv invocation."""
import argparse
import ctypes
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
import wosx

from dielectric_breakdown import off_lattice as dbm
from cuda_toolkit import prepare_cuda

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
prepare_cuda()
CUDA = ctypes.CDLL("libcuda.so.1")
assert CUDA.cuInit(0) == 0


def sync():
    assert CUDA.cuCtxSynchronize() == 0


def save(name, data):
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")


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


def summarize(runs):
    x = np.array([r["seconds"] for r in runs])
    return dict(median_ms=float(np.median(x)*1000),
                q25_ms=float(np.quantile(x, .25)*1000),
                q75_ms=float(np.quantile(x, .75)*1000))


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
    (OUT / "unfinished-diagnostic.patch").write_text(
        "Replace in point-estimation/walk-on-spheres.slang, estimateSolution only:\n-"+old+
        "\n+T terminalContribution = T(code == WalkCompletionCode::ExceededMaxWalkLength ? 1.0 : 0.0);\n")
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wosx-root", type=Path, default=Path("/tmp/dielectric-wosx"))
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    root = args.wosx_root.resolve()
    assert jax.devices()[0].platform == "gpu", jax.devices()
    if args.diagnostic:
        root = diagnostic_root(root)
    prefix = "diagnostic-" if args.diagnostic else ""
    started = time.perf_counter()
    meta = dict(date=time.strftime("%Y-%m-%dT%H:%M:%S%z"), python=platform.python_version(),
        packages={name: importlib.metadata.version(name) for name in
                  ("jax", "jaxlib", "numpy", "shapely", "wosx")},
        jax_devices=str(jax.devices()),
        wosx_commit=subprocess.check_output(["git", "-C", str(args.wosx_root), "rev-parse", "HEAD"], text=True).strip(),
        project_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        gpu=subprocess.check_output(["nvidia-smi"], text=True),
        settings=dict(walks=128, max_hops=512, epsilon=.01, warmups=2, repeats=10,
            persistent_threads=True, resident_threads=131072, source=0, absorption=0,
            russian_roulette=0, gradient_control=False, gradient_antithetic=False,
            dtype="float32", cluster_voltage=0, electrode_voltage=1))
    save(prefix+"metadata", meta)
    # Boundary normalization and voltage scale check before cluster timings.
    p = np.zeros((1, 2), np.float32)
    q = np.array([[2, 0], [4, 0], [8, 0]], np.float32)
    analytic = dict(expected=(np.log([2,4,8])/np.log(16)).tolist())
    for name in (["wosx"] if args.diagnostic else ["jax", "wosx"]):
        case = (JaxCase(p, q, outer=16, walks=8192) if name == "jax" else
                WosxCase(root, p, q, outer=16))
        analytic[name] = dict(setup=case.info, run=case.run(8192))
        print("analytic", name, analytic[name]["run"], flush=True)
    save(prefix+"analytic", analytic)
    largest = max(int(path.stem.split("-")[1]) for path in OUT.glob("cluster-*.npz"))
    for count in dict.fromkeys((256, 1024, largest)):
        data = np.load(OUT / f"cluster-{count}.npz")
        p, q = data["positions"], data["queries"]
        results = dict(count=count, capacity=count)
        for name in (["wosx"] if args.diagnostic else ["jax", "wosx"]):
            case = JaxCase(p, q) if name == "jax" else WosxCase(root, p, q)
            warmups = [case.run(128) for _ in range(2)]
            runs = [case.run(128) for _ in range(10)]
            results[name] = dict(setup=case.info, warmups=warmups, runs=runs,
                                  **summarize(runs))
            save(prefix+f"timing-{count}", results)
            print("timing", count, name, summarize(runs), flush=True)
            if count == 1024:
                print("First medium solve s:", runs[0]["seconds"],
                      "reference workload is 64x walks and up to 4x hops", flush=True)
        del case
    # The reference workload is small enough on this GPU; stop if pilot expired.
    if time.perf_counter()-started > 2400:
        print("Accuracy allowance exhausted", flush=True)
        return
    data = np.load(OUT / "cluster-1024.npz")
    p, q = data["positions"], data["queries"]
    references = {}
    for name in (["wosx"] if args.diagnostic else ["jax", "wosx"]):
        case = (JaxCase(p, q, epsilon=.002, hops=2048, walks=8192) if name == "jax"
                else WosxCase(root, p, q, epsilon=.002, hops=2048))
        runs = [case.run(8192) for _ in range(2)]
        mean = np.mean([r["potential"] for r in runs], axis=0)
        references[name] = dict(setup=case.info, runs=runs, mean=mean.tolist())
        if not args.diagnostic:
            timed = json.loads((OUT / "timing-1024.json").read_text())[name]["runs"]
            error = np.array([r["potential"] for r in timed])-mean
            references[name].update(rmse=float(np.sqrt(np.mean(error**2))),
                mean_bias=float(np.mean(error)),
                zero_frequency=float(np.mean(np.array([r["potential"] for r in timed]) == 0)))
        save(prefix+"references", references)
        print("references", name, [r["seconds"] for r in runs], flush=True)
    # Tighter epsilon and doubled polygon resolution on the same medium snapshot.
    sensitivity = {}
    for name in (["wosx"] if args.diagnostic else ["jax", "wosx"]):
        case = (JaxCase(p, q, epsilon=.001, hops=2048, walks=8192) if name == "jax"
                else WosxCase(root, p, q, epsilon=.001, hops=2048))
        sensitivity[name+"_epsilon_001"] = dict(setup=case.info,
                                              runs=[case.run(8192) for _ in range(2)])
        save(prefix+"sensitivity", sensitivity)
    case = WosxCase(root, p, q, epsilon=.002, hops=2048, segments=128, outer_segments=4096)
    sensitivity["wosx_refined"] = dict(setup=case.info, runs=[case.run(8192) for _ in range(2)])
    save(prefix+"sensitivity", sensitivity)
    print("Finished in", time.perf_counter()-started, "seconds", flush=True)


if __name__ == "__main__":
    main()
