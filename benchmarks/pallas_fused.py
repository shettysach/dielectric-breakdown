"""Experimental radial distance+classification fusion; production is untouched."""
import hashlib
import json
from pathlib import Path
import time
import types

import jax
import jax.numpy as jnp
from jax import lax, pallas as pl
from jax.pallas import mosaic_gpu as mgpu
import numpy as np

from dielectric_breakdown import off_lattice as dbm

OUT = Path(__file__).parent / "results/pallas-fused"
DATA = Path(__file__).parent / "results/scaling-2026-12-01"


def classify(points, positions, count, status, particle_radius, outer_radius, epsilon):
    capacity = max(128,pl.next_power_of_2(len(positions)))
    queries = (len(points)+3)//4*4
    p = jnp.pad(positions.T,((0,0),(0,capacity-len(positions))))
    q = jnp.pad(points,((0,queries-len(points)),(0,0)))
    s = jnp.pad(status,(0,queries-len(points)),constant_values=0)

    @mgpu.kernel(out_type=(jax.ShapeDtypeStruct((queries,),jnp.int32),
                           jax.ShapeDtypeStruct((queries,),jnp.float32)),
                 grid=(queries//4,),grid_names=("group",))
    def kernel(q,p,n,s,out,radius):
        group = lax.axis_index("group")
        for offset in range(4):
            index = group*4+offset
            out[index] = s[index]
            radius[index] = 0.

        @pl.when(sum((s[group*4+i]<0).astype(jnp.int32) for i in range(4))>0)
        def search():
            x,y = p[0,:],p[1,:]
            occupied = jnp.arange(capacity)<n[()]
            for offset in range(4):
                index = group*4+offset
                qx,qy = q[index,0],q[index,1]
                dx,dy = x-qx,y-qy
                inner = jnp.sqrt(jnp.min(jnp.where(occupied,dx*dx+dy*dy,jnp.inf)))-particle_radius
                outer = outer_radius-jnp.sqrt(qx*qx+qy*qy)
                result = jnp.where((s[index]<0)&(inner<=epsilon),0,s[index])
                result = jnp.where((result<0)&(outer<=epsilon),1,result)
                out[index] = result
                radius[index] = jnp.maximum(jnp.minimum(inner,outer),0.)
    result, radius = kernel(q,p,count,s)
    return result[:len(points)],radius[:len(points)]


# Trace a prototype estimator with only its classifier replaced.
source = Path(dbm.__file__).read_text()
start = source.index("    def classify(points, status):")
end = source.index("    status, radius = classify(starts",start)
prototype = types.ModuleType("fused_probe")
prototype.__package__ = "dielectric_breakdown"
prototype.fused_classify = classify
exec(source[:start]+"    def classify(points, status):\n        return fused_classify(points, positions, count, status, particle_radius, outer_radius, epsilon)\n\n"+source[end:],prototype.__dict__)


def compile_case(name,p,q,*,walkers=128,epsilon=.01,hops=512):
    estimate = dbm.estimate_potential if name=="before" else prototype.estimate_potential
    return jax.jit(lambda p,q,k:estimate(p,jnp.int32(len(p)),q,k,
        outer_radius=320.,walkers=walkers,epsilon=epsilon,max_hops=hops,
        distance_backend="pallas")).lower(p,q,jax.random.key(0)).compile()


def solve(f,p,q,seed):
    key = jax.block_until_ready(jax.random.key(seed))
    t = time.perf_counter()
    answer = jax.block_until_ready(f(p,q,key))
    elapsed = time.perf_counter()-t
    return dict(seconds=elapsed,potential=np.asarray(answer.potential).tolist(),
                unresolved=np.asarray(answer.unresolved).tolist(),hops=int(answer.hops))


if __name__ == "__main__":
    assert jax.devices()[0].platform=="gpu"
    (OUT/"source-sha256.txt").write_text(hashlib.sha256(source.encode()).hexdigest()+"\n")
    rng = np.random.default_rng(20261203)
    for count in (256,512,1024,2048,4096):
        data = np.load(DATA/f"cluster-{count}.npz")
        p = jax.block_until_ready(jnp.array(data["positions"]))
        cases, batches = {}, []
        for b,queries in enumerate(data["queries"]):
            q = jax.block_until_ready(jnp.array(queries))
            row = {}
            for name in ("before","fused"):
                f = compile_case(name,p,q)
                for seed in range(5):
                    jax.block_until_ready(f(p,q,jax.random.key(seed)))
                cases[b,name] = f,q
                row[name] = []
            batches.append(row)
        keys = list(cases)
        for repeat in range(30):
            for i in rng.permutation(len(keys)):
                b,name = keys[i]
                f,q = cases[b,name]
                batches[b][name].append(solve(f,p,q,30000+b*100000+repeat))
        medians = {name:float(np.median([r["seconds"] for b in batches for r in b[name]])*1000)
                   for name in ("before","fused")}
        max_delta = max(float(np.max(np.abs(np.array(a["potential"])-b["potential"])))
            for row in batches for a,b in zip(row["before"],row["fused"]))
        max_unfinished = max(max(r["unresolved"]) for b in batches for name in b for r in b[name])
        record = dict(median_ms=medians,max_voltage_delta=max_delta,
                       max_unfinished=max_unfinished,batches=batches)
        (OUT/f"timing-{count}.json").write_text(json.dumps(record,indent=2)+"\n")
        print(count,medians,"voltage delta",max_delta,"unfinished",max_unfinished,flush=True)
        cases.clear()
        refs = []
        for b,queries in enumerate(data["queries"]):
            q = jax.block_until_ready(jnp.array(queries))
            row = {}
            for name in ("before","fused"):
                f = compile_case(name,p,q,walkers=8192,epsilon=.002,hops=2048)
                row[name] = [solve(f,p,q,2000000+b*100000+i) for i in (1,2)]
            refs.append(row)
        (OUT/f"references-{count}.json").write_text(json.dumps(refs,indent=2)+"\n")
        print("REFERENCES",count,flush=True)
