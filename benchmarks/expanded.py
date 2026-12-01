"""Expanded benchmark driver with persistent progress and resumable artifacts."""
import hashlib
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from dielectric_breakdown import off_lattice as dbm
from run import JaxCase, WosxCase, diagnostic_root

OUT = Path(__file__).parent / 'results/expanded'
SIZES = (256,512,1024,2048,4096,8192,16384)
SEEDS = (7,17,27)
NAMES = ('wosx','jax','pallas')
ROOT = Path('/tmp/dielectric-wosx')
started = time.time()


def save(path, data):
    path = OUT / path
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)


def progress(stage, **details):
    data = dict(stage=stage,elapsed_seconds=time.time()-started,**details)
    save('status.json',data)
    print(json.dumps(data),flush=True)


def grow(radius,seed):
    state = dbm.initialize(16384,seed=seed)
    begin = time.time()
    for count in SIZES:
        while int(state.count)<count and bool(state.active):
            state,history = jax.block_until_ready(dbm.simulate(state,
                steps=min(256,count-int(state.count)),eta=.65,outer_radius=float(radius),
                candidates=32,walkers=128,max_hops=512,max_proposals=256))
            progress('growth-pilot',radius=radius,seed=seed,count=int(state.count),target=count)
            np.savez(OUT/f'checkpoint-{radius}-{seed}.npz',positions=np.asarray(state.positions),
                     parents=np.asarray(state.parents),count=int(state.count),key=jax.random.key_data(state.key),active=bool(state.active))
            if time.time()-begin>900:
                save(f'growth-limit-{radius}-{seed}.json',dict(count=int(state.count),reason='15 minute pilot limit'))
                return False
        if int(state.count)!=count:
            save(f'growth-limit-{radius}-{seed}.json',dict(count=int(state.count),reason='electrode or proposal stop'))
            return False
        np.savez(OUT/f'{radius}-{seed}-{count}.npz',positions=np.asarray(state.positions)[:count],parents=np.asarray(state.parents)[:count])
    return True


def queries(p,radius,seed,count):
    path = OUT/f'queries-{radius}-{seed}-{count}.npz'
    if path.exists(): return np.load(path)['queries']
    rng = np.random.default_rng(seed+count)
    result=[]
    for _ in range(5000000):
        parent=rng.integers(len(p));angle=rng.uniform(0,2*np.pi)
        q=(p[parent]+2*np.array([np.cos(angle),np.sin(angle)])).astype(np.float32)
        if np.linalg.norm(q)+1<radius and np.min(np.linalg.norm(p-q,axis=1))>=2*(1-1e-5):
            result.append(q)
            if len(result)==1536: break
    if len(result)!=1536: raise RuntimeError('Cannot generate valid queries')
    result=np.array(result).reshape(3,512,2)
    np.savez(path,queries=result)
    return result


def run_case(radius,seed,count,kind,value,walks=128,nq=32,capacity=1,hops=512,epsilon=.01,
             reference_dir=None,warmup_seconds=0.):
    tag=f'{seed}-{count}-{kind}-{value}'
    if (OUT/f'{tag}.json').exists(): return
    progress('case',case=tag)
    p=np.load(OUT/f'{radius}-{seed}-{count}.npz')['positions']
    qs=queries(p,radius,seed,count)[:,:nq]
    data=dict(seed=seed,count=count,radius=radius,kind=kind,value=value,walks=walks,
              queries=nq,capacity=count*capacity,hops=hops,epsilon=epsilon,batches=[])
    rng=np.random.default_rng(seed+count+nq+walks+hops)
    for b,q in enumerate(qs):
        cases={};row={}
        for name in NAMES:
            if name=='wosx':
                case=WosxCase(ROOT,p,q,outer=float(radius),epsilon=epsilon,hops=hops)
            else:
                positions=np.pad(p,((0,count*(capacity-1)),(0,0)))
                case=JaxCase(positions,q,outer=float(radius),epsilon=epsilon,hops=hops,walks=walks,distance_backend='pallas' if name=='pallas' else 'jax')
                # Preserve the actual count when capacity exceeds occupancy.
                case.count=jnp.int32(count)
                if capacity!=1:
                    case.f=jax.jit(lambda x,q,k,backend=name:dbm.estimate_potential(x,jnp.int32(count),q,k,
                        outer_radius=float(radius),epsilon=epsilon,max_hops=hops,walkers=walks,
                        distance_backend='pallas' if backend=='pallas' else 'jax')).lower(case.p,case.q,jax.random.key(0)).compile()
                case.index=b*100000
            cases[name]=case
            for _ in range(5): case.run(walks)
            row[name]=dict(setup=case.info,runs=[])
        warmup_start=time.monotonic()
        while time.monotonic()-warmup_start<warmup_seconds:
            for name in NAMES: cases[name].run(walks)
        # Keep the scored random seeds independent of the warmup duration.
        for name in ('jax','pallas'): cases[name].index=b*100000+5
        orders=[]
        row['timing_start_unix']=time.time()
        for repeat in range(30):
            order=rng.permutation(NAMES).tolist();orders.append(order)
            for name in order: row[name]['runs'].append(cases[name].run(walks))
        row['order']=orders
        row['timing_end_unix']=time.time()
        data['batches'].append(row)
        cases.clear()
        if kind in ('particles','walks'):
            if reference_dir is not None:
                previous=json.loads((Path(reference_dir)/f'{tag}.json').read_text())
                row['reference']=previous['batches'][b]['reference']
            else:
                ref=JaxCase(p,q,outer=float(radius),epsilon=.002,hops=2048,walks=8192)
                ref.index=1000000+b*100000
                row['reference']=[ref.run(8192) for _ in range(2)]
                del ref
    # Diagnose WoSX truncation independently at this configuration.
    diag=WosxCase(diagnostic_root(ROOT),p,qs[0],outer=float(radius),epsilon=epsilon,hops=hops)
    data['wosx_unfinished']=[diag.run(walks) for _ in range(2)]
    maximum=max(max(r['potential']) for r in data['wosx_unfinished'])
    maximum=max(maximum,max(max(r['unresolved']) for row in data['batches'] for name in ('jax','pallas') for r in row[name]['runs']))
    if maximum>=.001 and hops<8192:
        del diag
        progress('extend-hops',case=tag,old=hops,new=hops*2)
        return run_case(radius,seed,count,kind,value,walks,nq,capacity,hops*2,epsilon,
                        reference_dir,warmup_seconds)
    data['max_unfinished']=maximum
    save(f'{tag}.json',data)
    del diag,case
    jax.clear_caches()


def main():
    OUT.mkdir(exist_ok=True)
    assert jax.devices()[0].platform=='gpu'
    if not (OUT/'metadata.json').exists():
        save('metadata.json',dict(started=time.ctime(),gpu=str(jax.devices()),xla_flags=os.environ.get('XLA_FLAGS'),
        versions={n:metadata.version(n) for n in ('jax','jaxlib','wosx','numpy','shapely','nvidia-cuda-nvrtc')},
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('src').rglob('*.py')}))
    selected=json.loads((OUT/'domain.json').read_text())['radius'] if (OUT/'domain.json').exists() else None
    if selected is None:
        for radius in (320,640,1280):
            success=True
            for seed in SEEDS:
                if not grow(radius,seed): success=False
            if success: selected=radius;break
    if selected is None: raise RuntimeError('No pilot domain reached all requested counts')
    save('domain.json',dict(radius=selected,seeds=SEEDS,sizes=SIZES,growth_max_proposals=256))
    for seed in SEEDS:
        for count in SIZES: isolated_case(selected,seed,count,'particles',count)
    sweeps=[('queries',(8,32,128,512),'nq'),('walks',(32,128,512,2048),'walks'),
            ('capacity',(1,2,4),'capacity'),('hops',(128,512,2048),'hops'),
            ('epsilon',(.01,.002,.001),'epsilon')]
    for kind,values,param in sweeps:
        for seed in SEEDS:
            for value in values if seed==7 else (values[0],values[-1]):
                isolated_case(selected,seed,4096,kind,value,**{param:value})
    for seed in SEEDS:
        for count in (1024,4096):
            for backend in ('jax','pallas'):
                progress('full-growth',seed=seed,count=count,backend=backend)
                state=dbm.initialize(count,seed=seed)
                f=jax.jit(lambda s:dbm.simulate.__wrapped__(s,steps=count-1,eta=.65,outer_radius=float(selected),
                    candidates=32,walkers=128,max_hops=512,max_proposals=256,distance_backend=backend))
                start=time.perf_counter();compiled=f.lower(state).compile();compile_seconds=time.perf_counter()-start
                jax.block_until_ready(compiled(state));runs=[]
                for _ in range(3):
                    start=time.perf_counter();final,history=jax.block_until_ready(compiled(state));runs.append(time.perf_counter()-start)
                save(f'full-growth-{seed}-{count}-{backend}.json',dict(seconds=runs,compile_seconds=compile_seconds,count=int(final.count),target=count))
                jax.clear_caches()
    progress('complete')


def isolated_case(radius,seed,count,kind,value,**settings):
    tag=f'{seed}-{count}-{kind}-{value}'
    if (OUT/f'{tag}.json').exists(): return
    progress('launch-case',case=tag)
    subprocess.run([sys.executable,__file__,'--worker',
        json.dumps(dict(radius=radius,seed=seed,count=count,kind=kind,value=value,**settings))],check=True)


if __name__=='__main__':
    try:
        if len(sys.argv)>1 and sys.argv[1]=='--worker':
            run_case(**json.loads(sys.argv[2]))
        else:
            main()
    except BaseException as error:
        progress('failed',error=repr(error))
        raise
