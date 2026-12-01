"""Isolated presentation rerun with device telemetry and host-memory safeguards."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

BASE=Path(__file__).resolve().parent
OUT=BASE/'results/presentation-rerun'
OUT.mkdir(exist_ok=True)


def save(name,data):
    target=OUT/name
    temp=target.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2)+'\n')
    temp.replace(target)


def growth(settings):
    import jax
    from dielectric_breakdown import off_lattice as dbm
    seed,count,backend=settings['seed'],settings['count'],settings['backend']
    state=dbm.initialize(count,seed=seed)
    options=dict(steps=count-1,eta=.65,outer_radius=320.,candidates=32,walkers=128,
                 max_hops=512,max_proposals=256,distance_backend=backend)
    start=time.perf_counter()
    f=jax.jit(lambda s:dbm.simulate.__wrapped__(s,**options)).lower(state).compile()
    compile_seconds=time.perf_counter()-start
    start=time.monotonic()
    while time.monotonic()-start<2:jax.block_until_ready(f(state))
    runs=[]
    for _ in range(5):
        start=time.perf_counter()
        final,history=jax.block_until_ready(f(state))
        runs.append(time.perf_counter()-start)
    save(settings['tag']+'.json',dict(seed=seed,count=int(final.count),target=count,
         backend=backend,seconds=runs,compile_seconds=compile_seconds,
         particles_added=int(history.added.sum())))


class Utilization(ctypes.Structure):
    _fields_=[('gpu',ctypes.c_uint),('memory',ctypes.c_uint)]
class Memory(ctypes.Structure):
    _fields_=[('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]


class Telemetry:
    def __init__(self):
        self.lib=ctypes.CDLL('libnvidia-ml.so.1')
        self.handle=ctypes.c_void_p()
        assert self.lib.nvmlInit_v2()==0
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(self.handle))==0
    def sample(self,pid):
        gpu={}
        for name,fn,args in (
            ('temperature_c','nvmlDeviceGetTemperature',(0,)),
            ('sm_clock_mhz','nvmlDeviceGetClockInfo',(1,)),
            ('memory_clock_mhz','nvmlDeviceGetClockInfo',(2,))):
            value=ctypes.c_uint()
            if getattr(self.lib,fn)(self.handle,*args,ctypes.byref(value))==0:gpu[name]=value.value
        util=Utilization();mem=Memory()
        assert self.lib.nvmlDeviceGetUtilizationRates(self.handle,ctypes.byref(util))==0
        assert self.lib.nvmlDeviceGetMemoryInfo(self.handle,ctypes.byref(mem))==0
        gpu.update(utilization_percent=util.gpu,device_memory_used_bytes=mem.used)
        available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
        try:
            rss=int(next(line.split()[1] for line in Path(f'/proc/{pid}/status').read_text().splitlines() if line.startswith('VmRSS:')))*1024
        except (FileNotFoundError,StopIteration):rss=0
        return dict(time=time.time(),rss_bytes=rss,host_available_bytes=available,**gpu)


def pack_results():
    archive=OUT/'raw.zip'
    pending=archive.with_suffix('.tmp')
    public={'summary.json','metadata.json','status.json','report.txt'}
    raw=[p for p in OUT.iterdir() if p.is_file() and p.name not in public
         and p.suffix in ('.npz','.json','.jsonl','.log')]
    with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for p in sorted(raw):bundle.write(p,p.name)
    pending.replace(archive)
    for p in raw:p.unlink()


def main():
    archive=OUT/'raw.zip'
    if archive.exists():
        with zipfile.ZipFile(archive) as bundle:
            for name in bundle.namelist():
                if Path(name).name!=name:raise ValueError('Unexpected archive path')
            bundle.extractall(OUT)
    telemetry=Telemetry()
    save('metadata.json',dict(started=time.ctime(),sample_period_seconds=.25,
        rss_stop_gib=16,minimum_host_available_gib=4,worker_isolation=True,
        warmup_seconds_per_batch=2,reference_source='8192-walk exact-disk JAX estimates; stored in each case',
        gpu_memory_scope='whole device, including desktop and other processes',
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       list(Path('src').rglob('*.py'))+[Path(__file__),BASE/'cases.py']}))
    jobs=[]
    for seed in (7,17,27):
        for count in (256,512,1024,2048,4096,8192,16384):
            jobs.append(dict(tag=f'{seed}-{count}-particles-{count}',radius=320,seed=seed,count=count,kind='particles',value=count))
        for walks in ((32,512,2048) if seed==7 else (32,2048)):
            jobs.append(dict(tag=f'{seed}-4096-walks-{walks}',radius=320,seed=seed,count=4096,kind='walks',value=walks,walks=walks))
    for seed in (7,17,27):
        for count in (1024,4096):
            for backend in ('jax','pallas'):
                jobs.append(dict(tag=f'full-growth-{seed}-{count}-{backend}',seed=seed,count=count,backend=backend))
    failures=[]
    for i,job in enumerate(jobs):
        tag=job['tag']
        if (OUT/(tag+'.json')).exists():continue
        save('status.json',dict(stage='running',case=tag,index=i+1,total=len(jobs),failures=failures))
        print(f'{i+1}/{len(jobs)} {tag}',flush=True)
        with (OUT/(tag+'.log')).open('a') as log, (OUT/(tag+'-telemetry.jsonl')).open('a') as samples:
            before=telemetry.sample(os.getpid());samples.write(json.dumps(dict(phase='before',**before))+'\n')
            process=subprocess.Popen([sys.executable,__file__,'--worker',json.dumps(job)],stdout=log,stderr=subprocess.STDOUT)
            reason=None
            while process.poll() is None:
                sample=telemetry.sample(process.pid)
                samples.write(json.dumps(sample)+'\n');samples.flush()
                if sample['rss_bytes']>16*1024**3 or sample['host_available_bytes']<4*1024**3:
                    reason='host-memory safety threshold'
                    process.terminate()
                    try:process.wait(timeout=5)
                    except subprocess.TimeoutExpired:process.kill();process.wait()
                    break
                time.sleep(.25)
            samples.write(json.dumps(dict(phase='after',**telemetry.sample(os.getpid())))+'\n')
        if process.returncode or reason:
            failures.append(dict(case=tag,returncode=process.returncode,reason=reason))
            save('failures.json',failures)
    save('status.json',dict(stage='measurements-complete',total=len(jobs),failures=failures))
    if failures:raise RuntimeError(f'{len(failures)} cases failed; see failures.json')
    subprocess.run([sys.executable,str(BASE/'analyze.py')],check=True)
    save('status.json',dict(stage='complete',total=len(jobs),failures=[]))
    pack_results()


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        settings=json.loads(sys.argv[2])
        if settings['tag'].startswith('full-growth'):growth(settings)
        else:
            import cases
            cases.OUT=OUT
            settings.pop('tag')
            cases.run_case(**settings,warmup_seconds=2.)
    else:main()
