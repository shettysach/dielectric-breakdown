"""Generate the three presentation figures and audit the controlled rerun."""
import json
import zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).parent/'results/presentation-rerun'
NAMES=('wosx','jax','pallas');LABELS=('WoSX','JAX','JAX + Pallas')
SIZES=(256,512,1024,2048,4096,8192,16384);SEEDS=(7,17,27)
ARCHIVE=OUT/'raw.zip'
def read_text(name):
 path=OUT/name
 if path.exists():return path.read_text()
 with zipfile.ZipFile(ARCHIVE) as bundle:return bundle.read(name).decode()
def read(tag):return json.loads(read_text(tag+'.json'))
def values(d,name):return np.array([[r['seconds'] for r in b[name]['runs']] for b in d['batches']])*1000
def particle(s,n):return read(f'{s}-{n}-particles-{n}')
def walk(s,w):return particle(s,4096) if w==128 else read(f'{s}-4096-walks-{w}')
summary={};lines=['Controlled rerun for presentation figures','','28 timing configurations and 12 full-growth measurements in fresh processes.','Five initial warmups plus two seconds of continuous GPU warmup per query batch.','Three query batches and 30 randomized solver rounds per batch.','RSS stop threshold 16 GiB, minimum host available memory 4 GiB.','The service has a 20 GiB hard memory cap and swap disabled.','Inputs and independent exact-disk accuracy references are reused from the prior run.','','Median latency in milliseconds [Q25,Q75], pooled over seeds 7/17/27','Particles | WoSX | JAX | Pallas']
fig,ax=plt.subplots(figsize=(8,4.8))
for k,label in zip(NAMES,LABELS):
 med=[];lo=[];hi=[]
 for n in SIZES:
  x=np.array([values(particle(s,n),k) for s in SEEDS]);m=float(np.median(x));a,b=np.quantile(x,[.25,.75]);med.append(m);lo.append(a);hi.append(b);summary.setdefault(str(n),{})[k]=dict(median_ms=m,q25_ms=float(a),q75_ms=float(b))
 ax.plot(SIZES,med,'o-',label=label);ax.fill_between(SIZES,lo,hi,alpha=.12)
ax.set(xscale='log',yscale='log',xlabel='Active particles',ylabel='Median solve latency (ms)',title='Particle scaling · RTX 5090 · 32 queries × 128 walks')
ax.set_xticks(SIZES,[f'{n:,}' for n in SIZES],rotation=25);ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'particle-scaling.png',dpi=200);plt.close(fig)
for n in SIZES:
 lines.append(str(n)+' | '+' | '.join(f"{summary[str(n)][k]['median_ms']:.3f} [{summary[str(n)][k]['q25_ms']:.3f},{summary[str(n)][k]['q75_ms']:.3f}]" for k in NAMES))
lines+=['','Latency–accuracy sweep at 4096 particles, seed 7','Walks | Backend | Median ms | RMSE | Bias | Zero frequency']
fig,ax=plt.subplots(figsize=(8,4.8));accuracy={}
for k,label in zip(NAMES,LABELS):
 xs=[];ys=[]
 for w in (32,128,512,2048):
  d=walk(7,w);v=np.array([[r['potential'] for r in b[k]['runs']] for b in d['batches']]);ref=np.array([np.mean([r['potential'] for r in b['reference']],axis=0) for b in d['batches']]);err=v-ref[:,None,:];rmse=float(np.sqrt(np.mean(err**2)));lat=float(np.median(values(d,k)));xs.append(lat);ys.append(rmse)
  accuracy[f'{w}-{k}']=dict(rmse=rmse,bias=float(err.mean()),zero_frequency=float((v==0).mean()),median_ms=lat)
  lines.append(f'{w} | {label} | {lat:.3f} | {rmse:.6f} | {err.mean():+.6f} | {(v==0).mean():.3f}')
  if w!=32 or k=='wosx':ax.annotate(str(w),(lat,rmse),xytext={'wosx':(-20,10),'jax':(8,8),'pallas':(8,-16)}[k],textcoords='offset points',fontsize=8)
 ax.plot(xs,ys,'o-',label=label)
ax.set(xscale='log',yscale='log',xlabel='Median solve latency (ms)',ylabel='Voltage RMSE',title='Latency versus accuracy · 4,096 particles · seed 7')
ax.margins(.15);ax.grid(which='both',alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'latency-accuracy.png',dpi=200);plt.close(fig)
lines+=['','Full growth median seconds over seeds (minimum–maximum seed median)','Target | JAX | Pallas']
fig,ax=plt.subplots(figsize=(7,4.6));pos=np.arange(2);growth={}
for j,k in enumerate(('jax','pallas')):
 med=[];low=[];high=[]
 for n in (1024,4096):
  ds=[read(f'full-growth-{s}-{n}-{k}') for s in SEEDS];assert all(d['count']==n for d in ds)
  x=np.array([np.median(d['seconds']) for d in ds]);m=np.median(x);med.append(m);low.append(m-x.min());high.append(x.max()-m);growth[f'{n}-{k}']=dict(median_seconds=float(m),by_seed=x.tolist(),compilation_seconds=[d['compile_seconds'] for d in ds])
 bars=ax.bar(pos+(j-.5)*.35,med,.35,yerr=[low,high],capsize=4,label=LABELS[j+1]);ax.bar_label(bars,fmt='%.2f s',padding=5)
ax.set_xticks(pos,['1,024 particles','4,096 particles']);ax.set(ylabel='Warmed growth time (seconds)',title='Full cluster growth · seeds 7, 17, 27');ax.margins(y=.2);ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(OUT/'growth-time.png',dpi=200);plt.close(fig)
for n in (1024,4096):lines.append(str(n)+' | '+' | '.join(f"{growth[f'{n}-{k}']['median_seconds']:.3f}" for k in ('jax','pallas')))
lines+=['','Telemetry audit','Case | Peak worker RSS GiB | Minimum available host RAM GiB | Peak device-wide used memory GiB | Timed SM clock range MHz | Timed GPU temperature range C']
telemetry_names={p.name for p in OUT.glob('*-telemetry.jsonl')}
if ARCHIVE.exists():
 with zipfile.ZipFile(ARCHIVE) as bundle:telemetry_names.update(n for n in bundle.namelist() if n.endswith('-telemetry.jsonl'))
for name in sorted(telemetry_names):
 rows=[json.loads(x) for x in read_text(name).splitlines()];tag=name.removesuffix('-telemetry.jsonl');d=read(tag)
 windows=[(b['timing_start_unix'],b['timing_end_unix']) for b in d.get('batches',[])]
 timed=[r for r in rows if any(a<=r['time']<=b for a,b in windows)]
 clocks=[r['sm_clock_mhz'] for r in timed];temps=[r['temperature_c'] for r in timed]
 lines.append(f"{tag} | {max(r['rss_bytes'] for r in rows)/2**30:.2f} | {min(r['host_available_bytes'] for r in rows)/2**30:.2f} | {max(r['device_memory_used_bytes'] for r in rows)/2**30:.2f} | {str((min(clocks),max(clocks))) if clocks else 'no sample'} | {str((min(temps),max(temps))) if temps else 'no sample'}")
lines+=['','Observed memory peaks use 250 ms sampling and can miss shorter spikes. GPU memory is whole-device usage, including the desktop.','GPU clocks are recorded and warmup is performed, but clocks are not locked. Three growth seeds provide preliminary shape variation.','WoSX uses the default CUDA persistent-thread configuration with 131072 resident threads.','WoSX scheduling has not been tuned for maximum performance. Its graph uses the installed direct CUDA dispatch path.','Full growth excludes compilation and includes the retry budget max_proposals=256.','Queries in screened regions can have high zero-estimate frequency. Shared references have finite Monte Carlo uncertainty.']
(OUT/'summary.json').write_text(json.dumps(dict(particles=summary,accuracy=accuracy,growth=growth),indent=2)+'\n');(OUT/'report.txt').write_text('\n'.join(lines)+'\n')
print('Generated particle-scaling.png, latency-accuracy.png, growth-time.png',flush=True)
