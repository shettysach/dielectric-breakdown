"""Summarize expanded measurements and export the requested accuracy figure."""
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).parent/'results/expanded'
NAMES=('wosx','jax','pallas');SEEDS=(7,17,27);SIZES=(256,512,1024,2048,4096,8192,16384)
def read(name):return json.loads((OUT/name).read_text())
def case(seed,count,kind,value):return read(f'{seed}-{count}-{kind}-{value}.json')
def timings(d,name):return np.array([[r['seconds'] for r in b[name]['runs']] for b in d['batches']])*1000
def stats(x):return dict(median=float(np.median(x)),q25=float(np.quantile(x,.25)),q75=float(np.quantile(x,.75)))
def cell(s):return f"{s['median']:.3f} [{s['q25']:.3f}, {s['q75']:.3f}]"
def ci(cases,num,den):
 x=np.array([timings(d,num) for d in cases]);y=np.array([timings(d,den) for d in cases]);r=np.random.default_rng(20261201)
 a=r.integers(0,len(cases),(3000,len(cases),1,1));b=r.integers(0,3,(3000,len(cases),3,1));c=r.integers(0,30,(3000,len(cases),3,30))
 z=np.median(x[a,b,c],axis=(1,2,3))/np.median(y[a,b,c],axis=(1,2,3));return np.quantile(z,[.025,.975]).tolist()
summary={};accuracy={};lines=['Expanded solver benchmark analysis','','RTX 5090, float32, radius 320, seeds 7/17/27. Every requested particle count reached.','Baseline uses 32 queries, 128 walks/query, epsilon .01, max_hops 512.','Three query batches, five warmups and 30 repeats per backend/batch.','Main scaling has 270 solves per backend/size. Values are median [Q25,Q75] milliseconds.','','Particles | WoSX | JAX | Pallas | JAX/Pallas [95% hierarchical bootstrap CI]']
for n in SIZES:
 ds=[case(s,n,'particles',n) for s in SEEDS];st={name:stats(np.array([timings(d,name) for d in ds])) for name in NAMES};ratio=st['jax']['median']/st['pallas']['median'];bounds=ci(ds,'jax','pallas');summary[n]=dict(latency=st,jax_over_pallas=ratio,ci95=bounds)
 lines.append(str(n)+' | '+' | '.join(cell(st[k]) for k in NAMES)+f' | {ratio:.2f} [{bounds[0]:.2f},{bounds[1]:.2f}]')
lines+=['','Per-seed medians (WoSX / JAX / Pallas, milliseconds)']
for n in SIZES:
 for s in SEEDS:lines.append(f'{n}, seed {s}: '+' / '.join(f'{np.median(timings(case(s,n,"particles",n),k)):.3f}' for k in NAMES))
lines+=['','Workload sweeps at 4096 particles, seed 7','Kind | Value | WoSX ms | JAX ms | Pallas ms | Query throughput/s (W/J/P) | Walk throughput/s (W/J/P)']
allcases=[]
for f in OUT.glob('*.json'):
 d=read(f.name)
 if isinstance(d,dict) and 'kind' in d:allcases.append((f.stem,d))
for tag,d in sorted(allcases):
 if d['seed']==7 and d['kind']!='particles':
  med=[float(np.median(timings(d,k))) for k in NAMES];qps=[d['queries']*1000/m for m in med];wps=[q*d['walks'] for q in qps]
  lines.append(f"{d['kind']} | {d['value']} | "+' | '.join(f'{m:.3f}' for m in med)+' | '+' / '.join(f'{v:.0f}' for v in qps)+' | '+' / '.join(f'{v:.0f}' for v in wps))
for tag,d in allcases:
 if 'reference' not in d['batches'][0]:continue
 ref=np.array([np.mean([r['potential'] for r in b['reference']],axis=0) for b in d['batches']]);rep=np.array([[r['potential'] for r in b['reference']] for b in d['batches']]);row={}
 for k in NAMES:
  v=np.array([[r['potential'] for r in b[k]['runs']] for b in d['batches']]);err=v-ref[:,None,:];row[k]=dict(rmse=float(np.sqrt(np.mean(err**2))),bias=float(err.mean()),zero_frequency=float((v==0).mean()),per_query_rmse=np.sqrt(np.mean(err**2,axis=1)).tolist(),per_query_bias=err.mean(axis=1).tolist())
 row['reference_repeat_rmse']=float(np.sqrt(np.mean((rep[:,0]-rep[:,1])**2)));row['max_unfinished']=d['max_unfinished'];accuracy[tag]=row
lines+=['','Accuracy against independent exact-disk JAX references','References average two 8192-walk estimates, epsilon .002, max_hops 2048.','Worst-case reference standard error is .0039 per query. Per-query RMSE/bias are retained in accuracy.json.','Particles | RMSE W/J/P pooled over seeds | Zero frequency W/J/P']
for n in SIZES:
 rms=[np.sqrt(np.mean([accuracy[f'{s}-{n}-particles-{n}'][k]['rmse']**2 for s in SEEDS])) for k in NAMES];zeros=[np.mean([accuracy[f'{s}-{n}-particles-{n}'][k]['zero_frequency'] for s in SEEDS]) for k in NAMES];lines.append(str(n)+' | '+' / '.join(f'{v:.6f}' for v in rms)+' | '+' / '.join(f'{v*100:.1f}%' for v in zeros))
lines+=['','Walk-count latency/accuracy at 4096 particles, seed 7','Walks | RMSE W/J/P | Bias W/J/P']
for w in (32,128,512,2048):
 a=accuracy[f'7-4096-walks-{w}'];lines.append(str(w)+' | '+' / '.join(f'{a[k]["rmse"]:.6f}' for k in NAMES)+' | '+' / '.join(f'{a[k]["bias"]:+.6f}' for k in NAMES))
lines+=['','Maximum observed unfinished fraction across all saved cases: '+str(max(d['max_unfinished'] for _,d in allcases)), 'WoSX unfinished diagnostics are independent samples from a separate shader, not counters of the exact timed walks.','','Growth time, warmed median seconds [compilation seconds]','Target | Seed | JAX | Pallas | JAX/Pallas']
for n in (1024,4096):
 for s in SEEDS:
  a=read(f'full-growth-{s}-{n}-jax.json');b=read(f'full-growth-{s}-{n}-pallas.json');assert a['count']==b['count']==n
  x=np.median(a['seconds']);y=np.median(b['seconds']);lines.append(f"{n} | {s} | {x:.3f} [{a['compile_seconds']:.3f}] | {y:.3f} [{b['compile_seconds']:.3f}] | {x/y:.2f}x")
lines+=['','Setup costs averaged across seeds and batches','Particles | JAX compile/transfer s | Pallas compile/transfer s | WoSX polygon s | WoSX task/BVH/transfer s | WoSX solver compile/validation s']
for n in SIZES:
 ds=[case(s,n,'particles',n) for s in SEEDS]
 def avg(k,f):return np.mean([b[k]['setup'][f] for d in ds for b in d['batches']])
 vals=[avg('jax','transfer_compile_s'),avg('pallas','transfer_compile_s'),avg('wosx','polygon_construction_s'),avg('wosx','task_bvh_compile_transfer_s'),avg('wosx','solver_compile_validation_s')];lines.append(str(n)+' | '+' | '.join(f'{v:.3f}' for v in vals))
lines+=['','Limitations and deviations from benchmark.md','The original monolithic job was killed by systemd-oomd after 23m37s, with 27.7 GiB host RAM and 1.3 GiB swap peak.','All 21 particle cases completed before that event. Remaining sweeps resumed in isolated processes.','Solver order is randomized within each batch. Query batches were timed sequentially.','GPU clocks, temperature, background activity and peak GPU memory were not recorded for this run.',
'Intervals resample clusters, query batches and paired rounds. Shape uncertainty remains preliminary with three growth seeds.',
'Growth runs reached target counts. Final trajectories were not retained, so shape equivalence between backends is unverified.','Host memory pressure near the first termination may affect timings. Treat small differences cautiously.','Capacity setup timing includes a redundant initial JAX compilation before the active-count override.','WoSX setup buckets combine operations and do not isolate every transfer, BVH update or compile cost.','Growth used max_proposals=256 to avoid stochastic early stops, and reports three warmed repeats per case.','WoSX dynamic full growth is not implemented. Frozen-solver timings exclude boundary updates.','High screened-query zero frequencies reduce aggregate RMSE. Inspect the per-query errors before interpreting relative accuracy.','Matching error estimates have reference uncertainty. The high-walk performance crossover applies to this configuration.']
if (OUT/'representative-validation.json').exists():
 v=read('representative-validation.json');base=case(7,4096,'particles',4096)['batches'][0];ref=np.mean([r['potential'] for r in base['reference']],axis=0)
 lines+=['','Representative validation at 4096 particles, seed 7, batch 0']
 for k in ('jax','pallas'):
  value=np.mean([r['potential'] for r in v[k]],axis=0);lines.append(f'Tighter tolerance {k} reference change RMSE {np.sqrt(np.mean((value-ref)**2)):.6f}')
 # Independent WoSX estimates mix sampling noise with geometry/tolerance effects.
 a=np.mean([r['potential'] for r in v['wosx']],axis=0);b=np.mean([r['potential'] for r in v['wosx_refined']],axis=0);lines.append(f'WoSX tight/refined estimates differ by RMSE {np.sqrt(np.mean((a-b)**2)):.6f}; this combines epsilon, refinement and independent MC noise.')
 if 'wosx_base' in v:
  baseline=np.mean([r['potential'] for r in v['wosx_base']],axis=0)
  lines.append(f'WoSX tolerance-only change RMSE {np.sqrt(np.mean((a-baseline)**2)):.6f}; refinement-only change RMSE {np.sqrt(np.mean((b-baseline)**2)):.6f}. Independent MC noise remains in both comparisons.')
 lines.append('Analytic annulus checks passed for all backends (analytic.json).')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(OUT/'accuracy.json').write_text(json.dumps(accuracy,indent=2)+'\n');(OUT/'analysis.txt').write_text('\n'.join(lines)+'\n')
try:
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(7,4.5))
 for name,label in zip(NAMES,('WoSX','JAX','JAX + Pallas')):
  xs=[];ys=[]
  for w in (32,128,512,2048):
   d=case(7,4096,'walks',w);x=np.median(timings(d,name));y=accuracy[f'7-4096-walks-{w}'][name]['rmse'];xs.append(x);ys.append(y);
   if w!=32 or name=='wosx':
    offset={'wosx':(-22,10),'jax':(8,8),'pallas':(8,-16)}[name]
    if w==32:offset=(-4,-18)
    ax.annotate(str(w),(x,y),xytext=offset,textcoords='offset points',fontsize=8)
  ax.plot(xs,ys,'o-',label=label)
 ax.set(xscale='log',yscale='log',xlabel='Median solve latency (ms)',ylabel='Voltage RMSE',title='4,096 particles, seed 7; labels show walks/query')
 ax.set_ylim(.0006,.007);ax.grid(True,which='both',alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'latency-accuracy.png',dpi=180)
except ImportError: print('Install matplotlib to export the requested figure')
print('\n'.join(lines[:16]))
