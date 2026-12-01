"""Export genuine GPU HLO plus annotated slide figures for one WoS hop."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import textwrap
import io
import zipfile

# GPU compilation waits until the timed service has released the device.
if __name__=='__main__':
    while subprocess.run(['systemctl','--user','is-active','--quiet','dbm-presentation-rerun.service']).returncode==0:
        time.sleep(15)

import jax
import jax.numpy as jnp
from jaxlib import _hlo
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from dielectric_breakdown import off_lattice as dbm

OUT=Path('docs/hlo');OUT.mkdir(exist_ok=True)
with zipfile.ZipFile('benchmarks/results/presentation-rerun/raw.zip') as bundle:
    data=np.load(io.BytesIO(bundle.read('320-7-4096.npz')))
    queries=np.load(io.BytesIO(bundle.read('queries-320-7-4096.npz')))['queries'][0,:32]
p,q=jax.block_until_ready((jnp.array(data['positions']),jnp.array(queries)))
modules={}; bodies={};manifest={}
for backend in ('jax','pallas'):
    def solve(p,q,key):
        return dbm.estimate_potential(p,jnp.int32(4096),q,key,outer_radius=320.,
            walkers=128,max_hops=512,epsilon=.01,distance_backend=backend)
    lower=jax.jit(solve).lower(p,q,jax.random.key(7))
    (OUT/f'{backend}-before.hlo').write_text(lower.compiler_ir('hlo').as_hlo_text())
    compiled=lower.compile()
    text=compiled.as_text()
    (OUT/f'{backend}-optimized.hlo').write_text(text)
    module=compiled.runtime_executable().hlo_modules()[0]
    (OUT/f'{backend}-full.dot').write_text(_hlo.hlo_module_to_dot_graph(module))
    comps={c.name:c for c in module.computations()}
    # The principal loop carries one status value per launched walk.
    principal=next(line for line in text.splitlines() if ' while(' in line and 's32[4096]' in line)
    body_name=re.search(r'body=%([\w.-]+)',principal).group(1)
    body=comps[body_name]
    bodies[backend]=body
    body.render_html(str(OUT/f'{backend}-walk-body'))
    manifest[backend]=dict(body=body_name,instructions=[i.to_string() for i in body.instructions()])
(OUT/'manifest.json').write_text(json.dumps(dict(
    device=str(jax.devices()),particles=4096,queries=32,walks=128,
    note='Annotated figures collapse tuple/copy plumbing and counter maintenance. Native HLO/DOT are retained.',
    source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in
        (Path(dbm.__file__),Path('src/dielectric_breakdown/pallas.py'))},backends=manifest),indent=2)+'\n')

COLORS={'random':'#dcf3e6','move':'#fff0cf','distance':'#dcecff','classify':'#eee2fb','other':'#edf0f4'}
def describe(inst):
    text=inst.to_string(); meta=re.search(r'op_name="([^"]+)"',text)
    op=meta.group(1) if meta else ''
    if 'custom-call' in text:
        target=re.search(r'custom_call_target="([^"]+)"',text)
        return 'Pallas distance kernel','distance',target.group(1) if target else 'custom-call'
    if '/vmap()/' in op:return 'Nearest-particle distance','distance','reduce_min → sqrt'
    if 'reduce_or' in op:return 'Any unfinished walks?','other','reduce_or'
    if '/jit(norm)/' in op:return 'Outer-boundary clearance','other','norm → sqrt'
    if '/unstack' in op or '/jit(_normal)' in op:return ('Split RNG key' if '/unstack' in op else 'Generate random directions'),'random','fusion'
    if 'select_n' in op:return 'Advance unfinished walks','move','fusion'
    if '/while/body/max' in op:return 'Classify + next radius','classify','fusion'
    if '/convert_element_type' in op or '/while/body/lt' in op:return 'Active-walk mask','other','fusion'
    if 'transpose' in op or 'pad' in op:return 'Prepare kernel inputs','other','fusion'
    return ('Pallas call preparation' if 'mosaic' in text else 'Fused array operations'),'other','fusion'

fig=plt.figure(figsize=(20,12),facecolor='white')
fig.text(.04,.955,'One walk-on-spheres hop',fontsize=27,weight='bold',color='#142434')
fig.text(.04,.916,'Optimized GPU HLO · 4,096 particles · 32 queries × 128 walks · float32',fontsize=14,color='#526476')
fig.text(.04,.883,'Nodes are compiled HLO operations. Tuple, copy and hop-counter plumbing is collapsed.',fontsize=11,color='#526476')
for panel,backend in enumerate(('jax','pallas')):
    ax=fig.add_axes([.035+panel*.49,.27,.46,.57]);ax.axis('off')
    body=bodies[backend];allinst={i.name:i for i in body.instructions()}
    # Enum names vary across jaxlib versions, so the textual opcode is authoritative.
    kept={i.name:i for i in body.instructions() if re.search(r' = .*? (fusion|custom-call)\(',i.to_string()) and '/while/body/add"' not in i.to_string()}
    def ancestors(inst,seen=None):
        seen=set() if seen is None else seen
        result=set()
        for operand in inst.operands():
            name=operand.name
            if name in seen:continue
            seen.add(name)
            if name in kept:result.add(name)
            else:result.update(ancestors(operand,seen))
        return result
    deps={name:ancestors(i) for name,i in kept.items()}
    levels={}
    def depth(name):
        if name not in levels:levels[name]=1+max((depth(n) for n in deps[name]),default=-1)
        return levels[name]
    for n in kept:depth(n)
    maxlevel=max(levels.values())
    groups={level:[n for n in kept if levels[n]==level] for level in range(maxlevel+1)}
    positions={}
    for level,names in groups.items():
        for j,n in enumerate(names):positions[n]=((j+.5)/len(names),maxlevel-level)
    ax.set_xlim(0,1);ax.set_ylim(-.7,maxlevel+1.05)
    for n,parents in deps.items():
        x,y=positions[n]
        for parent in parents:
            px,py=positions[parent]
            ax.add_patch(FancyArrowPatch((px,py-.29),(x,y+.29),arrowstyle='-|>',mutation_scale=11,color='#8291a0',linewidth=1.1,connectionstyle='arc3,rad=0.04',zorder=1))
    for n,i in kept.items():
        x,y=positions[n];width=min(.88,.94/len(groups[levels[n]]));title,kind,detail=describe(i)
        ax.add_patch(FancyBboxPatch((x-width/2,y-.29),width,.58,boxstyle='round,pad=0.012',facecolor=COLORS[kind],edgecolor='#a8b5c1',linewidth=.8,zorder=2))
        ax.text(x,y+.115,'\n'.join(textwrap.wrap(title,27 if width>.4 else 20)),ha='center',va='center',fontsize=11 if width>.4 else 9.5,weight='bold',zorder=3)
        ax.text(x,y-.11,n,ha='center',va='center',fontsize=8.2,family='monospace',color='#344b60',zorder=3)
        ax.text(x,y-.23,detail[:55],ha='center',va='center',fontsize=8,color='#526476',zorder=3)
    ax.set_title('JAX' if backend=='jax' else 'JAX + Pallas',fontsize=19,weight='bold',pad=12)
# Kernel inset is source logic, outside the HLO graph.
ax=fig.add_axes([.04,.055,.92,.16]);ax.axis('off')
ax.add_patch(FancyBboxPatch((0,0),1,1,boxstyle='round,pad=0.008',facecolor='#f3f7fb',edgecolor='#ced8e3'))
ax.text(.02,.78,'Inside the Pallas custom call',fontsize=15,weight='bold',color='#142434')
ax.text(.02,.46,'Each block handles four walks. A uniform branch skips particle loads\nwhen every walk in the group has finished.',fontsize=12,color='#344b60',va='center')
code='if any_walk_in_group_is_active:\n    load particle coordinates\n    distance = sqrt(min(squared_distances))\n    store distance; inactive queries receive infinity'
ax.text(.58,.5,code,fontsize=10.5,family='monospace',va='center',color='#183c60')
fig.savefig(OUT/'walk-hop-comparison.png',dpi=180)
fig.savefig(OUT/'walk-hop-comparison.svg')
fig.savefig(OUT/'walk-hop-comparison.pdf')
plt.close(fig)
print('Exported HLO graphs and comparison figures',flush=True)
