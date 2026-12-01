"""Complete representative validation checks for the expanded run."""
import json
import numpy as np
from run import JaxCase,WosxCase
from expanded import OUT,ROOT,save
p=np.zeros((1,2),np.float32);q=np.array([[2.,0.],[4.,0.],[8.,0.]],np.float32)
a={}
for name in ('wosx','jax','pallas'):
 c=WosxCase(ROOT,p,q,outer=16.,epsilon=.002,hops=2048) if name=='wosx' else JaxCase(p,q,outer=16.,epsilon=.002,hops=2048,walks=8192,distance_backend='pallas' if name=='pallas' else 'jax')
 a[name]=c.run(8192)
 assert np.max(np.abs(np.array(a[name]['potential'])-[.25,.5,.75]))<.025
 del c
save('analytic.json',a)
p=np.load(OUT/'320-7-4096.npz')['positions'];q=np.load(OUT/'queries-320-7-4096.npz')['queries'][0,:32]
s={}
for name in ('wosx','jax','pallas'):
 c=WosxCase(ROOT,p,q,outer=320.,epsilon=.001,hops=2048) if name=='wosx' else JaxCase(p,q,outer=320.,epsilon=.001,hops=2048,walks=8192,distance_backend='pallas' if name=='pallas' else 'jax')
 if name!='wosx':c.index=1000000
 s[name]=[c.run(8192) for _ in range(2)];del c
c=WosxCase(ROOT,p,q,outer=320.,epsilon=.002,hops=2048,segments=128,outer_segments=4096)
s['wosx_refined']=[c.run(8192) for _ in range(2)]
c=WosxCase(ROOT,p,q,outer=320.,epsilon=.002,hops=2048)
s['wosx_base']=[c.run(8192) for _ in range(2)]
save('representative-validation.json',s)
