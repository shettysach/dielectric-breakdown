import sys
sys.path.insert(0,'benchmarks')
import pallas_fused as probe
import jax,jax.numpy as jnp,numpy as np,json
from pathlib import Path
from dielectric_breakdown.pallas import cluster_distance
p=jnp.zeros((129,2)).at[1].set(jnp.array([3.,0.]))
q=jnp.array([[1.,0.],[320.,0.],[2.,2.],[321.,0.],[-320.,0.],[10.,5.],[0.,0.],[319.995,0.],[13.,0.]])
s=jnp.array([-1,-1,-1,-1,-1,0,1,-1,-1],dtype=jnp.int32)
inner=cluster_distance(q,p,jnp.int32(2),active=s<0)-1
outer=320-jnp.linalg.norm(q,axis=-1)
expected=jnp.where((s<0)&(inner<=.01),0,s);expected=jnp.where((expected<0)&(outer<=.01),1,expected)
a,r=jax.jit(lambda p,q,s:probe.classify(q,p,jnp.int32(2),s,1.,320.,.01))(p,q,s)
np.testing.assert_array_equal(a,expected)
np.testing.assert_allclose(r[s<0],jnp.maximum(jnp.minimum(inner,outer),0)[s<0],rtol=2e-6,atol=1e-6)
inactive=jnp.zeros(9,dtype=jnp.int32)
a,r=jax.jit(lambda p,q,s:probe.classify(q,p,jnp.int32(2),s,1.,320.,.01))(p,q,inactive)
np.testing.assert_array_equal(a,inactive);np.testing.assert_array_equal(r,np.zeros(9))
qs=jnp.array([[2.,0.],[4.,0.],[8.,0.]])
f=jax.jit(lambda p,q,k:probe.prototype.estimate_potential(p,jnp.int32(1),q,k,outer_radius=16.,walkers=8192,max_hops=256,epsilon=.002,distance_backend='pallas'))
z=jax.block_until_ready(f(jnp.zeros((129,2)),qs,jax.random.key(0)))
np.testing.assert_allclose(z.potential,[.25,.5,.75],atol=.025)
assert float(z.unresolved.max())<.005
Path('benchmarks/results/pallas-fused/checks.json').write_text(json.dumps(dict(boundary_checks=True,inactive_groups=True,padded_queries=True,analytic_potential=np.asarray(z.potential).tolist()),indent=2)+'\n')
print('Boundary, mask, padded-query and analytic checks passed')
