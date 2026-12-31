# usage: check_bounds.py car.zft <virt>
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from zft import *
z=Zft(sys.argv[1],int(sys.argv[2])); bad=0
for L,gs in enumerate(z.lod):
    cnt={}
    for g in gs: cnt[g['M']]=cnt.get(g['M'],0)+1
    for i,g in enumerate(gs):
        a=decode(z,g)
        if a['n']==0: continue
        bx=z.p(z.u64(g['M']+0x18)); k=0 if cnt[g['M']]==1 else 1+g['geo']; f=z.f(bx+32*k,8)
        err=max(np.abs(a['pos'].min(0)-f[:3]).max(),np.abs(a['pos'].max(0)-f[4:7]).max())
        e=np.linalg.norm(a['pos'][a['tris'][:,1]]-a['pos'][a['tris'][:,0]],axis=1)
        if err>1e-3 or np.median(e)>.2: bad+=1; print('L%d g%02d sel%d err %.4f medEdge %.3f refmax %d n %d nm %d'%(L,i,g['sel'],err,np.median(e),a['tris'].max(),a['n'],a['nm']))
    if gs: print('LOD',L,'checked',len(gs))
print('bad',bad)
