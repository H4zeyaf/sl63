"""Lays a configuration of the original mod on our finished version and lists every mesh of it that ours lacks (nothing within 12 mm).   python -I r8_audit.py <scratch> <configuration .pkl name> <version>
Needs <scratch>/mm/v_<version>.npz (vfin) and <scratch>/kit/<configuration>.pkl. Flat badges and reflectors count as there when the paint below is: check those by name.
Run it on all 14 configurations before saying a version is complete."""
# every mesh of a configuration of the original mod, laid on our finished version: how much of it has nothing of ours within 12 mm
import sys,pickle,re,json,time,numpy as np; sys.path.insert(0,'src/car-tools'); from scipy.spatial import cKDTree; from r8_kit import Place
S,cfg,ver=sys.argv[1:4]; t0=time.time(); rng=np.random.default_rng(1)
D=pickle.load(open('mods/audi-r8/builds/r8-versions-7/parts.pkl','rb'))['parts']; base=pickle.load(open(S+'/kit/audi_r8_2023_spyder.pkl','rb')); at=Place(D,base); K=pickle.load(open(f'{S}/kit/{cfg}.pkl','rb'))
def sample(T,h):
    a=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2; n=np.maximum(1,np.ceil(a/h**2)).astype(int); i=np.repeat(np.arange(len(T)),n); u=rng.random((len(i),2)); u=np.where(u.sum(1,keepdims=True)>1,1-u,u); return T[i,0]+(T[i,1]-T[i,0])*u[:,:1]+(T[i,2]-T[i,0])*u[:,1:],(a/n)[i]
d=np.load(f'{S}/mm/v_{ver}.npz'); O,_=sample(d['T'].astype(float),.009); C=np.repeat(d['C'],np.maximum(1,np.ceil(np.linalg.norm(np.cross(d['T'][:,1].astype(float)-d['T'][:,0],d['T'][:,2].astype(float)-d['T'][:,0]),axis=1)/2/.009**2)).astype(int)); tree=cKDTree(O)
R={}
for p in K:
    T=at(np.asarray(p['pos'],float).reshape(-1,3)).reshape(-1,3,3); P,a=sample(T,.02); q,_=tree.query(P,distance_upper_bound=.2); far=q>.012; r=R.setdefault((p['part'],p['mesh']),[0,0,[],[],set(),0]); r[0]+=a.sum(); r[1]+=a[far].sum(); r[5]+=len(T); r[4].add(p['mat'])
    if far.any(): r[2].append(P[far]); r[3].append(np.minimum(q[far],.2))
L=[]
for (part,mesh),(A,B,P,q,m,n) in R.items():
    if B>.00005: P=np.concatenate(P); q=np.concatenate(q); L.append(dict(part=part,mesh=mesh,area=round(A*1e4),missing=round(B*1e4),share=round(B/A,2),far=round(float(np.median(q))*1e3),lo=P.min(0).round(2).tolist(),hi=P.max(0).round(2).tolist(),mats=sorted(m)[:4],tris=n))
L.sort(key=lambda r:-r['missing']); json.dump(dict(cfg=cfg,ver=ver,meshes=len(R),L=L),open(f'{S}/audit/s_{cfg}.json','w')); print(cfg,'->',ver,len(R),'pieces,',len(L),'with something missing, %.0f s'%(time.time()-t0),flush=True)
