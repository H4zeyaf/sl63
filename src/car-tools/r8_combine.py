"""Put the first R8's engine and luggage tub into the new R8 body, as a .glb to look at.
usage: r8_combine.py <folder with model_0.obj...> <first R8 .obj> out.glb
Parts are tagged new, softtop, hood, lid and first. Not ready for the game: nothing is thinned, named or cut yet."""
import sys,os,glob; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from glb import write_glb; from obj import load
def one(p):
    v=[];vt=[];vn=[];F=[];q=0
    for l in open(p,encoding='latin1'):
        c=l[:2]
        if c=='v ': v.append(l.split()[1:4])
        elif c=='vt': vt.append(l.split()[1:3])
        elif c=='vn': vn.append(l.split()[1:4])
        elif c=='f ':
            t=[[int(x) if x else 0 for x in (w.split('/')+['',''])[:3]] for w in l.split()[1:]]; q+=len(t)>3
            for k in range(1,len(t)-1): F.append((t[0],t[k],t[k+1]))
    return int(os.path.basename(p)[6:-4]),np.array(v,float),np.array(vt,float),np.array(vn,float),np.array(F,np.int64),q
def lab(K):
    _,inv=np.unique(K,axis=0,return_inverse=True); inv=inv.reshape(-1,3); l=np.arange(inv.max()+1)
    while True:
        m=l[inv].min(1); n=l.copy()
        for k in range(3): np.minimum.at(n,inv[:,k],m)
        n=n[n]
        if (n==l).all(): return l[inv[:,0]]
        l=n
if __name__=='__main__':
    with ProcessPoolExecutor(8) as ex: R=sorted(ex.map(one,glob.glob(sys.argv[1]+'/model_*.obj')),key=lambda r:r[0])
    V,VT,VN,G=load(sys.argv[2])
    M={'paint':(.55,.03,.03),'black':(.03,.03,.03),'glass':(.35,.5,.55),'cabin':(.1,.09,.085),'metal':(.6,.6,.62),'roof':(.05,.05,.07),'first':(.95,.5,.08),'tub':(.25,.25,.28),'red':(.6,.02,.02)}; names=list(M); mats=[dict(name=k,doubleSided=True,pbrMetallicRoughness=dict(baseColorFactor=[*M[k],.35 if k=='glass' else 1],metallicFactor=.7 if k=='metal' else 0,roughnessFactor=.35 if k in('paint','metal','glass') else .6),**({'alphaMode':'BLEND'} if k=='glass' else {})) for k in names]
    prims=[]
    cls={14:'paint',11:'cabin',26:'cabin',10:'cabin',9:'cabin',8:'cabin',48:'glass',33:'red',22:'red',35:'red'}
    for i in range(49):
        _,v,_,vn,F,_=R[i]; X=np.stack([-v[:,0],v[:,2],v[:,1]],1); N=np.stack([-vn[:,0],vn[:,2],vn[:,1]],1); T=F[:,:,0]-1; a=np.linalg.norm(np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]]),axis=1); T=T[a>1e-11]; P=X-[0,0,.52]; k=cls.get(i,'black' if i in(5,4,2,0,1,3,12) else 'metal')
        if i in (5,14,48):
            l=lab(np.round(X[T].reshape(-1,3)*5000).astype(np.int64))
            for u in np.unique(l):
                t=T[l==u]; q=X[t].reshape(-1,3); lo,hi=q.min(0),q.max(0); tag='new'
                if i==5 and len(t)==6188: tag='softtop'
                if i==14 and lo[1]>.7 and hi[2]>.8: tag='hood'
                if i==14 and lo[1]<-.6 and hi[1]<-.4 and lo[2]>.83 and lo[1]>-1.96 : tag='lid'
                prims.append(('%s|m%02d'%(tag,i),P,N,None,t,names.index('roof' if tag=='softtop' else k)))
        else:
            c=X[T].mean(1); lid=(abs(c[:,0])<.5)&(c[:,1]<-.6)&(c[:,1]>-1.82)&(c[:,2]>.86)
            for t,tag in ((T[lid],'lid'),(T[~lid],'new')):
                if len(t): prims.append(('%s|m%02d'%(tag,i),P,N,None,t,names.index(k)))
    A=np.stack([-V[:,0],V[:,2]-.047,V[:,1]-.003],1); NA=np.stack([-VN[:,0],VN[:,2],VN[:,1]],1); g={n:f for n,m,f in G}
    for n in ('Coloured003','Interior010','Grille5'):
        T=g[n][:,:,0]-1; l=lab(np.round(A[T].reshape(-1,3)*2000).astype(np.int64))
        for u in np.unique(l):
            t=T[l==u]; q=A[t].reshape(-1,3); lo,hi=q.min(0),q.max(0); c=(lo+hi)/2
            eng=n!='Interior010' and abs(c[0])<.6 and -1.85<c[1]<-.6 and .36<c[2]<.93; fr=n=='Interior010' and lo[1]>.8 and c[1]>1.05
            if eng or fr: 
                big=(hi-lo).max()>1.2; prims.append(('first|'+n,A-[0,0,.52],NA,None,t,names.index('tub' if big or fr else 'first')))
    write_glb(sys.argv[3],prims,mats); print(len(prims))
