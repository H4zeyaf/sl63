"""Look at how a game convertible folds its roof, from a car exported by SixNG with its va_<car>/roof clip.
usage: roof_clip.py car.glb [out_prefix] [steps]
Prints which bones move, how far, and what geometry they carry. With out_prefix, saves <prefix>.npz: bone names, parents,
rest matrices and world matrices per step, in metres with X right, Y forward, Z up."""
import sys,json,struct
import numpy as np
CT={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}; NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
class Glb:
    def __init__(s,path):
        d=open(path,'rb').read(); n=struct.unpack_from('<I',d,12)[0]; s.j=json.loads(d[20:20+n]); s.b=memoryview(d)[28+n:]
        s.nodes=s.j['nodes']; s.parent=[-1]*len(s.nodes)
        for i,q in enumerate(s.nodes):
            for c in q.get('children',[]): s.parent[c]=i
        o=[];seen=set()
        def add(i):
            if i in seen: return
            if s.parent[i]>=0: add(s.parent[i])
            seen.add(i); o.append(i)
        for i in range(len(s.nodes)): add(i)
        s.order=o
    def acc(s,i):
        a=s.j['accessors'][i]; c=NC[a['type']]; t=np.dtype(CT[a['componentType']]); n=a['count']
        if 'bufferView' not in a: r=np.zeros((n,c),t)
        else:
            v=s.j['bufferViews'][a['bufferView']]; off=v.get('byteOffset',0)+a.get('byteOffset',0); st=v.get('byteStride',0) or t.itemsize*c
            r=np.ndarray((n,c),t,s.b,off,(st,t.itemsize)).copy()
        if a.get('normalized'): r=np.maximum(r.astype(np.float64)/np.iinfo(t).max,-1)
        return r
    def trs(s):
        T=np.zeros((len(s.nodes),3)); R=np.tile([0,0,0,1.],(len(s.nodes),1)); S=np.ones((len(s.nodes),3)); M={}
        for i,q in enumerate(s.nodes):
            if 'matrix' in q: M[i]=np.array(q['matrix'],float).reshape(4,4).T
            T[i]=q.get('translation',T[i]); R[i]=q.get('rotation',R[i]); S[i]=q.get('scale',S[i])
        return T,R,S,M
    def world(s,T,R,S,M,moved=()):
        W=np.zeros((len(s.nodes),4,4))
        for i in s.order:
            if i in M and i not in moved: L=M[i]
            else:
                x,y,z,w=R[i]/np.linalg.norm(R[i]); L=np.eye(4)
                L[:3,:3]=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])*S[i]; L[:3,3]=T[i]
            W[i]=L if s.parent[i]<0 else W[s.parent[i]]@L
        return W
def channels(g,an):
    out=[]
    for c in an['channels']:
        sm=an['samplers'][c['sampler']]
        if c['target']['path'] in('translation','rotation','scale') and 'node' in c['target']: out.append((c['target']['node'],c['target']['path'],g.acc(sm['input'])[:,0].astype(float),g.acc(sm['output']).astype(float),sm.get('interpolation','LINEAR')))
    return out
def pose(base,ch,t):
    T,R,S,M=base; T,R,S=T.copy(),R.copy(),S.copy()
    for n,p,k,v,ip in ch:
        if ip=='CUBICSPLINE': v=v[1::3]
        i=np.clip(np.searchsorted(k,t,'right')-1,0,max(len(k)-2,0)); u=0 if len(k)<2 or ip=='STEP' else np.clip((t-k[i])/max(k[i+1]-k[i],1e-9),0,1)
        a=v[i]; b=v[min(i+1,len(v)-1)]
        if p=='rotation' and (a*b).sum()<0: b=-b
        r=a*(1-u)+b*u; {'translation':T,'rotation':R,'scale':S}[p][n]=r/np.linalg.norm(r) if p=='rotation' else r
    return T,R,S,M
Q=np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1.]])   # glTF Y-up to Z-up
def geometry(g):
    """per skinned primitive: positions (skin space), triangles, joint node per lane, weights, mesh name, material"""
    for i,q in enumerate(g.nodes):
        if 'mesh' not in q: continue
        for p in g.j['meshes'][q['mesh']]['primitives']:
            a=p['attributes']; P=g.acc(a['POSITION']).astype(float); T=g.acc(p['indices']).reshape(-1,3).astype(np.int64)
            mat=g.j['materials'][p['material']].get('name','') if 'material' in p else ''
            if 'skin' in q and 'JOINTS_0' in a: sk=g.j['skins'][q['skin']]; J=np.array(sk['joints'])[g.acc(a['JOINTS_0'])]; W=g.acc(a['WEIGHTS_0']).astype(float); W/=np.maximum(W.sum(1,keepdims=True),1e-9); ib=g.acc(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1).astype(float); I={n:m for n,m in zip(sk['joints'],ib)}
            else: J=np.full((len(P),1),i); W=np.ones((len(P),1)); I={i:np.eye(4)}
            yield q.get('name',''),mat,P,T,J,W,I,p
def main():
    g=Glb(sys.argv[1]); pre=sys.argv[2] if len(sys.argv)>2 else None; steps=int(sys.argv[3]) if len(sys.argv)>3 else 25
    an=[a for a in g.j.get('animations',[]) if 'roof' in a.get('name','').lower()]
    print('nodes',len(g.nodes),'skins',len(g.j.get('skins',[])),'animations',[a.get('name') for a in g.j.get('animations',[])])
    if not an: sys.exit('no roof clip in this file')
    ch=channels(g,an[0]); base=g.trs(); mv={c[0] for c in ch}; end=max(c[2].max() for c in ch); ts=np.linspace(0,end,steps)
    WS=np.stack([Q@g.world(*pose(base,ch,t),mv)@Q.T for t in ts]); rest=Q@g.world(*base)@Q.T
    print('clip %s: %.2f s, %d channels on %d bones, largest gap between rest pose and time 0: %.1f mm'%(an[0]['name'],end,len(ch),len(mv),1000*max(np.linalg.norm(WS[0][i][:3,3]-rest[i][:3,3]) for i in mv)))
    use={}; mixed=0; tot=0
    for n,m,P,T,J,W,I,p in geometry(g):
        b=J[np.arange(len(J)),W.argmax(1)]; mixed+=(W.max(1)<.99).sum(); tot+=len(W); X=P@Q[:3,:3].T
        for u in np.unique(b[T[:,0]]):
            t=T[b[T[:,0]]==u]; q=X[t].reshape(-1,3); e=use.setdefault(u,[0,q.min(0),q.max(0),set()]); e[0]+=len(t); e[1]=np.minimum(e[1],q.min(0)); e[2]=np.maximum(e[2],q.max(0)); e[3].add(m or n)
    print('vertices %d, of which on more than one bone %d'%(tot,mixed))
    act=set()
    for i in range(len(g.nodes)):
        d=np.abs(WS[:,i]-WS[0,i]).max()
        if d>1e-3: act.add(i)
    print('%-28s %-24s %7s %6s %7s  %-23s %-23s %s'%('bone that moves','parent','travel','turn','tris','geometry min','geometry max','materials'))
    for i in g.order:
        if i not in act: continue
        d=np.linalg.norm(WS[:,i,:3,3]-WS[0,i,:3,3],axis=1).max(); r=np.degrees(np.arccos(np.clip((np.einsum('tij,ij->t',WS[:,i,:3,:3],WS[0,i,:3,:3])-1)/2,-1,1))).max(); e=use.get(i)
        print('%-28s %-24s %6.2fm %5.0f° %7d  %-23s %-23s %s'%(g.nodes[i].get('name'),g.nodes[g.parent[i]].get('name') if g.parent[i]>=0 else '-',d,r,e[0] if e else 0,e[1].round(2).tolist() if e else '',e[2].round(2).tolist() if e else '',', '.join(sorted(e[3]))[:90] if e else ''))
    if pre: np.savez(pre+'.npz',names=np.array([q.get('name','') for q in g.nodes]),parent=np.array(g.parent),rest=rest,world=WS,times=ts,moving=np.array(sorted(act)))
if __name__=='__main__': main()
