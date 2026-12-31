"""light touches on paper, the way the game does it: push the body's corners a little, work every zone out from its tie, and see whether any part stretches or runs away.
  python -I mods/sl63/src/hit_check.py mods/sl63/builds/NN-name/models          a 3 cm bump may move panels by about 2 cm, nothing by more"""
import sys,struct,collections; sys.path[:0]=['src/car-tools']; sys.dont_write_bytecode=True
import numpy as np; from zft import Zft; from zft_write import Mesh; from crash_joints import table,families,weights; import crash_sim as C
def run(d):
    f=Zft(d+'/zion2.zft',654768); car=Zft(d+'/zion2_hi.zft',402240); J,NA,ZA,nn,nz=table(f); h=f.p(f.u64(0xa0)); N=np.frombuffer(f.d,'<f4',3*nn,NA).reshape(-1,3).astype(float); Z=np.frombuffer(f.d,'<u2',16*nz,ZA).reshape(-1,16)[:,:8].astype(int); body=len({int(c) for q in families(Z)[0] for c in Z[q]}); at=f.p(f.u64(h+0x70)); T=[struct.unpack_from('<4H',f.d,at+8*(x-body)) for x in range(body,nn)]; nm={b['i']:b['name'] for b in car.bones}
    for hit,(p,v,r) in {'front, 3 cm':((0,2.35,0),(0,-.03,0),.75),'rear, 3 cm':((0,-2.3,.05),(0,.03,0),.7),'driver\'s door, 3 cm':((-1,-.2,.2),(.03,0,0),.8)}.items():
        X=N.copy(); w=np.clip(1-np.linalg.norm(N[:body]-np.array(p),axis=1)/(r*1.6),0,1); X[:body]+=w[:,None]*np.array(v)
        for _ in range(6):
            for i,t in enumerate(T):
                if t[0]<nz: X[body+i]=weights(np.array(t[1:])/65535)@X[Z[t[0]]]
        D=X-N; jo=C.joints(f,car,N,Z,D); o=collections.defaultdict(float)
        for g in car.lod[0]:
            m=Mesh.of(car,g)
            if len(m.tris)<3: continue
            q=np.linalg.norm(C.pushed(m,N,Z,D,jo)-m.pos,axis=1)
            for b in np.unique(m.bone): o[nm[int(b)]]=max(o[nm[int(b)]],q[m.bone==b].max())
        top=sorted(o.items(),key=lambda x:-x[1])[:4]; print('  ',hit,'furthest:',{k:'%.0f mm'%(1e3*x) for k,x in top},'| seats',{k[5:]:'%.0f'%(1e3*x) for k,x in o.items() if k.startswith('seat_b')},'mirrors',{k[-1]:'%.0f'%(1e3*x) for k,x in o.items() if k in('mirror_l','mirror_r')})
for d in sys.argv[1:]: print(d.split('/')[-2]); run(d)
