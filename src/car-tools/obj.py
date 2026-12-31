import numpy as np
def load(path):
    v=[];vt=[];vn=[];groups=[];cur=None;mtl=None
    for l in open(path,encoding='latin1'):
        c=l[:2]
        if c=='v ': v.append(l.split()[1:4])
        elif c=='vt': vt.append(l.split()[1:3])
        elif c=='vn': vn.append(l.split()[1:4])
        elif c=='f ':
            q=[tuple(int(x) if x else 0 for x in (p.split('/')+['',''])[:3]) for p in l.split()[1:]]
            for k in range(1,len(q)-1): cur[2].append((q[0],q[k],q[k+1]))
        elif c in('g ','o '): cur=[l[2:].strip(),None,[]]; groups.append(cur)
        elif l.startswith('usemtl'):
            if cur[2]: cur=[cur[0],None,[]]; groups.append(cur)
            cur[1]=l.split(None,1)[1].strip()
    V=np.array(v,float);VT=np.array(vt,float);VN=np.array(vn,float)
    # AC: x right?, y up, +z front  -> game: x right, y front, z up
    out=[]
    for n,m,f in groups:
        if f: out.append((n,m,np.array(f,np.int64)))
    return V,VT,VN,out
