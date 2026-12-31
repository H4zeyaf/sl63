"""Read-only parser for GTA VI .zft vehicle models (Scarlett build)."""
import struct
import numpy as np
class Zft:
    def __init__(s,path,virt):
        s.d=open(path,'rb').read(); s.virt=virt; s.draw=s.p(s.u64(0x18))
        s.skeleton(); s.materials(); s.lods()
    def u8(s,o): return s.d[o]
    def u16(s,o): return struct.unpack_from('<H',s.d,o)[0]
    def u32(s,o): return struct.unpack_from('<I',s.d,o)[0]
    def u64(s,o): return struct.unpack_from('<Q',s.d,o)[0]
    def f(s,o,n=1): return struct.unpack_from('<%df'%n,s.d,o)
    def p(s,v):
        if v==0: return None
        if 0x50000000<=v<0x58000000: return v-0x50000000
        if 0x60000000<=v<0x70000000: return v-0x60000000+s.virt
        raise ValueError(hex(v))
    def cstr(s,o):
        e=s.d.index(b'\0',o); return s.d[o:e].decode('latin1')
    def skeleton(s):
        k=s.p(s.u64(s.draw+0x18)); s.skel=k; n=s.u16(k+0x6c); s.nb=n
        b=s.p(s.u64(k+0x28)); par=s.p(s.u64(k+0x40))
        s.bones=[]
        for i in range(n):
            o=b+i*0x50; q=s.f(o,4); t=s.f(o+0x10,3); sc=s.f(o+0x20,3)
            np_=s.u64(o+0x30)
            try: nm=s.cstr(s.p(np_))
            except Exception: nm='?%x'%np_
            pr=s.u16(par+2*i)
            s.bones.append(dict(i=i,name=nm,parent=None if pr==0xffff else pr,q=q,t=t,s=sc,raw=s.d[o+0x38:o+0x50].hex()))
    def materials(s):
        g=s.p(s.u64(s.draw+0x10)); arr=s.p(s.u64(g+0x10)); n=s.u16(g+0x18); s.mats=[]; s.sg=g
        for i in range(n):
            m=s.p(s.u64(arr+8*i)); 
            sh=s.u32(m); tex=s.p(s.u64(m+0x10)) ; P=s.p(s.u64(m+0x20))
            r=dict(i=i,off=m,shader=sh,bucket=s.u8(m+0x39),mask=s.u32(m+0x3c),params=[],tex={})
            if P is not None:
                r['ntex']=s.u8(P+1); ne=s.u16(P+4)
                for e in range(ne):
                    ident,info=struct.unpack_from('<II',s.d,P+8+8*e)
                    r['params'].append((ident,info))
                    if info&3==0 and tex is not None:
                        slot=(info>>2)&0xff
                        T=s.u64(tex+8*slot)
                        try:
                            To=s.p(T); 
                            if To is None: r['tex'][ident]=None; continue
                            R=s.p(s.u64(To+0x30)); 
                            r['tex'][ident]=(s.u32(R+0x10),s.u64(R+8)) if R is not None else ('noR',s.u64(To+0x10))
                        except Exception as ex: r['tex'][ident]=('?',T)
            s.mats.append(r)
    def lods(s):
        s.lod=[]
        for L in range(4):
            v=s.p(s.u64(s.draw+0x50+8*L))
            if v is None: s.lod.append([]); continue
            ma=s.p(s.u64(v)); n=s.u16(v+8); geos=[]
            for mi in range(n):
                M=s.p(s.u64(ma+8*mi)); ga=s.p(s.u64(M+8)); gn=s.u16(M+0x10); si=s.p(s.u64(M+0x20))
                for gi in range(gn):
                    geos.append(s.geom(s.p(s.u64(ga+8*gi)),s.u16(si+2*gi),mi,gi,M))
            s.lod.append(geos)
    def geom(s,G,mat,mi,gi,M):
        vb=s.p(s.u64(G+0x68)); ml=s.p(s.u64(G+0x40)); mb=s.p(s.u64(ml+0x18))
        st={}
        for i in range(16):
            w=s.u32(vb+4*i)
            if w: st[i]=(2*(w>>8),w&0xff)
        return dict(off=G,mat=mat,model=mi,geo=gi,vb=vb,mb=mb,streams=st,words=s.u32(G+0x58),org=s.f(vb+0x60,3),sel=s.u32(vb+0x6c),scale=s.f(vb+0x70,3),tail=s.f(vb+0x7c)[0],M=M)

SEM={0:'pos',4:'nrm',9:'tan',11:'tan',16:'bw0',17:'bw1',20:'bi0',21:'bi1',24:'c24',25:'c25',26:'c26',28:'uv28',29:'uv29',30:'uv30',31:'uv31',33:'x33'}
def decode(s,g):
    """dict of numpy arrays: pos nrm tris bone c24 c25 uv28..31 + present slots"""
    G=g['off']; v=s.p(s.u64(G+8)); lay=s.p(s.u64(v+0x40)); vb=g['vb']
    off=struct.unpack_from('<52I',s.d,lay); sz=s.d[lay+0xd0:lay+0xd0+52]; fm=s.d[lay+0x104:lay+0x104+52]
    slots={i:(off[i],sz[i],fm[i]) for i in range(52) if sz[i] or fm[i]}
    ml=s.p(s.u64(G+0x40)); mb=s.p(s.u64(s.p(s.u64(ml))+0x18)); mblen=s.u32(s.p(s.u64(ml))+8)*4
    nm,ntri,nref=s.u16(mb),s.u32(mb+4),s.u32(mb+8)
    d=np.frombuffer(s.d,np.uint8)
    rec=d[mb+12:mb+12+16*nm].view('<u2').reshape(-1,8) if (mb+12)%2==0 else None
    rec=np.frombuffer(s.d,'<u2',8*nm,mb+12).reshape(-1,8)
    to=mb+12+16*nm; T=np.frombuffer(s.d,'<u4',ntri,to)
    ro=to+4*ntri
    refs=np.frombuffer(s.d,'<u2',nref,ro).astype(np.int64)
    first=rec[:,2].astype(np.int64)+0
    # unwrap 16-bit starts
    cnt=(rec[:,0]&127).astype(np.int64)+1
    fr=np.zeros(nm,np.int64); prev=0; w=0
    for i in range(nm):
        x=int(first[i])+w
        while x<prev: x+=65536; w+=65536
        fr[i]=x; prev=x
    midx=(T>>21).astype(np.int64)
    # meshlet number may wrap at 2048
    w=0; 
    if nm>2048:
        jumps=np.where(np.diff(midx)<0)[0]; add=np.zeros(len(midx),np.int64)
        for j in jumps: add[j+1:]+=2048
        midx=midx+add
    base=fr[midx]
    tris=np.stack([refs[base+((T>>s_)&127)] for s_ in (0,7,14)],1)
    # vertex count from stream spacing
    keys=sorted(slots,key=lambda k:slots[k][0]); 
    total=s.u32(v+8)*4-slots[keys[0]][0]; stride=sum(slots[k][1] for k in slots)
    n=total//stride
    out=dict(n=n,tris=tris,slots=slots,nm=nm)
    o,z_,f=slots[0]
    if z_==8:
        w=np.frombuffer(s.d,'<u8',n,vb+o); A=(w>>8)&0xffffff; B=((w>>32)&0xffff)<<8|(w&0xff); C=w>>48
        org=np.array(g['org']); sc=np.array(g['scale'])
        a=[A,B,C]; sel=g['sel']; order={0:(2,1,0),1:(1,2,0),2:(0,1,2)}[sel]
        P=np.stack([a[order[k]].astype(np.float64)*sc[order[k]]+org[order[k]] for k in range(3)],1)
    else: P=np.frombuffer(s.d,'<f4',n*3,vb+o).reshape(-1,3).astype(float)
    out['pos']=P
    if 4 in slots:
        w=np.frombuffer(s.d,'<u4',n,vb+slots[4][0]); hi=(w>>31)==1
        x=np.where(hi,(w&1023)/1023*2-1,(w&255)/255*2-1); y=np.where(hi,((w>>10)&1023)/1023*2-1,((w>>8)&255)/255*2-1)
        z=1-abs(x)-abs(y); t=np.clip(-z,0,None); x2=x-np.sign(x)*t; y2=y-np.sign(y)*t
        N=np.stack([x2,y2,z],1); N/=np.linalg.norm(N,axis=1)[:,None]+1e-12; out['nrm']=N
    if 20 in slots:
        o,z_,f=slots[20]
        if z_==1: out['bone']=np.frombuffer(s.d,'u1',n,vb+o).astype(int)
        elif z_==2: out['bone']=np.frombuffer(s.d,'<u2',n,vb+o).astype(int)
        elif z_==4: out['bone']=np.frombuffer(s.d,'u1',n*4,vb+o).reshape(-1,4)[:,0].astype(int); out['weighted']=1
        elif z_==8: out['bone']=np.frombuffer(s.d,'<u2',n*4,vb+o).reshape(-1,4)[:,0].astype(int); out['weighted']=1
    for k in (24,25,26):
        if k in slots: out['c%d'%k]=np.frombuffer(s.d,'u1',n*4,vb+slots[k][0]).reshape(-1,4)
    for k in (28,29,30,31):
        if k in slots:
            o,z_,f=slots[k]
            out['uv%d'%k]=np.frombuffer(s.d,'<i2',n*2,vb+o).reshape(-1,2)/8192. if z_==4 else np.frombuffer(s.d,'<f4',n*2,vb+o).reshape(-1,2)
    if 33 in slots: out['x33']=np.frombuffer(s.d,'<u4',n*2,vb+slots[33][0]).reshape(-1,2)
    return out
def joaat(t):
    h=0
    for c in t.lower().encode():
        h=(h+c)&0xffffffff; h=(h+(h<<10))&0xffffffff; h^=h>>6
    h=(h+(h<<3))&0xffffffff; h^=h>>11; return (h+(h<<15))&0xffffffff
