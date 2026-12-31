import json,struct,numpy as np
def write_glb(path,prims,mats,extra=None):
    """prims: list of (name, pos Nx3 (z-up,-y rear), nrm or None, uv or None, tris, mat index)"""
    bin_=bytearray(); bv=[];acc=[];meshes=[];nodes=[]
    def add(arr,target,ct,ty,mm=False):
        while len(bin_)%4: bin_.append(0)
        o=len(bin_); b=arr.tobytes(); bin_.extend(b); bv.append(dict(buffer=0,byteOffset=o,byteLength=len(b),target=target))
        a=dict(bufferView=len(bv)-1,componentType=ct,count=len(arr) if ty!='SCALAR' else arr.size,type=ty)
        if mm: a['min']=arr.min(0).tolist(); a['max']=arr.max(0).tolist()
        acc.append(a); return len(acc)-1
    conv=lambda v:np.stack([v[:,0],v[:,2],-v[:,1]],1).astype('<f4')
    for name,P,N,UV,T,m in prims:
        used=np.unique(T); re=np.full(len(P),-1,np.int64); re[used]=np.arange(len(used))
        at=dict(POSITION=add(conv(P[used]),34962,5126,'VEC3',True))
        if N is not None: at['NORMAL']=add(conv(N[used]),34962,5126,'VEC3')
        if UV is not None: at['TEXCOORD_0']=add(UV[used].astype('<f4'),34962,5126,'VEC2')
        ix=add(re[T].astype('<u4').reshape(-1),34963,5125,'SCALAR')
        meshes.append(dict(name=name,primitives=[dict(attributes=at,indices=ix,material=m)])); nodes.append(dict(mesh=len(meshes)-1,name=name))
    while len(bin_)%4: bin_.append(0)
    j=dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=list(range(len(nodes))))],nodes=nodes,meshes=meshes,materials=mats,accessors=acc,bufferViews=bv,buffers=[dict(byteLength=len(bin_))])
    js=json.dumps(j).encode(); js+=b' '*(-len(js)%4)
    with open(path,'wb') as f: f.write(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(bin_))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(bin_),b'BIN\0')+bin_)
