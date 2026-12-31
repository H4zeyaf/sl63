import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from zft import *; from glb import write_glb
# usage: model_view.py car.zft <virt> out.glb [plain|surfaces] [lod]
z=Zft(sys.argv[1],int(sys.argv[2])); out=sys.argv[3]; plain=len(sys.argv)>4 and sys.argv[4]=='plain'; L=int(sys.argv[5]) if len(sys.argv)>5 else 0
C={0x00:('paint',(.6,.6,.6),.6,0),0x22:('m',(0,1,1),.5,0),0x2c:('2c',(.05,.05,.3),.6,0),0x09:('09',(.02,.02,.02),.6,0),0x08:('08',(1,.4,0),.6,0),0x1f:('1f',(1,1,0),.6,0),
0x17:('17',(.7,.7,.72),.3,0),0x0b:('0b',(1,0,1),.5,0),0x07:('07',(1,1,1),.5,0),0xba:('ba',(0,.7,.1),.8,0),0xb4:('b4',(.1,.4,1),.8,0),0xb5:('b5',(.8,0,0),.8,0),0x31:('31',(.4,.2,.05),.9,0),0xab:('ab',(0,1,.6),.5,0)}
if plain: C={0x00:('paint',(.55,.02,.02),.25,.3),0x22:('door mirror',(.8,.8,.85),.03,1),0x2c:('cabin plastic',(.05,.05,.055),.6,0),0x09:('smooth black plastic',(.03,.03,.03),.45,0),0x08:('castings',(.3,.3,.3),.5,.6),0x1f:('bare metal',(.45,.45,.47),.35,1),
0x17:('lamp reflector',(.7,.7,.72),.15,1),0x0b:('chrome',(.85,.85,.87),.05,1),0x07:('bulb',(1,.95,.7),.3,0),0xba:('seat cloth',(.12,.12,.13),.95,0),0xb4:('dashboard',(.06,.06,.065),.7,0),0xb5:('steering wheel',(.06,.05,.05),.55,0),0x31:('carpet',(.04,.04,.05),1,0),0xab:('cabin mirror',(.8,.8,.85),.03,1)}
mats=[];mi={};prims=[]
def mat(nm,col,ro,me,al=1):
    if nm not in mi:
        mi[nm]=len(mats); mats.append(dict(name=nm,pbrMetallicRoughness=dict(baseColorFactor=[*col,al],metallicFactor=me,roughnessFactor=ro),doubleSided=True,**({'alphaMode':'BLEND'} if al<1 else {})))
    return mi[nm]
for i,g in enumerate(z.lod[L]):
    a=decode(z,g)
    if a['n']<20 or len(a['tris'])<8: continue
    sh=z.mats[g['mat']]['shader']; T=a['tris']; P=a['pos']
    if sh==0xbd71bdbf: continue
    s=a['c24'][:,3] if 'c24' in a else np.zeros(a['n'],int); tint=a['c25'][:,0] if 'c25' in a else s*0; b=a.get('bone',np.zeros(a['n'],int))
    key=np.stack([s[T[:,0]],tint[T[:,0]] if sh==0x389206d1 else 0*T[:,0],b[T[:,0]]],1)
    for k in np.unique(key,axis=0):
        t=(key==k).all(1); sid=int(k[0])
        if sh==0x389206d1:
            c={2:(.9,.9,.95),10:(1,.45,.02),14:(.8,.01,.01),0:(.9,.9,.9)}.get(int(k[1]),(.5,.5,.5)); m=mat('lampglass tint %02x'%k[1],c,.05,0,.45 if k[1]!=14 else .75)
        elif sh==0xfa9cc069: m=mat('window glass',(.02,.03,.03),.02,0,.35)
        elif sh==0x4d2b05e7: m=mat('decal',(.2,.2,.2),.6,0)
        else:
            nm,c,ro,me=C.get(sid,('metal %02x'%sid,(.3,.3,.32),.4,1)); m=mat('%02x %s'%(sid,nm),c,ro,me)
        prims.append(('%s|g%02d|%08x|%02x'%(z.bones[k[2]]['name'],i,sh,sid),P,a.get('nrm'),None,T[t],m))
write_glb(out,prims,mats); print(len(prims),len(mats),out)
