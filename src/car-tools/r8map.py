"""Give every R8 piece a car part, a surface, a donor bone and a to-do. usage: r8map.py model.obj out.json preview.glb"""
import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from glb import write_glb; from obj import load
V,VT,VN,G=load(sys.argv[1]); X=np.stack([-V[:,0],V[:,2],V[:,1]],1); N=np.stack([-VN[:,0],VN[:,2],VN[:,1]],1)
def lab(keys):
    _,inv=np.unique(keys,axis=0,return_inverse=True); inv=inv.reshape(-1,3); l=np.arange(inv.max()+1)
    while True:
        m=l[inv].min(1); n=l.copy()
        for k in range(3): np.minimum.at(n,inv[:,k],m)
        n=n[n]
        if (n==l).all(): return l[inv[:,0]]
        l=n
pos=lambda T:np.round(X[T].reshape(-1,3)*2000).astype(np.int64)
posn=lambda T:np.concatenate([pos(T),np.round(N[T].reshape(-1,3)*50).astype(np.int64)],1)
# surface: name, shown colour, where the choice comes from
S={'00':('car paint',(.6,.6,.62),'opel'),'09':('smooth black plastic',(.03,.03,.03),'opel'),'2c':('cabin plastic',(.12,.12,.5),'opel'),'b4':('dashboard',(.15,.5,1),'opel'),'b5':('steering wheel leather',(.8,0,0),'opel'),
'ba':('seat cloth',(0,.7,.1),'opel'),'31':('carpet',(.4,.2,.05),'opel'),'08':('engine castings',(1,.45,.05),'opel'),'1f':('bare metal',(.9,.9,.1),'opel'),'0b':('chrome',(1,0,1),'opel'),'17':('lamp reflector',(.7,.7,.75),'opel'),
'22':('door mirror',(0,1,1),'opel'),'ab':('cabin mirror',(0,1,.6),'opel'),'0f':('exhaust pipe',(.6,.3,.9),'docs'),'lamp-clear':('lamp glass, tint 02',(.9,.95,1),'opel'),'lamp-red':('lamp glass, tint 0e',(1,.05,.05),'opel'),'glass':('window glass',(.3,.6,.6),'opel'),'-':('not used',(1,1,1),'')}
B='body';SH={'lamp-clear':'389206d1','lamp-red':'389206d1','glass':'fa9cc069','17':'03b27476'}
side=lambda c:'dside' if c[0]<0 else 'pside'
door=lambda c:'door_%s_f'%side(c)
ENG='donor engine lid bone'; HOOD='donor front lid bone'
def rule(g,m,c,lo,hi,a,nz):
    """-> object, surface, bone, note"""
    x,y,z=c; ax=abs(x); LR='left' if x<0 else 'right'
    if g.startswith(('Wheel_','Caliper')) or m=='rim_nakleika': return 'wheels','-','donor wheels','Keep in the .glb so the converter can size the car. The game car\'s wheels replace them.'
    if g=='Paint': return 'hood','00',HOOD,'Outer skin'
    if g=='Paint001':
        if a>2.5: return 'body_rear','00','bodyshell','Right door is cut out of this piece'
        if a>1 and x<-.6: return 'door_left','00',door(c),''
        if y>.8 and nz<-.5 and z>.55 and a>.5: return 'hood','00',HOOD,'Inner skin (faces down)'
        if y>.8 and z>.68 and ax<.5: return 'hood','00',HOOD,'Inner skin, small panels'
        if -1.7<y<-.6 and ax<.28: return 'engine_lid','00',ENG,'Centre panel'
        if y<-1.8 and z>.75: return 'body_rear','00','bodyshell','Lip under the spoiler'
        if y<-.4 and z>.84: return 'engine_lid','00',ENG,'Frame round the lid; check on photos what opens'
        if ax>.78 and .1<y<.86 and z>.25 and a<.02 or (ax>.78 and -.45<y<-.28): return 'door_hinges_%s'%LR,'00','bodyshell','Hinges, strikers and small painted parts at the door'
        if y>.8: return 'body_front','00','bodyshell','Front bumper and wings'
        return 'body_sills' if z<.35 else 'body_small','00','bodyshell',''
    if g=='Carbon002':
        if ax>.8 and y>.45 and z>.84: return 'mirror_%s'%LR,'09',door(c),'Mirror shell'
        if -1.8<y<-.6 and z>.88: return 'engine_lid','09',ENG,'Louvre frame'
        n='spoiler' if y<-1.7 and z>.7 else 'diffuser' if y<-1.7 else 'splitter' if y>1.5 else 'side_blade' if z>.4 else 'sills'
        return n,'09','bodyshell','Was carbon pattern; gloss black like the Opel\'s trim'
    if g=='Base':
        if a>5: return 'underbody','09','chassis','Floor and wheel arches'
        if -.7<y<-.4 and z>.88: return 'cabin_trim','09','chassis',''
        return 'inner_backing','09','chassis','Closes gaps behind panels'
    if g in('Glass001','GlassInside','Window'):
        if a<.01: return 'cabin_trim','09','interior','Small gauge or vent cover'
        return 'windscreen','glass','windscreen','Outer pane' if g=='Glass001' else 'Inner pane: drop it if the donor glass is drawn from both sides'
    if g=='InteriorEmissive002': return 'dash_cluster','-','','Clear cover over the dials: leave out (it would hide geometry dials)'
    if g=='Glass002':
        if z>.8: return 'mirror_indicator_%s'%LR,'lamp-clear',door(c),'Needs its own indicator bone if the donor has one'
        if y>1: return 'headlight_glass_%s'%LR,'lamp-clear','headlight_%s_glass'%('l' if x<0 else 'r'),''
        if ax<.3: return 'platelight_glass','lamp-clear','platelight_*_glass',''
        return 'reversinglight_glass_%s'%LR,'lamp-clear','reversinglight_%s_glass'%('l' if x<0 else 'r'),'Clear strip under the tail lamp'
    if g=='Glass': return ('brakelight_middle_glass','lamp-red','donor middle brake light glass','') if ax<.1 else ('taillight_glass_%s'%LR,'lamp-red','taillight_%s_glass'%('l' if x<0 else 'r'),'Split off the brake and indicator areas onto their own *_glass bones')
    if m=='CSR2_Light':
        if y>1: return 'headlight_%s'%LR,'17' if z>0 else '09','headlight_%s'%('l' if x<0 else 'r'),'Reflectors; dark housing pieces go to 09, daytime strip to bulb 07'
        if z>.83 and ax<.35: return 'brakelight_middle','17','donor middle brake light',''
        if ax>.8 and y>.4: return 'mirror_indicator_%s'%LR,'17',door(c),''
        if ax<.3: return 'platelight','17','platelight_*',''
        return 'taillight_%s'%LR,'17','taillight_%s'%('l' if x<0 else 'r'),'Reflectors and light bars; add bulb pieces (07)'
    if m=='mirrors': return ('mirror_cabin','ab','interior','') if ax<.3 else ('mirror_%s'%LR,'22',door(c),'Glass')
    if g=='Badge001':
        if a>.01: return 'fuel_cap','1f','bodyshell',''
        if y>2 and ax<.12: return 'badge_rings_front','1f',HOOD,'Already real geometry'
        if y<-2 and ax<.12: return 'badge_rings_rear','1f','bodyshell','Already real geometry'
        if y>2: return 'badge_r8_front','1f','bodyshell','Lettering is a picture: model it (red part in lamp-red)'
        if y<-2: return 'badge_r8_rear','1f','bodyshell','Lettering is a picture: model it'
        if .4<y<.6: return 'badge_dash','1f','interior','"quattro" plate on the dash is a picture: model it'
        return 'badge_v10_%s'%LR,'1f',HOOD,'Sits on the hood panel. Lettering is a picture: model it'
    if g=='Badge': return 'steering_wheel','1f','steeringwheel','Wheel badge is a picture: model it'
    if g=='Textured': return 'grille_rear','09','bodyshell','Real honeycomb geometry: 18,913 triangles, thin it for far models'
    if g in('Grille1','Grille2','Grille6','Grille7'):
        if g=='Grille2' and z>.85: return 'engine_lid','09',ENG,'Mesh is a picture: model the holes or leave solid black'
        if y>1.2 and z>.5: return 'front_boot','09','chassis','Mesh is a picture: solid black will do'
        return 'grille_fill','09','bodyshell','Mesh is a picture: model it, or solid black in deep openings'
    if g=='Grille3': 
        if y<-1: return 'badge_plate_rear','09','bodyshell','Plate area; the donor plate goes here'
        return 'sill_badge_%s'%LR,'1f','bodyshell','R8 lettering on the door sill is a picture: model it'
    if g=='Grille4': return ('grille_fill','09','chassis','') if ax<.3 else ('speaker_%s'%LR,'2c',door(c) if ax>.62 else 'interior','Speaker holes are a picture: plain plastic will do')
    if g=='Grille5': return 'exhaust_silencer','0f','chassis','Silencer and pipes'
    if g.startswith('wiper'): return 'wiper_%s'%('left' if g[-1]=='L' else 'right'),'09','wiper_arm_* / wiper_blade_*','Split arm from blade'
    if g=='SeatBelt': return 'seatbelts','ba','interior',''
    if g=='Coloured003':
        if ax>.55 and ax<.7 and -.45<y<0: return 'seatbelts','ba','interior',''
        if a>3: return 'engine_bay','09','chassis','Tub round the engine'
        if ax<.6 and -1.4<y<-.6 and z>.93: return 'engine_lid','09',ENG,'Louvres'
        if a>1: return 'diffuser','09','bodyshell',''
        if ax>.22 and -1.8<y<-1.2 and z>.885: return 'engine_lid','09',ENG,'Rims of the louvre openings'
        if -.75<y<-.4 and z>.85: return 'cabin_trim','09','chassis','Edge behind the seats'
        if ax<.6 and -1.8<y<-.55 and z>.38: return ('engine_lid','09',ENG,'Air duct under the louvres') if z>.8 and ax>.3 and a>.15 else ('engine','08','chassis','Engine: covers can go to 2c, braces and screws to 1f by hand')
        if y<-1.7 and z<.42 and ax>.55 : return 'exhaust_tips','0f','bodyshell','Try 0b (chrome) or 09 (black) for the look you want'
        if y<-1.8: return 'rear_trim','09','bodyshell',''
        if y>2 and ax<.5: return 'grille_front','09','bodyshell','Real honeycomb geometry: 14,528 triangles'
        if y>1.7 and z<.5: return 'intakes_front','09','bodyshell',''
        if y>1.2: return 'front_boot','09','chassis','Latches, caps and seals'
        if ax>.8 and z>.8 and y>.4: return 'mirror_%s'%LR,'09',door(c),''
        if ax<.79 and z>.79 and .2<y<1.3: return 'windscreen_frame','09','chassis',''
        if ax>.6 and -.5<y<.87: return 'door_trim_%s'%LR,'09',door(c),'Seals and handle parts; check which belong to the body'
        return 'cabin_trim','09','chassis',''
    if g=='Interior010':
        if a>5: return 'cabin_tub','2c','interior','One piece: split off the dash (b4), floor (31) and front pillars'
        if y>1.3 and a>1.4: return 'front_boot','31','chassis','Luggage tub'
        if y>1.0 and z>.45 or y>1.3: return 'front_boot','2c','chassis','Cover round the luggage tub, seals and straps' 
        if a>.5 or (ax<.65 and y<-.2 and z>.6 and ax>.1): return 'seats','ba','interior','Leather in the real car: try 2a or 2e (named leather in the docs)'
        if a>.4 or (a>.2 and z<.25): return 'floor','31','interior',''
        if z>.68 and x<-.1 and y>.5 and a>.2: return 'dashboard','b4','interior','Hood over the dials'
        if ax>.66 and a>.02: return 'door_seals','09','chassis',''
        return 'cabin_small_parts','2c','interior','Switches, knobs, vents, pedals'
    if g in('Interior002','Interior003','Interior004','InteriorTillingColourZone','Interior006','InteriorTilling'):
        if ax>.62: return 'door_card_%s'%LR,'ba' if g=='Interior002' and a>.2 else '2c',door(c),'Insert, like the Opel\'s cloth door panel' if a>.2 else ''
        if y>.48 : return 'dash_strips','1f' if g=='Interior006' else '2c','interior',''
        if ax<.12 : return 'console','2c','interior',''
        if g in('Interior004','Interior003','Interior006'): return 'seats','2c','interior','Side bolsters and piping, plain like the Opel\'s'
        return 'seats','ba','interior','Leather in the real car: try 2a or 2e (named leather in the docs)'
    if g=='Interior':
        if ax<.62: return 'seats','2c','interior','Side trim'
        if .45<y<.66 and z>.7: return 'dash_vents','2c','interior','Side vents; check if they move with the door'
        return 'door_card_%s'%LR,'2c',door(c),''
    if g in('Interior009',): return ('door_card_%s'%LR,'1f',door(c),'Thin bright strip') if ax>.58 and -.35<y<.8 and z>.6 and a>.005 else ('cabin_edges','09','interior','Floor-mat edges, dash strip, screws')
    if g in('Interior008',): return 'pedals_icons','2c','interior','Pedals, and button icons that are pictures: model the few that show'
    if g=='InteriorEmissive001': return 'button_icons','lamp-red','interior','Icons are pictures: model the few that show, drop the rest'
    if g in('InteriorEmissive','Interior002.001','Box001'): return 'dash_cluster','09','interior','Digital dial picture: black panel plus modelled numbers and needles'
    if g=='Carbon1': return ('dashboard','09','interior','Carbon trim') if y>.5 else ('console','09','interior','Carbon trim')
    if g=='Object007': return 'cabin_small_parts','09','interior','Vent backs'
    if g=='STEER_HR.001': return 'steering_wheel','b5','steeringwheel','Rim'
    if g=='Interior007': return 'steering_wheel','b5' if a>.03 else '2c','steeringwheel','Hub, spokes, paddles'
    if g in('Interior001','Interior005'): return 'steering_wheel','1f','steeringwheel','Bright trim'
    if g in('Object003','Object004','Object008'): return 'steering_wheel','1f','steeringwheel','Button icons are pictures: model or drop'
    raise SystemExit('no rule for %s %s'%(g,m))
out=[];PARTS=[];prims=[];mats=[];mi={};P=X-[0,0,.52]; tot=0
def mat(s):
    if s not in mi: mi[s]=len(mats); mats.append(dict(name=s+' '+S[s][0],doubleSided=True,pbrMetallicRoughness=dict(baseColorFactor=[*S[s][1],1],metallicFactor=0,roughnessFactor=.6)))
    return mi[s]
kept=[g for g in G if not(g[0].endswith('-1') or g[0]=='Object003.001')]; drop=[g for g in G if g[0].endswith('-1') or g[0]=='Object003.001']
for n,m,f in kept:
    T=f[:,:,0]-1; c=lab(pos(T)); ar=np.linalg.norm(np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]]),axis=1)/2; parts=[np.flatnonzero(c==u) for u in np.unique(c)]
    if n=='Paint001': # the front piece splits into bumper and hood lining once smoothing seams count as edges
        big=[p for p in parts if 2<ar[p].sum()<3 and X[T[p]].reshape(-1,3)[:,1].mean()>.8]; assert len(big)==1
        parts=[p for p in parts if p is not big[0]]; c2=lab(posn(T[big[0]])); parts+=[big[0][c2==u] for u in np.unique(c2)]
        L=[p for p in parts if len(p)==1438][0]; rear=max(parts,key=len); K={tuple(np.round((q*[-1,1,1])*500).astype(int)) for q in X[T[L]].reshape(-1,3)}
        near=lambda q:any((q[0]+a,q[1]+b,q[2]+e) in K for a in(-1,0,1) for b in(-1,0,1) for e in(-1,0,1))
        cx=X[T].mean(1)[:,0]; hit=np.array([cx[t]>.68 and all(near(tuple(np.round(X[v]*500).astype(int))) for v in T[t]) for t in rear]); R=rear[hit]; assert len(R)==1438
        parts=[p for p in parts if p is not rear]+[rear[~hit]]; right=R
    rows={}
    for p in parts:
        q=X[T[p]].reshape(-1,3); lo,hi=q.min(0),q.max(0); a=float(ar[p].sum()); nz=float((N[T[p]].mean(1)[:,2]*ar[p]).sum()/max(a,1e-9))
        rows.setdefault(rule(n,m,(lo+hi)/2,lo,hi,a,nz),[]).append(p)
    if n=='Paint001': rows.setdefault(('door_right','00','door_pside_f','Cut from the rear body: all 1,438 triangles found by mirroring the left door'),[]).append(right)
    for (o,s,b,note),ps in rows.items():
        p=np.concatenate(ps); q=X[T[p]].reshape(-1,3); tot+=len(p)
        out.append(dict(part=o,r8_group=n,r8_material=m,surface=s,surface_name=S[s][0],surface_from=S[s][2],shader=SH.get(s,'' if s=='-' else '4aa38282'),bone=b,pieces=len(ps),triangles=int(len(p)),area_m2=round(float(ar[p].sum()),4),box_min=q.min(0).round(2).tolist(),box_max=q.max(0).round(2).tolist(),note=note))
        PARTS.append((o,n,m,s,b,T[p]))
        if s!='-': prims.append((o+'|'+n+'|'+s,P,N,None,T[p],mat(s)))
want=sum(len(g[2]) for g in kept); assert tot==want,(tot,want); assert {r['r8_group'] for r in out}=={g[0] for g in kept}
out.sort(key=lambda r:(r['part'],r['r8_group']))
json.dump(dict(source='rz_audi_r8_spyder_2021.obj',axes='X right (left is negative), Y forward, Z up from the ground, metres',kept_groups=len(kept),dropped_groups=[g[0] for g in drop],kept_triangles=want,rows=out),open(sys.argv[2],'w'),indent=1)
write_glb(sys.argv[3],prims,mats)
print('groups',len(kept),'dropped',len(drop),'triangles',want,'rows',len(out),'parts',len({r['part'] for r in out}))
from collections import defaultdict
d=defaultdict(lambda:[0,0.,set(),set()])
for r in out: e=d[r['part']]; e[0]+=r['triangles']; e[1]+=r['area_m2']; e[2].add(r['surface']); e[3].add(r['bone'])
for k,e in sorted(d.items()): print('%-26s t%6d a%6.2f  %-14s %s'%(k,e[0],e[1],','.join(sorted(e[2])),', '.join(sorted(e[3]))))
