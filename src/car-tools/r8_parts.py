"""Step 1 of the R8: every part in the Comet's place, with its surface and bone. Writes parts.pkl.

  python -I r8_parts.py <first R8 .obj> <combined.glb from r8_combine.py> <comet7_hi.zft> <virt> <out folder> [<car.pkl from beamng.py>]

With car.pkl the car is the BeamNG R8 Spyder. The first R8 then only gives what that one lacks (grilles as real shapes, luggage
tub, cabin mirror, plate lamp). Without it, the car is the first R8. The soft top, door windows and rear window come from the second.
"""
import collections, contextlib, io, os, pickle, runpy, sys; sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from zft_write import *; from roof_clip import Glb, geometry, Q
obj, combo, comet, virt, out = sys.argv[1:6]; bng = sys.argv[6] if len(sys.argv) > 6 else None; os.makedirs(out, exist_ok=True); sys.argv = ['r8map', obj, os.path.join(out, 'map.json'), os.path.join(out, 'map.glb')]
with contextlib.redirect_stdout(io.StringIO()): R = runpy.run_path(os.path.join(HERE, 'r8map.py'))
X, N, lab = R['X'] - [0, .028, .409], R['N'], R['lab']; z = Zft(comet, int(virt)); nm = [b['name'] for b in z.bones]; ix = nm.index; P = []
def put(kind, surf, bone, pos, nrm, tris, tag, w=None):
    """kind: paint, trim, cabin, bay (engine and luggage tub), lamp, emit, lglass (surf = tint and lamp type), window"""
    tris = np.asarray(tris); a = np.linalg.norm(np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]), axis=1); tris = tris[a > 1e-10]
    if not len(tris): return
    u, i = np.unique(tris, return_inverse=True); p, n = pos[u], nrm[u]; n = n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12); P.append(dict(kind=kind, surf=surf, bone=bone if isinstance(bone, np.ndarray) else ix(bone), pos=p, nrm=n, tris=i.reshape(-1, 3), tag=tag, w=w))
def corners(T, V=X, W=N): return V[T].reshape(-1, 3), W[T].reshape(-1, 3), np.arange(3 * len(T)).reshape(-1, 3)
def clip(p, n, axis, d):
    """triangle soup cut by the plane p.axis = d -> (below, above)"""
    o = ([], []); s = (p @ axis - d)
    for q, m, e in zip(p.reshape(-1, 3, 3), n.reshape(-1, 3, 3), s.reshape(-1, 3)):
        for k, g in ((0, -1), (1, 1)):
            r = []
            for i in range(3):
                j = (i + 1) % 3
                if g * e[i] >= 0: r.append((q[i], m[i]))
                if e[i] * e[j] < 0: t = e[i] / (e[i] - e[j]); r.append((q[i] + (q[j] - q[i]) * t, m[i] + (m[j] - m[i]) * t))
            for i in range(1, len(r) - 1): o[k].extend((r[0], r[i], r[i + 1]))
    return [(np.array([a for a, _ in x]).reshape(-1, 3), np.array([b for _, b in x]).reshape(-1, 3)) for x in o]

# ---- the first R8. The map's normals come from the obj, where one point can have several, so work with corners
F = {}
for n, m, f in R['kept']: F[n] = f
def nrm_of(group, T):
    """corner normals for triangles of a group (the map only keeps the position numbers)"""
    if group not in cache: f = F[group]; cache[group] = {tuple(t): k for k, t in enumerate((f[:, :, 0] - 1).tolist())}
    f = F[group]; k = [cache[group][tuple(t)] for t in T.tolist()]; return N[f[k][:, :, 2] - 1].reshape(-1, 3)
cache = {}; lamps = collections.defaultdict(list); side = lambda x: 'l' if x < 0 else 'r'
SURF = dict(seats={'ba': '2e', '2c': '2f'}, door_card_left={'ba': '2e'}, door_card_right={'ba': '2e'}, steering_wheel={'b5': '2a'}, dashboard={'b4': '37'})
CABIN = {'interior', 'steeringwheel', 'steeringcolumn'}
for o, g, m, s, b, T in R['PARTS']:
    p, T2 = X[T].reshape(-1, 3), np.arange(3 * len(T)).reshape(-1, 3); n = nrm_of(g, T); c = p.reshape(-1, 3, 3).mean(1)
    if (np.cross(p[1::3] - p[::3], p[2::3] - p[::3]) * n.reshape(-1, 3, 3).sum(1)).sum(1).mean() < 0: T2 = T2[:, ::-1]
    s = SURF.get(o, {}).get(s, s); bone = {'donor front lid bone': 'boot_mesh', 'donor engine lid bone': 'roof_cover', 'wiper_arm_* / wiper_blade_*': 'wiper_arm_lf' if 'left' in o else 'wiper_arm_rf'}.get(b, b)
    L = o.startswith(('headlight', 'taillight', 'reversing', 'brakelight', 'platelight', 'mirror_indicator')); glass = 'glass' in o or m == 'GlassClear'
    if o == 'windscreen':
        put('window', 'windscreen', 'windscreen', p, n, T2, o); continue
    if o.startswith('button_icons') or s == '-' or not b: continue   # pictures, and the clear cover over the dials
    if L and glass:
        for sd in (-1, 1):
            k = c[:, 0] * sd > 0
            if not k.any(): continue
            q = side(sd); red = s == 'lamp-red'
            if o.startswith('headlight'): bn, ty = f'headlight_{q}_glass', 4
            elif o.startswith('taillight'): bn, ty = 'taillight_m_glass', 5
            elif o.startswith('reversing'): bn, ty = f'reversinglight_{q}_glass', 5
            elif o.startswith('brakelight'): bn, ty = f'brakelight_{q}', 5
            elif o.startswith('platelight'): bn, ty = 'platelight_glass', 5
            else: bn, ty = 'mirror_' + q, 6
            put('lglass', (14 if red else 2, ty), bn, p, n, T2[k], o)
        continue
    if L:
        l = lab(np.round(p.reshape(-1, 3) * 4000).astype(np.int64)[T2].reshape(-1, 3))
        for u in np.unique(l):
            t = T2[l == u]; q = p[t].reshape(-1, 3); cx = q[:, 0].mean(); sd = side(cx); lo, hi = q.min(0), q.max(0); nt = len(t); y = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]); y /= np.linalg.norm(y, axis=1)[:, None] + 1e-20; e = None; s2 = '17'
            if o.startswith('headlight'):
                case = f'headlightcase_{sd}f'
                if g == 'Light001':           # the daytime strip: every third centimetre is the indicator
                    a, b_, _ = p[t].reshape(-1, 3), n[t].reshape(-1, 3), 0; ax = np.array([1. if sd == 'l' else -1., 0, -1.]); v = a @ ax; cuts = np.arange(v.min(), v.max(), .010)[1:]; rest = (a, b_); bars = []
                    for d in cuts:
                        if len(rest[0]): low, rest = clip(*rest, ax, d); bars.append(low)
                    bars.append(rest)
                    for i, (a, b_) in enumerate(bars):
                        if len(a): put('emit', 'ff', (f'indicator_{sd}f' if i % 3 == 2 else f'drlight_{sd}f'), a, b_, np.arange(len(a)).reshape(-1, 3), o)
                    lamps[f'drlight_{sd}f'].append(q); lamps[f'indicator_{sd}f'].append(q); continue
                if g == 'Light': put('emit', 'ff', f'headlight_{sd}', p, n, t, o); lamps[f'headlight_{sd}'].append(q); continue
                if nt in (36, 150):           # the three small projectors: what faces forward shines
                    f = y[:, 1] > .72; put('emit', 'ff', f'headlight_hi_{sd}', p, n, t[f], o); lamps[f'headlight_hi_{sd}'].append(p[t[f]].reshape(-1, 3)); put('lamp', '17', case, p, n, t[~f], o); continue
                s2 = '09' if nt == 2257 else '0b' if nt == 480 else '17'; put('lamp', s2, case, p, n, t, o); continue
            if o.startswith('taillight'):
                if g == 'Light002': e = 'taillight_m'
                elif g == 'Light004': e = f'brakelight_{sd}' if nt == 12 else f'indicator_{sd}r'
                elif nt == 178: e = f'reversinglight_{sd}'
                else: s2 = {37: '09', 429: '09', 739: '0b'}.get(nt, '17')
            elif o.startswith('brakelight'): e = f'brakelight_{sd}'
            elif o.startswith('platelight'): e = 'platelight'
            else: e = f'indicator_{sd}m'       # the strips in the door mirrors
            if o.startswith('brakelight'):
                for f, h in ((c[l == u][:, 0] < 0, 'l'), (c[l == u][:, 0] >= 0, 'r')): f.any() and put('emit', 'ff', 'brakelight_' + h, p, n, t[f], o)
            elif e: put('emit', 'ff', e, p, n, t, o); lamps[e].append(q)
            else: put('lamp', s2, 'bodyshell', p, n, t, o)
        continue
    if o.startswith('mirror_') and o != 'mirror_cabin': bone = ('mirrorglass_' if s == '22' else 'mirror_') + ('l' if 'left' in o else 'r')
    if o.startswith(('door_card', 'speaker')) and bone.startswith('door_'): bone = bone.replace('door_', 'doorcard_')
    kind = 'paint' if s == '00' else 'cabin' if bone in CABIN or bone.startswith('doorcard') or o in ('engine', 'engine_bay', 'front_boot', 'exhaust_silencer') else 'trim'
    if kind == 'cabin' and o in ('engine', 'engine_bay', 'front_boot', 'exhaust_silencer'): kind = 'bay'
    put(kind, s, bone, p, n, T2, o)

# ---- the BeamNG R8 in its place
def beamng(path):
    global P
    from scipy.spatial import cKDTree
    B = pickle.load(open(path, 'rb')); F = np.array([-1, -1, 1.])
    def smp(T, n):
        f = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(f, axis=1); r = np.random.default_rng(1); i = r.choice(len(T), n, p=a / a.sum()); u = r.random((n, 2)); u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u); return T[i, 0] + (T[i, 1] - T[i, 0]) * u[:, :1] + (T[i, 2] - T[i, 0]) * u[:, 1:], (f / (a[:, None] + 1e-20))[i]
    # fit it onto the first R8 by the painted panels, so that the parts from the other two match
    s, sn = smp(np.concatenate([p['pos'][p['tris']] for p in P if p['kind'] == 'paint' and 'hinge' not in p['tag']]), 250000); q, qn = smp(np.concatenate([p['pos'] for p in B if p['mat'] in ('r8_paint', 'r8') and 'int' not in p['mesh']]) * F, 120000); T = cKDTree(s); sc, mv = np.ones(3), np.array([0, -.104, -.416])
    for _ in range(80):
        d, j = T.query(q * sc + mv); w = (d < max(.004, np.quantile(d, .5) * 2.5)) & ((sn[j] * qn).sum(1) > .8)
        for c in range(3): (a, _b), *_ = np.linalg.lstsq(np.c_[q[w, c], np.ones(w.sum())], s[j[w], c], rcond=None); sc[c] = .6 * sc[c] + .4 * np.clip(a, .97, 1.03); mv[c] = (s[j[w], c] - q[w, c] * sc[c]).mean()
    d, j = T.query(q * sc + mv); k = (sn[j] * qn).sum(1) > .8; print('BeamNG car: scale', sc.round(4).tolist(), 'panels off by %.1f mm (middle), %.1f mm (95%%)' % tuple(1000 * np.quantile(d[k], [.5, .95])))
    KEEP = ('grille_front', 'grille_rear', 'grille_fill', 'front_boot', 'mirror_cabin', 'platelight', 'platelight_glass'); P = [p for p in P if p['tag'] in KEEP]; [lamps.pop(k) for k in list(lamps) if k != 'platelight']
    for p in P:
        if p['tag'] in ('grille_front', 'grille_fill') and p['pos'][:, 1].mean() > 0: p['bone'] = ix('bumper_f')
        elif p['tag'] in ('grille_rear', 'grille_fill', 'platelight_glass'): p['bone'] = ix('bumper_r') if p['kind'] != 'lglass' else p['bone']
    HIDE = ('subframe', 'lowerarm', 'upperarm', 'r8_hub', 'brakedisc', 'caliper', 'wh2', 'coilover', 'swaybar', 'tierod', 'steeringrack', 'halfshaft', 'driveshaft', 'coolant', 'diff_F', 'windshield_dmg', 'decals', 'needle', 'speedo', 'spyderUV', 'header', 'transaxle', 'transfer', 'radhose', 'radiator', 'fuel_')     # the Comet's suspension stays; the rest is pictures, or never seen
    PICTURE = ('stitch', 'intsym', 'screw', 'badge', 'quattro', 'capsule', 'doorsym', 'bumpersym', 'symemb', 'smallspec', 'r8_5')
    cabin = dict(leather2='2f', leatherdot='2e', leather='37', carpet='31', alc='25', chrome2='1f', chrome='1f', black4='2c', gauge='09', nav='09', seatbelt='ba')
    lamp = {}; signal = lambda m: m.startswith(('signalfront', 'signal_', 'r8_signal'))
    seen = set()
    for p in B:
        m, mat = p['mesh'], p['mat']; v = p['pos'] * F * sc + mv; nr = p['nrm'] * F / sc
        if any(h in m for h in HIDE) or any(h in mat for h in PICTURE) and not signal(mat) or mat == 'invis': continue
        key = (m, mat, len(v), round(float(v.sum()), 3))
        if key in seen: continue
        seen.add(key); fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        if (fn * nr.sum(1)).sum(1).mean() < 0: v, nr = v[:, ::-1], nr[:, ::-1]
        q, n = v.reshape(-1, 3), nr.reshape(-1, 3); t = np.arange(len(q)).reshape(-1, 3); c = v.mean(1); f = mat.replace('r8_', '', 1); sd = 'l' if q[:, 0].mean() < 0 else 'r'; door = 'dside' if sd == 'l' else 'pside'
        def go(kind, surf, bone, k=None, tag=m): put(kind, surf, bone, q, n, t if k is None else t[k], tag)
        if m.startswith('r8_headlight'):
            case = f'headlightcase_{sd}f'
            if mat == 'r8_glass': go('lglass', (2, 4), f'headlight_{sd}_glass')
            elif f in ('high', 'low'): e = f'headlight_{"hi_" if f == "high" else ""}{sd}'; go('emit', 'ff', e); lamps[e].append(q)
            elif f == 'drl':                     # every third centimetre is the indicator
                ax = np.array([1. if sd == 'l' else -1., 0, -1.]); s_ = q @ ax; rest = (q, n); bars = []
                for x in np.arange(s_.min(), s_.max(), .010)[1:]:
                    if len(rest[0]): low, rest = clip(*rest, ax, x); bars.append(low)
                for i, (a, b_) in enumerate(bars + [rest]):
                    if len(a): put('emit', 'ff', f'indicator_{sd}f' if i % 3 == 2 else f'drlight_{sd}f', a, b_, np.arange(len(a)).reshape(-1, 3), m)
                lamps[f'drlight_{sd}f'].append(q); lamps[f'indicator_{sd}f'].append(q)
            elif not signal(mat): go('lamp', '17' if f == 'plastic' else '09', case)
        elif m.startswith('r8_taillight') and 'framing' not in m:
            if mat == 'r8_glass': go('lglass', (2, 5), 'taillight_m_glass')
            elif f == 'taillightglass': go('lglass', (14, 5), 'taillight_m_glass')
            elif f == 'brake': go('emit', 'ff', 'brakelight_' + sd); lamps['brakelight_' + sd].append(q)
            elif f == 'lowhighrear': go('emit', 'ff', 'taillight_m'); lamps['taillight_m'].append(q)
            elif f == 'reverse': go('emit', 'ff', 'reversinglight_' + sd); lamps['reversinglight_' + sd].append(q)
            elif signal(mat): go('emit', 'ff', f'indicator_{sd}r'); lamps[f'indicator_{sd}r'].append(q)
            else: go('lamp', {'metallichighlights': '0b', 'white': '17'}.get(f, '09'), 'bodyshell')
        elif f == 'chmsl': [go('emit', 'ff', 'brakelight_' + h, k) for h, k in (('l', c[:, 0] < 0), ('r', c[:, 0] >= 0))]
        elif m.startswith('r8_mirror'):
            if signal(mat): go('emit', 'ff', f'indicator_{sd}m'); lamps[f'indicator_{sd}m'].append(q)
            elif mat == 'r8_glass': go('lglass', (2, 6), 'mirror_' + sd)
            elif mat == 'mirror': go('trim', '22', 'mirrorglass_' + sd)
            else: go('trim', '09', 'mirror_' + sd)
        elif m == 'r8_windshield': go('window', 'windscreen', 'windscreen') if mat == 'r8_glass' else None
        elif m.startswith('r8_door'):
            if f == 'paint': go('paint', '00', f'door_{door}_f')
            elif f in ('black8', 'plastic', 'black3', 'black9', 'drl', 'black5'): go('trim', '2c' if f == 'black8' else '09', f'door_{door}_f')
            elif f not in ('glass',) and mat != 'lightglass': go('cabin', {'leather': '2c', 'leather2': '2e', 'chrome2': '1f', 'chrome': '1f'}.get(f, '2c'), f'doorcard_{door}_f')
        elif m == 'r8_steering_wheel': go('cabin', {'leather2': '2a', 'steeringperf': '2a', 'chrome2': '1f'}.get(f, '2c'), 'steeringwheel', tag='steering_wheel')
        elif m.startswith('r8_seat'): go('cabin', {'leather2': '2e', 'leatherdot': '2f', 'seatbelt': 'ba'}.get(f, '2c'), 'interior', tag='seats')
        elif m in ('r8_int.001', 'SM_Body_201.mo.001', 'r8_signal', 'r8_screen', 'r8_shifter_A') or m.startswith('r8_pedals'):
            if f == 'paint': go('paint', '00', 'bodyshell'); continue
            l = lab(np.round(q * 4000).astype(np.int64)); wipe = np.zeros(len(t), int); out_ = (c[:, 2] > .40) & (c[:, 1] > .2) & ((fn * (c - [0, -.2, .3])).sum(1) > 0) if m != 'r8_screen' and f in ('black', 'carbon') else np.zeros(len(t), bool)
            if m == 'r8_int.001' and f == 'black':
                for u in np.unique(l):
                    r = v[l == u].reshape(-1, 3); lo, hi = r.min(0), r.max(0)
                    if hi[0] - lo[0] > .15 and hi[0] - lo[0] < .7 and lo[1] > .93 and hi[1] < 1.32 and lo[2] > .35: wipe[l == u] = 1 if lo[0] < -.1 else 2
            for w_, b_ in ((1, 'wiper_arm_lf'), (2, 'wiper_arm_rf')): (wipe == w_).any() and go('trim', '09', b_, wipe == w_, 'wiper')
            r = wipe == 0; go('trim', '09', 'chassis', r & out_); ext = m == 'SM_Body_201.mo.001'; go('trim' if ext else 'cabin', '09' if ext else cabin.get(f, '2c'), 'chassis' if ext else 'interior', r & ~out_)
        elif m == 'r8_hoodunder' or m == 'r8_hood' or m == 'r8_hoodblack': go('paint' if f == 'paint' else 'trim', '00' if f == 'paint' else '09', 'boot_mesh')
        elif m.startswith('SM_Trunk'): go('paint' if f == 'paint' else 'trim', '00' if f == 'paint' else '09', 'roof_cover')
        elif 'bumper' in m and 'support' not in m or m.startswith('r8_exhaust_tip'):
            if f == 'grillemain': continue                # flat pictures: the first R8's grilles are real shapes
            b_ = 'bumper_f' if q[:, 1].mean() > 0 else 'bumper_r'; go('paint' if mat in ('r8_paint', 'r8') else 'trim', '00' if mat in ('r8_paint', 'r8') else '1f' if f == 'chrome2' else '09', b_, tag='exhaust_tips' if 'exhaust' in m else m)
        elif mat == 'scintilla_engine': go('bay', '08', 'chassis')
        elif mat == 'scintilla_main' or f == 'chassis_': go('bay', '09', 'chassis')
        elif f == 'paint': go('paint', '00', 'bodyshell')
        else: go('trim', '1f' if f == 'chrome' else '09', 'bodyshell')
    # the honeycombs: the BeamNG bumpers have flat panels in the same place. Take those out and put a dark wall behind
    from scipy import ndimage as nd
    for tag, sg, bone in (('grille_front', 1, 'bumper_f'), ('grille_rear', -1, 'bumper_r')):
        T = np.concatenate([p['pos'][p['tris']] for p in P if p['tag'] == tag]); W = np.concatenate([T.reshape(-1, 3)] + [(T * np.array(w_)[None, :, None]).sum(1) for w_ in ((.5, .5, 0), (0, .5, .5), (.5, 0, .5), (1 / 3, 1 / 3, 1 / 3))]); h = .01; o = np.array([-1.1, -.5]); cell = lambda q: np.clip(((q[:, [0, 2]] - o) / h).astype(int), 0, [219, 119])
        M = np.zeros((220, 120), bool); i = cell(W); M[i[:, 0], i[:, 1]] = True; full = nd.binary_closing(np.pad(M, 8), iterations=5)[8:-8, 8:-8]; lb, cnt = nd.label(full); big = [u for u in range(1, cnt + 1) if (lb == u).sum() >= 300]; cut = nd.binary_erosion(np.isin(lb, big), iterations=1); tree = cKDTree(W[:, [0, 2]]); gone = made = 0
        for p in P:
            if p['tag'].startswith(('grille', 'platelight')) or p['kind'] != 'trim' or not isinstance(p['bone'], (int, np.integer)) or p['bone'] != ix(bone): continue
            v = p['pos'][p['tris']]; c = v.mean(1); f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); f /= np.linalg.norm(f, axis=1)[:, None] + 1e-20; j = cell(c); near = np.abs(W[tree.query(c[:, [0, 2]])[1], 1] - c[:, 1]) < .055; k = cut[j[:, 0], j[:, 1]] & near & (c[:, 2] > -.215) & (np.abs(f[:, 1]) > .5); gone += k.sum(); p['tris'] = p['tris'][~k]
        for u in big:
            m = lb == u
            k = m[i[:, 0], i[:, 1]]; A = lambda x, z_: np.c_[np.ones(len(x)), x, z_, x * x, x * z_, z_ * z_]; co, *_ = np.linalg.lstsq(A(W[k, 0], W[k, 2]), W[k, 1], rcond=None); a, b = np.nonzero(m); q = []
            for x, zz in zip(a[(a % 2 == 0) & (b % 2 == 0)], b[(a % 2 == 0) & (b % 2 == 0)]): x0, z0 = o + np.array([x, zz]) * h; q += [(x0, z0), (x0 + .02, z0), (x0 + .02, z0 + .02), (x0, z0), (x0 + .02, z0 + .02), (x0, z0 + .02)]
            q = np.array(q); y = A(q[:, 0], q[:, 1]) @ co - .05 * sg; w = np.c_[q[:, 0], y, q[:, 1]]; tr = np.arange(len(w)).reshape(-1, 3); tr = tr[:, ::-1] if sg > 0 else tr; tr = tr if (np.cross(w[tr[0, 1]] - w[tr[0, 0]], w[tr[0, 2]] - w[tr[0, 0]])[1] * sg > 0) else tr[:, ::-1]; put('trim', '09', bone, w, np.tile([0, float(sg), 0], (len(w), 1)), tr, tag + '_wall'); made += len(tr)
        print(tag, 'flat panel triangles removed', gone, 'wall triangles', made)
    P = [p for p in P if len(p['tris'])]
if bng: beamng(bng)

# ---- the second R8's soft top and glass
def skirt(p, n, T, surf, bone, down=.08):
    """a door window that goes on below the door's edge, as a real one does"""
    q = p[T].reshape(-1, 3); m = n[T].reshape(-1, 3); K, i = np.unique(np.round(q * 2000).astype(np.int64), axis=0, return_inverse=True); i = i.ravel().reshape(-1, 3); E = {}
    for t, r in enumerate(i):
        for a in range(3): E.setdefault(tuple(sorted((r[a], r[(a + 1) % 3]))), []).append((3 * t + a, 3 * t + (a + 1) % 3))
    X, Y = [q], [m]
    for e in E.values():
        if len(e) != 1: continue
        a, b = e[0]; A, B_ = q[a], q[b]
        if max(A[2], B_[2]) > .50 or abs(A[1] - B_[1]) < 1.2 * abs(A[2] - B_[2]): continue
        d = np.array([.006 * np.sign(A[0]), 0, -down]); X.append(np.array([B_, A, A + d, B_, A + d, B_ + d])); Y.append(np.array([m[b], m[a], m[a], m[b], m[a], m[b]]))
    q, m = np.concatenate(X), np.concatenate(Y); print(surf, 'window: %d triangles added below the edge, now down to %.3f' % ((len(q) - 3 * len(T)) / 3, q[:, 2].min())); put('window', surf, bone, q, m, np.arange(len(q)).reshape(-1, 3), 'door_window')
HEAD, C1, C2, SEAM = .399, .099, -.351, .05; wide = lambda y, c: np.clip((y - c) / (2 * SEAM) + .5, 0, 1)
for n, mm, p, T, J, W, I, prim in geometry(Glb(combo)):
    if not (n.startswith('softtop') or mm == 'glass'): continue
    p = p @ Q[:3, :3].T + [0, .019, .114]; c = p[T].mean(1); fn = np.cross(p[T[:, 1]] - p[T[:, 0]], p[T[:, 2]] - p[T[:, 0]])
    # smooth normals: by position, keeping edges over 40 degrees
    key = np.unique(np.round(p[T].reshape(-1, 3) * 5000).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); acc = np.zeros((key.max() + 1, 3)); np.add.at(acc, key, np.repeat(fn, 3, 0)); vn = acc[key]; vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-20; un = np.repeat(fn / (np.linalg.norm(fn, axis=1)[:, None] + 1e-20), 3, 0); hard = (vn * un).sum(1) < .77; vn[hard] = un[hard]
    q, t = p[T].reshape(-1, 3), np.arange(3 * len(T)).reshape(-1, 3)
    if n.startswith('softtop'):
        k = c[:, 1] < HEAD; (q, vn), _ = clip(q, vn, np.array([0, 1., 0]), HEAD); vn = vn / (np.linalg.norm(vn, axis=1)[:, None] + 1e-20); t = np.arange(len(q)).reshape(-1, 3); b = np.tile([ix('SoftTop_01'), ix('SoftTop_02'), ix('SoftTop_03'), ix('SoftTop_03')], (len(q), 1)); a1, a2 = wide(q[:, 1], C1), wide(q[:, 1], C2); w = np.stack([a1, a2 * (1 - a1), (1 - a1) * (1 - a2), np.zeros(len(q))], 1)
        fz = fn[k, 2] / 2; print('soft top: triangles', len(t), 'of', len(T), 'area facing up %.2f, down %.2f' % (fz[fz > 0].sum(), -fz[fz < 0].sum()))
        def cloth(pp, nn, tt, sf): u, i = np.unique(tt, return_inverse=True); P.append(dict(kind='trim', surf=sf, bone=b[u], pos=pp[u], nrm=nn[u], tris=i.reshape(-1, 3), tag='soft_top', w=w[u]))
        cloth(q, vn, t, '04'); cloth(q - vn * .005, -vn, t[:, ::-1], '25')
    else:
        l = lab(np.round(q * 2000).astype(np.int64)); k = (abs(c[:, 0]) < .45) & (abs(c[:, 1] + .643) < .02) & (c[:, 2] > .55)
        if k.any(): put('window', 'rear', 'bodyshell', q, vn, t[k], 'rear_window'); print('rear window triangles', k.sum())
        for u in np.unique(l):
            k = l == u; r = q[t[k]].reshape(-1, 3); lo, hi = r.min(0), r.max(0); m_ = (lo + hi) / 2
            if lo[2] > .4 and abs(m_[0]) > .5 and -.5 < m_[1] < .5: skirt(q, vn, t[k], 'side_' + side(m_[0]), 'window_%sf' % side(m_[0]))


# ---- where the bones have to go
def rim(q): c = (q.min(0) + q.max(0)) / 2; a = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][2]; return c, a * np.sign(a[1])
W = [x for x in P if x['tag'] == 'steering_wheel']; big = max((x for x in W if x['surf'] == '2a'), key=lambda x: np.ptp(x['pos'][:, 0])); r8c, r8a = rim(big['pos'])
d = decode(z, z.lod[0][29]); k = (d['bone'] == ix('steeringwheel')) & (d['c24'][:, 3] == 0x2a); cc, ca = rim(d['pos'][k]); print('steering wheel: R8 centre', r8c.round(3), 'Comet', cc.round(3), 'tilt apart %.1f deg' % np.degrees(np.arccos(r8a @ ca)), 'diameters', np.ptp(big['pos'][:, 0]).round(3), np.ptp(d['pos'][k][:, 0]).round(3))
v = np.cross(r8a, ca); s_, c_ = np.linalg.norm(v), r8a @ ca; K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); Rm = np.eye(3) + K + K @ K * ((1 - c_) / (s_ ** 2 + 1e-12))
for x in W: x['pos'] = (x['pos'] - r8c) @ Rm.T + r8c; x['nrm'] = x['nrm'] @ Rm.T
def height(q, sd):
    H = np.full((14, 60), np.nan)
    for a, b_, h in zip(((abs(q[:, 0]) - .23) / .02).astype(int), ((q[:, 1] + .7) / .02).astype(int), q[:, 2]):
        if 0 <= a < 14 and 0 <= b_ < 60 and not h <= H[a, b_]: H[a, b_] = h
    return H
def soup(pos, tris): e = pos[tris]; return np.concatenate([(e * np.array(w_)[None, :, None]).sum(1) for w_ in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (1 / 3, 1 / 3, 1 / 3))])
S8 = np.concatenate([soup(x['pos'], x['tris']) for x in P if x['tag'] == 'seats']); S8 = S8[S8[:, 0] < 0]; g = decode(z, z.lod[0][5]); sb = np.isin(g['bone'][g['tris'][:, 0]], [ix('seat_base_lf'), ix('seat_back_lf')]); SC = soup(g['pos'], g['tris'][sb]); best = min((np.nanmedian(abs(height(S8, 0) - height(SC + [0, dy, dz], 0))), dy, dz) for dy in np.arange(-.1, .2, .02) for dz in np.arange(-.12, .08, .01)); print('seat: Comet seat fits the R8 seat moved by Y %.2f Z %.2f, typical gap %.0f mm' % (best[1], best[2], 1000 * best[0]))
med = lambda n: np.concatenate(lamps[n]).mean(0); pos = {b['name']: None for b in z.bones}; world = np.zeros((z.nb, 3))
inv = [np.frombuffer(z.d, '<f4', 16, z.p(z.u64(z.skel + 0x30)) + 64 * i).reshape(4, 4) for i in range(z.nb)]; world = np.array([-m_[3, :3] @ np.linalg.inv(m_[:3, :3]) for m_ in inv]); at = lambda n: world[ix(n)]
rear = np.concatenate([soup(x['pos'], x['tris']) for x in P if x['kind'] in ('paint', 'trim') and x['pos'][:, 1].min() < -1.9]); sl = rear[(abs(rear[:, 0]) < .12)]; print('rear face at the middle, z: y', [(round(h, 2), round(float(sl[abs(sl[:, 2] - h) < .015][:, 1].min()), 3)) for h in np.arange(-.2, .36, .04) if (abs(sl[:, 2] - h) < .015).any()])
tips = np.concatenate([x['pos'] for x in P if x['tag'] == 'exhaust_tips']); tr = tips[(tips[:, 0] > 0) & (tips[:, 1] < -2.05)]; print('exhaust tip right', tr.min(0).round(3), tr.max(0).round(3)); tipc = (tr.min(0) + tr.max(0)) / 2
move = [('sus_mp_car_lf', (-.029, .008, 0)), ('sus_mp_car_rf', (.029, .008, 0)), ('sus_spring_std_lr', (-.053, -.218, -.001)), ('sus_spring_std_rr', (.053, -.218, -.001)), ('steer_parent', r8c - cc), ('convertible_roof', (0, .45, 0)), ('boot', (0, .057, -.044)), ('bumper_f', (0, -.12, 0) if bng else (0, -.25, -.17)),   # this hides the Comet's plate bracket in the nose
       
        ('door_droop_dside_f', (0, .115, 0)), ('door_droop_pside_f', (0, .115, 0)), ('seat_base_lf_mover', (0, best[1], best[2])), ('seat_base_rf_mover', (0, best[1], best[2])), ('wiper_arm_lf_parent', (-.08, .20, -.07)), ('wiper_arm_rf_parent', (.14, .25, -.09)),
        ('wiper_blade_lf_parent', (-.08, .20, -.07)), ('wiper_blade_rf_parent', (.14, .25, -.09))]
to = {'platelight': med('platelight'), 'taillight_m': med('taillight_m')}
for sd in 'lr':
    f = -1 if sd == 'l' else 1
    for n in (f'headlight_{sd}', f'headlight_hi_{sd}', f'drlight_{sd}f', f'indicator_{sd}f', f'indicator_{sd}m', f'indicator_{sd}r', f'reversinglight_{sd}', f'brakelight_{sd}'): to[n] = np.concatenate([np.concatenate(lamps[n])]).mean(0)
    to[f'handle_{"dside" if sd == "l" else "pside"}_f'] = np.array([f * .93, -.40, .25]); to[f'mirror_{sd}'] = np.array([f * .84, .60, .38])
to.update({'exhaust': tipc, 'exhaust_4': tipc, 'exhaust_2': tipc * [-1, 1, 1], 'exhaust_3': tipc * [-1, 1, 1], 'plate_r': np.array([0, -2.13, .18])})
pickle.dump(dict(parts=P, move=[(a, np.array(b, float)) for a, b in move], to=to, lamps={k: np.concatenate(v) for k, v in lamps.items()}), open(os.path.join(out, 'parts.pkl'), 'wb'))
t = collections.Counter(); v = collections.Counter()
for x in P: t[x['kind']] += len(x['tris']); v[x['kind']] += len(np.unique(np.round(np.c_[x['pos'] * 1e5, x['nrm'] * 500]).astype(np.int64), axis=0))
print('triangles', dict(t), sum(t.values())); print('vertices', dict(v)); used = sum(len(T) for *_, T in R['PARTS']) - 105; print('first R8 triangles in the map', used); print('lamp positions', {k: v.round(2).tolist() for k, v in to.items() if 'light' in k or 'indic' in k})
