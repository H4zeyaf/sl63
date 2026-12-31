"""Step 2 of the R8: write the three models. Needs parts.pkl from r8_parts.py and the Comet's models from pull_comet.py.

  python -I r8_build.py <parts.pkl> <folder with comet7*.zft> <out folder> <new name> [--mid-far 0.28] [--far 0.09] [--one-bone]

Writes <name>.zft, <name>_hi.zft, <name>_mid.zft and lamps.json (points of light for make_addon.py).
"""
import argparse, collections, ctypes, json, os, pickle, sys; sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np; from scipy.spatial import cKDTree; from zft_write import *; from crash_joints import follow, places, stiff; from r8_joints import rejoint; import r8_scratch, r8_grain
VIRT = {'': 681792, '_hi': 415568, '_mid': 485600}
# which donor mesh takes which kind of part. soft: takes the soft top and the Comet's suspension.
# dark: black parts, on the paint's material as in the Opel. unblend: meshes stored with one bone per vertex, only with --one-bone. keep: donor meshes that stay
PLAN = {('_hi', 0): (dict(paint=16, soft=17, dark=0, trim=1, cabin=26, lamp=2, emit=3, lglass=12, window=14, detail=22, frame=29), (1, 26), [37], 15),
        ('_mid', 0): (dict(paint=14, soft=15, dark=0, trim=1, cabin=23, lamp=2, emit=4, lglass=10, window=12, detail=20, frame=26), (1, 23), [34], 13),
        ('_mid', 1): (dict(paint=14, soft=15, dark=0, trim=1, cabin=22, lamp=2, emit=4, lglass=10, window=12, detail=20, frame=25), (22,), [33], 13),
        ('', 0): (dict(paint=0, soft=0, dark=0, trim=0, cabin=0, lamp=0, emit=0, lglass=2, window=3), (0,), [], None)}
# kind 'frame': an empty mesh of the Comet with the same layout gets the material of its mesh 'trim', the one with the game's detail sheet
def place(p):
    """the kind of mesh a part goes to"""
    if p['tag'] == 'inside_2': return 'paint'          # that mesh has room, and its pictures are plain like those of the dark one
    if p['tag'] == 'soft_top' or p['kind'] == 'engine': return 'soft'          # the V10: that mesh is half empty, and the Comet has its exhaust in it
    if p['tag'] == 'grille' or p['kind'] == 'bay' and p['surf'] == '09': return 'dark'
    return 'trim' if p['kind'] == 'bay' else p['kind']
def dents(pos, bone, names, cells, hard=None):
    """slot 33: each point's place in the Comet's cage of dent zones, chosen by the panel it is on. Points outside go to the
    nearest wall, as in the game's cars. Cabin and engine bend too. hard: joints that move as one piece, see crash_joints.stiff. Only what the Comet keeps rigid stays rigid: folding roof and its cover, steering wheel, wheels, side windows"""
    r = rigid(pos, bone); body = ('chassis', 'bodyshell', 'fuel_tank', 'engine_mesh', 'engine_belt', 'interior', 'windscreen', 'taillight', 'headlight', 'drlight', 'brakelight', 'brake_m1', 'reversing', 'platelight', 'indicator_lf', 'indicator_rf', 'indicator_lr', 'indicator_rr', 'bonnet_mesh')          # the R8's rear cover (bonnet_mesh) is much bigger than the Comet's lid, 89% of it lay outside that lid's zones
    cage = [(body, range(0, 30)), (('bumper_f',), range(50, 53)), (('bumper_r', 'splitter_r'), range(53, 56)), (('boot_mesh',), range(124, 133)), (('door_dside_f', 'doorcard_dside_f', 'doorlight_lf'), range(139, 145)), (('door_pside_f', 'doorcard_pside_f', 'doorlight_rf'), range(152, 158)), (('archliner_lf',), (30,)), (('archliner_rf',), (31,)), (('mirror_l', 'mirrorglass_l', 'indicator_lm'), (145,)), (('mirror_r', 'mirrorglass_r', 'indicator_rm'), (158,)), (('skirt_l', 'skirt_r'), range(103, 107))]
    for who, ids in cage:
        k = np.isin(bone, [i for i, n in enumerate(names) if n.startswith(who) and not n.startswith('bumper_f_')]) if who is body else np.isin(bone, [names.index(n) for n in who]); ids = [i for i in ids if i in cells]
        if hard is not None: k &= ~hard[bone]
        if not k.any(): continue
        U = np.stack([np.c_[pos[k], np.ones(k.sum())] @ cells[i] for i in ids]); out = np.abs(U - np.clip(U, 0, 1)); best = np.argmin((out ** 2).sum(2), 0); u = np.clip(U[best, np.arange(len(best))], 0, 1); r[k] = np.c_[np.array(ids)[best], np.round(u * 65535)].astype('<u2')
    return r
def cage_of(z):
    """the Comet's dent zones: for each, the map from place to its three coordinates"""
    P, X = [], []
    for g in z.lod[0]:
        m = Mesh.of(z, g)
        if 33 in m.raw and len(m.pos) > 9: P.append(m.pos); X.append(m.raw[33].copy().view('<u2').reshape(-1, 4).astype(float))
    P, X = np.concatenate(P), np.concatenate(X); o = {}
    for i in np.unique(X[X[:, 0] < 0x8000, 0]).astype(int):
        k = X[:, 0] == i; q = X[k, 1:] / 65535; inside = ((q > 0) & (q < 1)).all(1); A = np.c_[P[k][inside], np.ones(inside.sum())]
        if len(A) > 8:
            c, _, rank, _ = np.linalg.lstsq(A, q[inside], rcond=None)
            if rank == 4: o[i] = c
    return o
class Cloth:
    """the Comet's roof cloth settings laid over another roof: its texture lies flat over the top, stretched here to the new size"""
    def __init__(s, z):
        g = z.lod[0][17]; m = Mesh.of(z, g); d = decode(z, g); names = [b['name'] for b in z.bones]; soft = np.isin(m.bone, [names.index('SoftTop_0%d' % i) for i in (1, 2, 3)]); s.m = {}
        for surf in ('04', '25'):
            k = soft & (d['c24'][:, 3] == int(surf, 16)); p = d['pos'][k]; A = np.c_[p[:, :2], np.ones(len(p))]; s.m[surf] = dict(lo=p.min(0), hi=p.max(0), tree=cKDTree(p[:, :2]), c25=d['c25'][k], uv={u: np.linalg.lstsq(A, d['uv%d' % u][k].astype(float), rcond=None)[0] for u in (29, 30, 31)})
    def look(s, surf, pos, box):
        m = s.m[surf]; f = (pos[:, :2] - box[0][:2]) / (box[1] - box[0])[:2]; q = m['lo'][:2] + f * (m['hi'] - m['lo'])[:2]; A = np.c_[q, np.ones(len(q))]; r = np.median(m['c25'][m['tree'].query(q, k=12)[1]][:, :, 0], 1); c = np.tile(np.median(m['c25'], 0), (len(q), 1)); c[:, 0] = r; o = look('trim', surf); o.update({u: A @ v for u, v in m['uv'].items()}); o[25] = c; o[28] = (.003, .994); return o
# The biggest single meshes in the Opel, and the Comet's number of vertices with blended bones in one model. Not known limits, only what is
# known to work
LIMIT = dict(vertices=50106, triangles=55760, groups=521, blended=88281)
def look(kind, surf, wins=None, layer=0):
    """the same plain spots as the Opel mod: the Comet's materials use the same pictures"""
    s = int(surf, 16) if isinstance(surf, str) and len(surf) == 2 else 0; one = (255, 255, 255, 255)
    if s == 4: s = 0xd5          # 00 to 05 take the paint of a body part, 04 that of the roof: after a hard top the game gives it gloss paint and the soft top shines. d5 is black cloth of its own
    # first byte of slot 24: 0 is the paint's first layer, 254 its second. The first shows the wrap the car wears, and nearly every one spawns with a wrap in one plain
    # colour: Primary Paint then changes nothing. The second shows Primary Paint. All of the car has to be on the same one
    # the hood (01) is on the first as on the Comet: the mod shop's hood materials go there, and Primary Paint is on both. A wrap would show on it, but none is on offer
    if kind == 'paint': return {24: (0, 0, 0, 1) if s == 1 else (254, 0, 0, 0), 25: (0, 128, 128, 63), 26: one, 28: (.005, .994), 29: (.509, .304), 30: (.484, .617), 31: (.416, .749)}
    if kind == 'lamp': return {24: (0, 0, 0, s), 25: (0, 128, 128, 63), 26: (255, 255, 0, 2), 28: (.833, .692), 29: (.888, .87), 30: (0, 1), 31: (.5, 1)}
    if kind == 'detail': return {24: (0, 0, 0, s), 25: (0, 128, 128, 63), 26: one, 28: (.833, .692), 29: (.888, .87), 30: (0, 1), 31: (0, 1)}          # the mesh of the Comet's headlight casings, same plain spot as for the lamps
    if kind == 'emit': return {24: one, 25: (255, 0, 15, 15), 26: one, 28: (.624, .736), 29: (.879, .821), 30: (0, 1), 31: (0, 1)}
    if kind == 'lglass': return {24: (63, 255, surf[1], 254), 25: (surf[0], 0, 0, 0), 26: (136, 0, 128, 0), 28: (.331, .395), 29: (1.137, .934), 30: (-.069, .402), 31: (0, 1)}
    if kind == 'window': a, b = wins[surf]; return {24: a, 25: (255, 255, 0, layer), 26: b, 28: (.502, .008), 29: (.549, .42), 30: (.53, .758), 31: (.386, .367)}
    return {24: (0, 0, 0, s), 25: (0, 128, 128, 63), 26: one, 28: (.003, .996), 29: (.509, .304), 30: (0, 1), 31: (0, 1)}
def weld(p):
    uv = p.get('uv'); k = np.round(np.c_[p['pos'] * 1e5, p['nrm'] * 400] if uv is None else np.c_[p['pos'] * 1e5, p['nrm'] * 400, uv * 16384]).astype(np.int64); u, f, i = np.unique(k, axis=0, return_index=True, return_inverse=True); i = i.ravel(); g = lambda a: a[f] if isinstance(a, np.ndarray) else a
    t = i[p['tris']]; t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]; return dict(p, pos=p['pos'][f], nrm=p['nrm'][f], tris=t, bone=g(p['bone']), w=g(p['w']), uv=g(uv))
def groups(P):
    """pieces with the same kind, surface and bone in one"""
    G = collections.OrderedDict()
    for p in P: G.setdefault((p['kind'], p['surf'], p['bone'] if not isinstance(p['bone'], np.ndarray) else 'soft', 'grille' if p['tag'].startswith('grille_') else 'seats' if p['tag'] in ('seats', 'seatbelts') else p['tag'] if p['tag'] in ('cut', 'inside') else ''), []).append(p)
    o = []
    for k, L in G.items():
        at = np.cumsum([0] + [len(p['pos']) for p in L]); c = lambda f: np.concatenate([p[f] for p in L]); o.append(dict(kind=k[0], surf=k[1], bone=c('bone') if k[2] == 'soft' else k[2], w=c('w') if k[2] == 'soft' else None, pos=c('pos'), nrm=c('nrm'), uv=c('uv') if k[0] == 'frame' and L[0].get('uv') is not None else None, tris=np.concatenate([p['tris'] + a for p, a in zip(L, at)]), tag=k[3] or L[0]['tag'], group=k))
    return o
def thin(pos, tris, want):
    global _thin
    if _thin is None: _thin = ctypes.CDLL(os.path.join(HERE, 'thin.dll'))
    v = np.ascontiguousarray(pos, '<f8').copy(); t = np.ascontiguousarray(tris, '<i4').copy(); n = _thin.thin(len(v), v.ctypes.data_as(ctypes.c_void_p), len(t), t.ctypes.data_as(ctypes.c_void_p), int(want)); return v, t[:n].astype(np.int64)
_thin = None
def samples(p, step=.012):
    """points all over a part's surface, with its smooth normals"""
    c, n = p['pos'][p['tris']], p['nrm'][p['tris']]; size = np.sqrt(np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1) / 2); long = np.max([np.linalg.norm(c[:, i] - c[:, i - 1], axis=1) for i in range(3)], 0); k = np.clip(np.ceil(np.maximum(size, long / 2) / step), 1, 40).astype(int); P, N, V = [p['pos']], [p['nrm']], [np.arange(len(p['pos']))]
    for q in np.unique(k):
        if q == 1: continue
        w = np.array([(i, j, q - i - j) for i in range(q + 1) for j in range(q + 1 - i)]) / q; m = k == q; P.append(np.einsum('wk,tkc->twc', w, c[m]).reshape(-1, 3)); N.append(np.einsum('wk,tkc->twc', w, n[m]).reshape(-1, 3)); V.append(p['tris'][m][:, np.argmax(w, 1)].ravel())
    N = np.concatenate(N); return np.concatenate(P), N / (np.linalg.norm(N, axis=1)[:, None] + 1e-12), np.concatenate(V)
def lighten(G):
    """the full model, with the densest small stuff a little lighter"""
    L = [p for p in G if p['tag'] == 'grille' or p['kind'] in ('cabin', 'bay', 'engine') and p['tag'] != 'seats']; new = iter(thinner(L, (1,), lambda p: .8 if p['tag'] == 'grille' else .6 if p['kind'] == 'bay' else .55 if p['tag'] == 'v10' else 1. if p['kind'] == 'engine' else .9)[0]); return [next(new) if any(p is q for q in L) else p for p in G]
def share_out(G):
    """the mesh for dark parts is full: some of the backs of panels go to the paint's mesh"""
    dark = sum(len(p['tris']) for p in G if place(p) == 'dark'); paint = sum(len(p['tris']) for p in G if place(p) == 'paint')
    for p in sorted((p for p in G if p['tag'] == 'inside' and place(p) == 'dark'), key=lambda p: -len(p['tris'])):
        if dark < 48000: break
        if paint + len(p['tris']) < 54500: p['tag'] = 'inside_2'; dark -= len(p['tris']); paint += len(p['tris'])
    return G
def thinner(G, ratios, part=None):
    """lighter versions: shapes from thin.c, normals from the nearest fitting spot on the full part"""
    out = []; share = {'grille': .35, 'soft_top': 1.6}; S = [samples(p) for p in G]; K = [cKDTree(s[0]) for s in S]
    for r in ratios:
        L = []
        for (sp, sn, sv), tree, p in zip(S, K, G):
            u, j = np.unique(np.round(p['pos'] * 2e4).astype(np.int64), axis=0, return_inverse=True); k = share.get(p['tag'], 3. if p['kind'] in ('window', 'emit') else 1.5 if p['kind'] == 'paint' else .8 if p['kind'] in ('cabin', 'bay', 'engine') else 1.)
            k = part(p) if part else k; v, t = thin(u / 2e4, j.ravel()[p['tris']], max(r * k * len(p['tris']), min(40, len(p['tris']))))
            if not len(t): continue
            c = v[t].reshape(-1, 3); f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); l = np.linalg.norm(f, axis=1); ok = l > 1e-10; t, f, l = t[ok], f[ok], l[ok]; c = v[t].reshape(-1, 3); f = np.repeat(f / l[:, None], 3, 0)
            m = min(12, len(sp)); dist, j = tree.query(c, k=m); j = j.reshape(len(c), m); s = (sn[j] * f[:, None]).sum(2); b = np.argmax(s > .6, 1); good = s[np.arange(len(c)), b] > .6; n = np.where(good[:, None], sn[j[np.arange(len(c)), b]], f); g = lambda a: a[sv[j[:, 0]]] if isinstance(a, np.ndarray) else a
            L.append(weld(dict(p, uv=None, pos=c, nrm=n, tris=np.arange(len(c)).reshape(-1, 3), bone=g(p['bone']), w=g(p['w']))))
        out.append(L)
    return out
def move_bones(z, d, moves, to):
    """new places for bones (children follow); the meshes stay where they are"""
    ix = {b['name']: b['i'] for b in z.bones}; T = {k: z.p(z.u64(z.skel + o)) for k, o in (('inv', 0x30), ('loc', 0x38), ('bones', 0x28))}; inv = np.array([np.frombuffer(z.d, '<f4', 16, T['inv'] + 64 * i).reshape(4, 4) for i in range(z.nb)]).astype(float)
    old = np.array([-m[3, :3] @ np.linalg.inv(m[:3, :3]) for m in inv]); new = old.copy(); par = [b['parent'] for b in z.bones]
    def fam(r):
        s = {r}
        for i in range(z.nb):
            if par[i] in s: s.add(i)
        return sorted(s)
    for n, v in moves: new[fam(ix[n])] += v
    depth = lambda i: 0 if par[i] is None else 1 + depth(par[i])
    for n in sorted(to, key=lambda n: depth(ix[n])): new[fam(ix[n])] += to[n] - new[ix[n]]
    for i in range(z.nb):
        if np.abs(new[i] - old[i]).max() < 1e-9 and (par[i] is None or np.abs(new[par[i]] - old[par[i]]).max() < 1e-9): continue
        t = new[i] if par[i] is None else (new[i] - new[par[i]]) @ inv[par[i]][:3, :3]; struct.pack_into('<3f', d, T['bones'] + 0x50 * i + 0x10, *t); struct.pack_into('<3f', d, T['loc'] + 64 * i + 48, *t); struct.pack_into('<3f', d, T['inv'] + 64 * i + 48, *(-new[i] @ inv[i][:3, :3]))
    return new - old, ix

def swing(z, d):
    """for every joint that turns or slides: where it can take a point. For the balls of the groups, see Writer.save"""
    from r8_roof import BONE, moves; from r8_engine import HINGE
    J = places(z, d); ix = {b['name']: b['i'] for b in z.bones}; o = {}
    def fam(*r):
        s = {ix[n] for n in r}
        for _ in range(12): s |= {b['i'] for b in z.bones if b['parent'] in s}
        return s
    def turn(at, a, b, c, deg):
        """turn from axis a to axis b about the point at"""
        def f(v):
            q = v - at; r = []
            for t in np.radians(deg): p = q.copy(); p[:, a] = q[:, a] * np.cos(t) - q[:, b] * np.sin(t); p[:, b] = q[:, a] * np.sin(t) + q[:, b] * np.cos(t); r.append(p + at)
            return np.concatenate(r)
        return f
    w = J[ix['steeringwheel']]; o[ix['steeringwheel']] = lambda v: w + np.r_[np.eye(3), -np.eye(3)] * np.linalg.norm(v - w, axis=1).max()          # any turn about its joint
    for n, s in (('door_dside_f', -1), ('door_pside_f', 1)): o.update(dict.fromkeys(fam(n), turn(J[ix[n]], 0, 1, 2, [s * t for t in (15, 30, 45, 60, 75)])))
    o.update(dict.fromkeys(fam('boot'), turn(np.array([0, .783, .405]), 1, 2, 0, (15, 30, 45, 60, 75)))); o.update(dict.fromkeys(fam('bonnet'), turn(np.array(HINGE), 1, 2, 0, (-20, -40, -60, -80))))
    M = moves(np.array([0, 20, 40, 62, 80, 100, 120, 140, 165, 194]) / 30.); K = {v: k for k, v in BONE.items()}; K['roof_cover'] = 'lid'; slide = lambda m: lambda v: np.c_[np.tile(v[:, 0], len(m.a)), m(v[:, 1:]).reshape(-1, 2)]
    for n, k in K.items(): o[ix[n]] = slide(M[k])
    for n in ('seat_base_lf', 'seat_base_rf', 'seat_back_lf', 'seat_back_rf'): o[ix[n]] = lambda v: np.concatenate([v + [0, y, h] for y in (-.12, .12) for h in (-.1, .05)])
    return o
def strips(L, paths={}, most=12):
    """points of light for make_addon.py: one for a bulb, a line out and back for a strip, as on the game's own cars"""
    o = dict(rest=[0, 1.5, .1], interiorlight=[[-.06, .4, .72], [.06, .4, .72]])
    for k, q in L.items():
        if k in paths: continue
        q = np.unique(q.round(4), axis=0)
        if k.startswith(('headlight', 'platelight')): o[k] = [q.mean(0).round(3).tolist()]; continue
        e = np.linspace(q[:, 0].min(), q[:, 0].max() + 1e-6, (most if np.ptp(q[:, 0]) > .2 else 4) + 1); b = np.searchsorted(e, q[:, 0], 'right'); w = [q[b == i].mean(0).round(3).tolist() for i in np.unique(b)]; o[k] = w + w[::-1]
    for k, q in paths.items(): w = np.round(q, 3).tolist(); o[k] = w + w[::-1]
    return o
def own_end(P, names):
    """pieces that hang on one bumper but lie at the other end of the car, or in the middle, go where they belong. They came off with the wrong bumper"""
    f, r, body = (names.index(n) for n in ('bumper_f', 'bumper_r', 'bodyshell')); n = 0
    for p in list(P):
        if isinstance(p['bone'], np.ndarray) or p['bone'] not in (f, r) or p['kind'] == 'paint': continue
        y = p['pos'][p['tris']].mean(1)[:, 1]; to = np.where(y > 1.2, f, np.where(y < -1.4, r, body)); home = p['bone']
        if (to == home).all(): continue
        full = p['tris']
        for b in np.unique(to[to != home]): P.append(dict(p, bone=int(b), tris=full[to == b])); n += int((to == b).sum())
        p['tris'] = full[to == home]
    P[:] = [p for p in P if len(p['tris'])]; print(n, 'triangles moved to the end of the car they lie at')
def main():
    a = argparse.ArgumentParser(); [a.add_argument(x) for x in ('parts', 'comet', 'out', 'name')]; a.add_argument('--mid-far', type=float, default=.28); a.add_argument('--far', type=float, default=.09); a.add_argument('--scratch', help='coupe-parts.pkl from r8_engine.py: the paint gets a place of its own for scratches (r8_scratch.py)'); a.add_argument('--one-bone', action='store_true', help='store the meshes in unblend with one bone per vertex (smaller; makes no difference to shards or dents)'); a = a.parse_args(); os.makedirs(a.out, exist_ok=True)
    D = pickle.load(open(a.parts, 'rb')); stock = Zft(os.path.join(a.comet, 'comet7_hi.zft'), VIRT['_hi']); rejoint(stock); hard = stiff(Zft(os.path.join(a.comet, 'comet7.zft'), VIRT[''])); own_end(D['parts'], [b['name'] for b in stock.bones]); full = [weld(p) for p in groups(D['parts'])]; near = lambda L: [p for p in L if p['tag'] != 'cut']; m1, = thinner(near(full), (a.mid_far,)); fr, = thinner([p for p in near(full) if p['kind'] not in ('detail', 'frame')], (a.far,)); full = share_out(lighten(full)); m1 = share_out(m1); roof = [p for p in full if p['tag'] == 'soft_top']; rbox = (np.min([p['pos'].min(0) for p in roof], 0), np.max([p['pos'].max(0) for p in roof], 0)); cells = cage_of(stock); cloth = Cloth(stock); marks = r8_scratch.sheet(D, pickle.load(open(a.scratch, 'rb')), [b['name'] for b in stock.bones], stock) if a.scratch else None; print(len(cells), 'dent zones'); sets = {('_hi', 0): full, ('_mid', 0): full, ('_mid', 1): m1, ('', 0): fr}; box = {}
    for s in ('_hi', '_mid', ''):
        z = Zft(os.path.join(a.comet, f'comet7{s}.zft'), VIRT[s]); rejoint(z); w = Writer(z); delta, ix = move_bones(z, w.d, D['move'], D['to']); follow(z, w.d, delta); w.swing = swing(z, w.d); fam = {ix[r]: r for r in ('sus_mp_car_lf', 'sus_mp_car_rf', 'sus_spring_std_lr', 'sus_spring_std_rr')}
        for b in z.bones:
            if b['parent'] in fam: fam[b['i']] = fam[b['parent']]
        names = [b['name'] for b in z.bones]
        def shifted(m):
            """donor suspension: moves with its bones, and is stored as rigid"""
            m.pos = m.pos + delta[m.bone]
            if 33 in m.raw: m.raw[33] = rigid(m.pos, m.bone).view(np.uint8).reshape(-1, 8)
            return m
        for L in (0, 1):
            if (s, L) not in PLAN: continue
            plan, unb, keep, rain = PLAN[s, L]; unb = unb if a.one_bone else (); tz, tl, ti = (z, L, plan['paint']) if s else (Zft(os.path.join(a.comet, 'comet7_mid.zft'), VIRT['_mid']), 1, 14); slim = {i: w.unblend(L, i, tz, tz.lod[tl][ti]) for i in unb}; put = collections.defaultdict(list)
            g = z.lod[L][plan['window']]; q = decode(z, g); wins = {}
            for k, n in (('windscreen', 'windscreen'), ('side_l', 'window_lf'), ('side_r', 'window_rf'), ('rear', 'windscreen_r')):
                j = q['bone'] == ix[n]; top = lambda c: tuple(int(x) for x in collections.Counter(map(tuple, q[c][j].tolist())).most_common(1)[0][0])
                wins[k] = (top('c24')[:3] + (254,), top('c26'))
            for p in sets[s, L]:
                i = plan[place(p)]; slots = slim.get(i) or decode(z, z.lod[L][i])['slots']; at = dict(pos=p['pos'], nrm=p['nrm'], tris=p['tris'])
                if p['kind'] == 'window':     # outside and inside as two layers
                    out = {'windscreen': (0, 1, .6), 'side_l': (-1, 0, .3), 'side_r': (1, 0, .3), 'rear': (0, -1, 0)}[p['surf']]; f = np.cross(p['pos'][p['tris'][:, 1]] - p['pos'][p['tris'][:, 0]], p['pos'][p['tris'][:, 2]] - p['pos'][p['tris'][:, 0]]) @ np.array(out) > 0
                    for layer, k in ((0, f), (1, ~f)):
                        if k.any(): put[i].append(Mesh.new(slots, p['pos'], p['nrm'], p['tris'][k], np.full(len(p['pos']), p['bone']), look('window', p['surf'], wins, layer)))
                    if not (~f).any(): put[i].append(Mesh.new(slots, p['pos'] - p['nrm'] * .002, -p['nrm'], p['tris'][:, ::-1], np.full(len(p['pos']), p['bone']), look('window', p['surf'], wins, 1)))
                    continue
                b = p['bone'] if isinstance(p['bone'], np.ndarray) else np.full(len(p['pos']), p['bone']); we = p['w']
                if i in slim and b.ndim == 2: b, we = b[np.arange(len(b)), np.argmax(we, 1)], None
                if p['kind'] == 'paint' and marks: old, t, lk, tan, _ = marks.dress(names[p['bone']], False, p['pos'], p['nrm'], p['tris'], look('paint', p['surf'])); put[i].append(Mesh.new(slots, p['pos'][old], p['nrm'][old], t, b[old], lk, tan=tan)); continue
                if r8_grain.has(p):          # the pattern of its material
                    old, t, uv, T, H = r8_grain.lay(p['pos'], p['nrm'], p['tris']); q, n, own = p['pos'][old], p['nrm'][old], None if p.get('uv') is None else p['uv'][old]
                    put[i].append(Mesh.new(slots, q, n, t, b[old], {**look(p['kind'], p['surf']), 29: uv, **({} if own is None else {28: own})}, tan=T, hand=H, relief=None if own is None else relief(q, t, n, own))); continue
                put[i].append(Mesh.new(slots, p['pos'], p['nrm'], p['tris'], b, cloth.look(p['surf'], p['pos'], rbox) if p['tag'] == 'soft_top' else look(p['kind'], p['surf']), weights=we))
            if 'frame' in plan and plan['frame'] in put: f, t = z.lod[L][plan['frame']], z.lod[L][plan['trim']]; assert z.mats[f['mat']]['shader'] == z.mats[t['mat']]['shader'] and z.mats[f['mat']]['bucket'] == z.mats[t['mat']]['bucket']; struct.pack_into('<H', w.d, z.p(z.u64(f['M'] + 0x20)) + 2 * f['geo'], t['mat'])
            for ms in put.values():
                for m in ms:
                    if 33 in m.raw: m.raw[33] = dents(m.pos, m.bone, names, cells, hard).view(np.uint8).reshape(-1, 8)
            for i, g in enumerate(z.lod[L]):
                me = Mesh.of(z, g)
                if i == rain: me.pos = me.pos + [0, .19, -.05]; w.replace(L, i, me); continue
                k = np.isin(me.bone[me.tris], list(fam)).all(1)
                if i in keep: w.replace(L, i, shifted(me)); continue
                if k.any() and 20 in me.raw and i in set(plan.values()):
                    q = shifted(me.take(k)); to = plan['soft']
                    if to in slim: q.raw = {**{x: y for x, y in q.raw.items() if x != 16}, 20: np.ascontiguousarray(q.bone.astype('<u2')).view(np.uint8).reshape(-1, 2)}
                    if set(q.raw) == set(slim.get(to) or decode(z, z.lod[L][to])['slots']) - {0}: put[to].append(q)
                    else: print('   suspension left out', s, L, i, int(k.sum()))
            for i, g in enumerate(z.lod[L]):
                if i == rain or i in keep: continue
                if i in put: w.replace(L, i, Mesh.join([m if len(m.pos) else m for m in put[i]]))
                else: w.empty(L, i)
        path = os.path.join(a.out, a.name + s + '.zft'); rep = w.save(path); y = Zft(path, VIRT[s]); box[s or '_far'] = [list(map(float, y.f(y.draw + 0x30, 3))), list(map(float, y.f(y.draw + 0x40, 3)))]
        for L in (0, 1):
            r = [x for x in rep if x[0] == L]
            for x in r: assert x[2] <= LIMIT['vertices'] and x[3] <= LIMIT['triangles'] and x[4] <= LIMIT['groups'], f'{a.name}{s} level {L} mesh {x[1]} is too big: {x[2:]}'
            if not r: continue
            bl = sum(len(m.pos) for m in (Mesh.of(y, g) for g in y.lod[L]) if 16 in m.raw); print(f'{a.name}{s} level {L}: {sum(x[3] for x in r if x[3] > 1)} triangles in {sum(x[3] > 1 for x in r)} meshes, {sum(x[4] for x in r)} groups;', bl, 'blended vertices; fullest: %d vertices, %d triangles' % (max(x[2] for x in r), max(x[3] for x in r)))
        print('   file', os.path.getsize(path), 'box', np.round(box[s or '_far'], 3).tolist())
    json.dump(dict(box=box, ), open(os.path.join(a.out, 'box.json'), 'w')); json.dump(strips(D['lamps'], D.get('paths', {})), open(os.path.join(a.out, 'lamps.json'), 'w'), indent=0)
if __name__ == '__main__': main()
