"""A body kit of the BeamNG mod as shapes for mod shop parts. Run after r8_inside.py.

  python -I r8_kit.py <parts.pkl> <beamng-spyder.pkl> <the kit's beamng .pkl> <r8 _hi.zft> <out folder>

Writes parts.pkl (the car, its own side skirts now on the joints skirt_l and skirt_r, so that a part can hide them) and kit.pkl:
front, rear (with its exhaust tips), skirt_l, skirt_r, wing. The kits are for the hard top only (the author, 24 December 2026).
Each part stands in the car's place; r8_part.py --at takes the joint's place off.
"""
import os, pickle, re, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from scipy.spatial import cKDTree; from zft import Zft
S, T = np.array((-.98592, -.99161, .98851)), np.array((-.0001, -.1132, -.4199))          # BeamNG's places to ours, from r8_details.py
SURF = dict(r8_plastic='0a', r8_carbon='a5', r8_chrome='1f', r8_chrome2='1f', R8_2016_logo_silver='1f'); DROP = ('r8_bumpersym', 'r8_grillemain')          # a picture; and the flat grilles, the car has real ones
class Place:
    """the scale of the whole car, plus the small bends our panels got (front arches, up to 15 mm), faded out over 6 cm"""
    def __init__(s, D, base):
        A, B = [], []; soup = lambda m, mt: np.concatenate([p['pos'].reshape(-1, 3) for p in base if p['mesh'] == m and p['mat'] == mt])
        for m, mt in (('r8_hood', 'r8_paint'), ('r8_front_bumper_stock', 'r8_paint'), ('r8_sideskirt_stock_L', 'r8_paint'), ('r8_sideskirt_stock_R', 'r8_paint'), ('r8_rear_bumper_stock_spyder', 'r8'), ('r8_door_L', 'r8_paint'), ('r8_door_R', 'r8_paint')):
            a, q = soup(m, mt), max((p['pos'][p['tris']].reshape(-1, 3) for p in D if p['tag'] == m and p['kind'] == 'paint'), key=len); assert len(a) == len(q), m; A.append(a * S + T); B.append(q)
        A, B = np.concatenate(A), np.concatenate(B); s.d, s.t = B - A, cKDTree(A); l = np.linalg.norm(s.d, axis=1); print('bends of our panels: %.0f%% of the points by more than 1 mm, at most %.1f mm' % (100 * (l > .001).mean(), 1e3 * l.max()))
    def __call__(s, v):
        q = v.reshape(-1, 3) * S + T; u, i = np.unique(np.round(q * 1e5).astype(np.int64), axis=0, return_inverse=True); u = u / 1e5; d, j = s.t.query(u, k=16); w = np.exp(-(d / .015) ** 2) + 1e-12; m = (s.d[j] * w[..., None]).sum(1) / w.sum(1)[:, None] * np.clip((.06 - d[:, :1]) / .05, 0, 1); return q + m[i.ravel()]
def key(T): return np.c_[T.mean(1), np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) * 30]
def lean(p):
    """without the points no triangle uses: they would count for the model's box"""
    u, i = np.unique(p['tris'], return_inverse=True); return dict(p, pos=p['pos'][u], nrm=p['nrm'][u], tris=i.reshape(-1, 3))
def pockets(L, side, h=.002, least=60, deep=.10):
    """a bumper's openings one can look through (vents over the diffuser, slits in the exhaust pipes) get a dark pocket behind them. side: -1 rear, 1 front"""
    from scipy.ndimage import label
    T = np.concatenate([p['pos'][p['tris']] for p in L]); lo, hi = T.reshape(-1, 3).min(0)[[0, 2]], T.reshape(-1, 3).max(0)[[0, 2]]; n = np.ceil((hi - lo) / h).astype(int) + 1; D = np.full(n, 9.)
    for t in T * [1, -side, 1]:                                # seen straight from outside: how far in the first surface is
        a = (t[:, [0, 2]] - lo) / h; i, j = np.floor(a.min(0)).astype(int), np.minimum(np.ceil(a.max(0)).astype(int), n - 1); d = (a[1, 1] - a[2, 1]) * (a[0, 0] - a[2, 0]) + (a[2, 0] - a[1, 0]) * (a[0, 1] - a[2, 1])
        if abs(d) < 1e-9: continue
        x, z = np.meshgrid(np.arange(i[0], j[0] + 1), np.arange(i[1], j[1] + 1), indexing='ij'); u = ((a[1, 1] - a[2, 1]) * (x - a[2, 0]) + (a[2, 0] - a[1, 0]) * (z - a[2, 1])) / d; v = ((a[2, 1] - a[0, 1]) * (x - a[2, 0]) + (a[0, 0] - a[2, 0]) * (z - a[2, 1])) / d; w = 1 - u - v; k = (u >= 0) & (v >= 0) & (w >= 0); q = D[i[0]:j[0] + 1, i[1]:j[1] + 1]; q[k] = np.minimum(q[k], (u * t[0, 1] + v * t[1, 1] + w * t[2, 1])[k])
    m, c = label(D > 8); P, F = [], []
    for o in range(1, c + 1):
        g = np.argwhere(m == o); a, b = g.min(0), g.max(0)
        if len(g) < least or (a == 0).any() or (b == n - 1).any(): continue
        r = D[max(a[0] - 3, 0):b[0] + 4, max(a[1] - 3, 0):b[1] + 4]; lip, y0 = np.percentile(r[r < 8], [30, 95]) + [0, -.008]; x0, z0 = lo + (a - 4) * h; x1, z1 = lo + (b + 4) * h
        c8 = np.array([(x, y, z) for x in (x0, x1) for y in (y0, y0 + deep) for z in (z0, z1)]) * [1, -side, 1]; quad = ((0, 4, 6, 2), (1, 3, 7, 5), (0, 2, 3, 1), (4, 5, 7, 6), (2, 6, 7, 3))          # floor, roof, two sides, back
        for f in quad:
            for e in (f, f[::-1]): v = c8[list(e)].copy(); v[:, 1] = np.where((f == quad[0]) & np.isclose(v[:, 1] * -side, y0), -side * lip, v[:, 1]); F += [(len(P), len(P) + 1, len(P) + 2), (len(P), len(P) + 2, len(P) + 3)]; k = np.cross(v[1] - v[0], v[2] - v[0]); P += [(q, k / np.linalg.norm(k)) for q in v]
    if not P: return []
    print('   openings closed:', len(P) // 40); return [dict(kind='trim', surf='0a', bone=0, pos=np.array([q for q, _ in P]), nrm=np.array([k for _, k in P]), tris=np.array(F), tag='pocket', w=None)]
def pipes(L):
    """behind each exhaust pipe a dark floor and wall, inside the bumper: the mod's pipes are open below"""
    v = np.concatenate([p['pos'][p['tris']].reshape(-1, 3) for p in L if p['tag'].startswith('kit_r8_exhaust')]); P, F = [], []
    for g in (-1, 1):
        q = v[v[:, 0] * g > 0]; m = q[q[:, 1] < q[:, 1].min() + .05]; lo, hi = m.min(0), m.max(0); x0, x1, y0, y1, z0, z1 = lo[0] - .02, hi[0] + .02, lo[1] + .09, lo[1] + .31, lo[2] - .008, hi[2] + .03
        for k, c in (((0, 0, 1.), [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]), ((0, -1., 0), [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)])): F += [(len(P), len(P) + 1, len(P) + 2), (len(P), len(P) + 2, len(P) + 3)]; P += [(e, k) for e in c]
    return [dict(kind='trim', surf='0a', bone=0, pos=np.array([a for a, _ in P]), nrm=np.array([k for _, k in P]), tris=np.array(F), tag='pocket', w=None)]
def main():
    car, spyder, kit, model, out = sys.argv[1:6]; os.makedirs(out, exist_ok=True); D = pickle.load(open(car, 'rb')); P = D['parts']; base, K = (pickle.load(open(f, 'rb')) for f in (spyder, kit)); nm = [b['name'] for b in Zft(model, 415568).bones]; ix = nm.index; at = Place(P, base); hard = pickle.load(open(os.path.join(os.path.dirname(car), 'coupe-parts.pkl'), 'rb'))
    # the car's own skirts, and what r8_inside.py gave them, on joints of their own
    n = 0; skirt = {s: cKDTree(np.concatenate([p['pos'][p['tris']].mean(1) for p in P if p['tag'] == 'r8_sideskirt_stock_' + s and p['bone'] == ix('bodyshell')])) for s in 'LR'}; new = []
    for p in P:
        if isinstance(p['bone'], np.ndarray) or p['bone'] != ix('bodyshell'): new.append(p); continue
        if p['tag'].startswith('r8_sideskirt_stock'): new.append(dict(p, bone=ix('skirt_' + p['tag'][-1].lower()))); n += len(p['tris']); continue
        if p['tag'] != 'inside': new.append(p); continue
        c = p['pos'][p['tris']].mean(1); near = {s: skirt[s].query(c, distance_upper_bound=.004)[0] < .004 for s in 'LR'}; rest = ~(near['L'] | near['R'])
        for s in 'LR':
            if near[s].any(): new.append(dict(p, bone=ix('skirt_' + s.lower()), tris=p['tris'][near[s]])); n += int(near[s].sum())
        if rest.any(): new.append(dict(p, tris=p['tris'][rest]))
    assert sum(len(p['tris']) for p in P) == sum(len(p['tris']) for p in new); P[:] = new; print(n, 'triangles of the car\'s own skirts moved to skirt_l and skirt_r')
    O = dict(front=[], rear=[], skirt_l=[], skirt_r=[], wing=[]); grille = {}
    for p in K:
        k = p['part']; to = 'front' if re.match(r'r8_bumper_.*F$', k) else 'rear' if re.match(r'r8_bumper_.*R$', k) or k.startswith('r8_exhaust') and p['mesh'] != 'r8_exhaust_turbo' else 'wing' if k.startswith('r8_spoiler') else 'skirt' if k.startswith('r8_sideskirt') else None
        if to is None: continue
        q = at(p['pos']); t = np.arange(len(q)).reshape(-1, 3); g = p['nrm'].reshape(-1, 3) / S; g /= np.linalg.norm(g, axis=1)[:, None] + 1e-12
        if p['mat'] == 'r8_grillemain': grille.setdefault(to, []).append(q[t])
        if p['mat'] in DROP: continue
        f = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]); t = t[np.linalg.norm(f, axis=1) > 1e-9]
        x = dict(kind='paint' if p['mat'] == 'r8_paint' else 'trim', surf='00' if p['mat'] == 'r8_paint' else SURF.get(p['mat'], '09'), bone=0, pos=q, nrm=g, tris=t, tag='kit_' + p['mesh'], w=None)
        for sd, m in ([(to, np.ones(len(t), bool))] if to != 'skirt' else [('skirt_l', q[t].mean(1)[:, 0] < 0), ('skirt_r', q[t].mean(1)[:, 0] >= 0)]):
            if m.any(): O[sd].append(dict(x, tris=t[m]))
    # the hard top brings the painted panel between the tail lamps itself, on the same joint: the rear bumper goes without its own
    pan = cKDTree(key(np.concatenate([p['pos'][p['tris']] for p in hard['bumper'] if p['tag'] != 'inside']))); cut = 0
    for p in O['rear']:
        if p['kind'] == 'paint': same = pan.query(key(p['pos'][p['tris']]))[0] < .003; cut += int(same.sum()); p['tris'] = p['tris'][~same]
    print('rear bumper:', cut, 'triangles left to the hard top\'s panel, which has', pan.n)
    # the car's real grilles, if the kit's flat ones are in the same place
    from r8_build import own_end; own = [dict(p) for p in P]; own_end(own, nm)          # a few pieces hang on the bumper at the other end; the car's builder moves them too
    def mine(bone, tags): return [dict(p, bone=0, kind='trim', surf='1f' if p['tag'] == 'cut' else p['surf']) for p in own if not isinstance(p['bone'], np.ndarray) and p['bone'] == ix(bone) and p['tag'] in tags]
    for to, bone, mesh, tags in (('front', 'bumper_f', 'r8_front_bumper_stock', ('grille_front', 'grille_front_wall', 'grille_fill', 'cut')), ('rear', 'bumper_r', 'r8_rear_bumper_stock_spyder', ('grille_rear', 'grille_rear_wall', 'grille_fill'))):
        stock = cKDTree(np.concatenate([at(p['pos']).reshape(-1, 3, 3).mean(1) for p in base if p['mesh'] == mesh and p['mat'] == 'r8_grillemain'])); q = np.concatenate(grille[to]).mean(1); d = stock.query(q)[0]; print(f'{to} grille: {len(q)} flat triangles, the car had {stock.n}; middle of the gaps between them {1e3 * np.median(d):.1f} mm, most {1e3 * d.max():.0f} mm'); O[to] += mine(bone, tags)
    O['rear'] += pockets([p for p in O['rear'] if len(p['tris'])], -1); O['rear'] += pipes(O['rear']); O['front'] += pockets([p for p in O['front'] if len(p['tris'])], 1)
    for k, L in O.items(): L[:] = [lean(p) for p in L if len(p['tris'])]; v = np.concatenate([p['pos'][p['tris']].reshape(-1, 3) for p in L]); print(f'{k}: {sum(len(p["tris"]) for p in L)} triangles, {sum(len(p["tris"]) for p in L if p["kind"] == "paint")} painted, box {v.min(0).round(2).tolist()} {v.max(0).round(2).tolist()}')
    pickle.dump(D, open(os.path.join(out, 'parts.pkl'), 'wb')); pickle.dump(O, open(os.path.join(out, 'kit.pkl'), 'wb'))
if __name__ == '__main__': main()
