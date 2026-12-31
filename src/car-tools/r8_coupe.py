"""The R8's hard top as the author of the BeamNG mod made it: which panels belong to the Spyder only, and the complete coupe set.

  python -I r8_coupe.py <parts.pkl> <first parts.pkl> <beamng-spyder.pkl> <beamng-coupe.pkl> <new parts.pkl> <coupe parts.pkl>

<first parts.pkl> is the one r8_roof.py started from (same points, luggage tub not lowered yet).
new parts.pkl: the car as it was, with everything only the Spyder has on the bone HIDE (or on a bone the roof already had), so that a mod
shop part can hide it. coupe parts.pkl: every shape only the coupe has, uncut and in the author's place.
"""
import pickle, sys, os; sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np; from scipy.spatial import cKDTree
HIDE = 'fuel_tank'                     # a still bone of the Comet that our car doesn't use, and that bends with the body's dent zones
SOFT = ('SoftTop_01', 'SoftTop_02', 'SoftTop_03', 'frame_base_mesh', 'roof_cover', 'top_frame_front_mesh', 'top_frame_mid_mesh', 'tension_frame_front_mesh', 'doorlight_lf', 'doorlight_rf')
SPYDER = ('SM_Body_201.mo.001', 'SM_Fender_B_101.mo.003', 'SM_Fender_B_101.mo.004', 'SM_Trunk_230101.mo.001', 'SM_Trunk_front', 'lid_inner', 'lid_arms', 'rear_window')
BUMPER = ('r8_rear_bumper_stock', 'r8_rear_bumper_stock_spyder')         # the same shape within 5 mm but for the panel between the lamps and the lip above it, see skin()
GLASS = ('r8_door_window_hardtop_L', 'r8_door_window_hardtop_R')         # the car keeps its own door windows, which roll down
PICTURE = ('stitch', 'intsym', 'screw', 'badge', 'quattro', 'capsule', 'symemb', 'circle', 'weld', 'whatthe', 'square', 'celling', 'rivet', 'grillhex', 'grilldiamond', 'logo', 'defrost', 'invis')
def fit(D, B):
    """the place of BeamNG's shapes on our car, from shapes both have"""
    a = np.concatenate([p['pos'][p['tris']].reshape(-1, 3) for p in D if p['tag'] == 'r8_hood' or p['tag'].startswith('SM_Fender')]); F = np.array([-1, -1, 1.]); b = np.concatenate([p['pos'].reshape(-1, 3) for p in B if p['mesh'] == 'r8_hood' or p['mesh'].startswith('SM_Fender')]) * F
    lo, hi = (np.array([q.min(0), q.max(0)]) for q in (b, a)); s = (hi[1] - hi[0]) / (lo[1] - lo[0]); t = hi[0] - lo[0] * s; d = cKDTree(a).query(b[::7] * s + t)[0]; print('BeamNG on our car: scale', s.round(5), 'shift', t.round(4), '| off by at most %.2f mm' % (1e3 * np.quantile(d, .99))); return F * s, t
def key(T): return np.c_[T.mean(1), np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) * 30]
def missing(A, B, eps=.0012):
    """triangles of A that B doesn't have"""
    return cKDTree(key(B)).query(key(A))[0] > eps
def surface(m, mat):
    f = mat.replace('r8_', '', 1)
    if any(w in f.lower() for w in PICTURE): return None
    if f in ('paint', ''): return 'paint', '00'
    if f == 'glass': return 'window', 'glass'
    if m == 'r8_trunklid_glass': return None               # a tint for BeamNG on the inner side. Here it would be a black wall seen from the seats
    if m == 'r8_rear_valance_stock' and f == 'black3': return 'louvre', '09'
    if m == 'r8_enginebay': return 'bay', {'chrome': '1f', 'chrome2': '1f', 'plastic': '2c', 'black4': '08'}.get(f, '09')
    if m in ('r8_introof', 'r8_int'): return 'cabin', {'alc': '25', 'alcint': '25', 'leather': '37', 'leather2': '2f', 'leatherdot': '2e', 'carpet': '31', 'chrome': '1f', 'chrome2': '1f', 'mirror': '22'}.get(f, '2c')
    return 'trim', '1f' if f.startswith('chrome') else '09'
def skin(P, B, S, t, bone):
    """the coupe's painted panel between the tail lamps, with its own rings and badge. The Spyder's black panel goes on `bone`, which can be
    hidden and hangs on the bumper. The Spyder's brake light strip in the lip above it stays: it works"""
    j = lambda f: np.concatenate([p[f] for p in B if p['mesh'] == 'r8_rear_bumper_stock' and p['mat'] == 'r8_paint']); c = j('pos') * S + t; n = j('nrm') * np.sign(S); n = n / (np.linalg.norm(n, axis=2)[:, :, None] + 1e-20); nf = lambda T: (lambda f: f / (np.linalg.norm(f, axis=1)[:, None] + 1e-20))(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]))
    c, n = (c[:, ::-1], n[:, ::-1]) if (nf(c) * n.sum(1)).sum(1).mean() < 0 else (c, n)
    def grid(T, k=9): w = np.array([(i, j, k - i - j) for i in range(k + 1) for j in range(k + 1 - i)]) / k; return np.einsum('wk,tkc->twc', w, T).reshape(-1, 3)
    box = lambda q: (abs(q[:, 0]) < .62) & (q[:, 2] > .235) & (q[:, 1] < -1.95); bump = [p for p in P if p['tag'] == 'r8_rear_bumper_stock_spyder']; own = np.concatenate([p['pos'][p['tris']] for p in bump if p['kind'] == 'paint']); O = cKDTree(grid(own[box(own.mean(1))])); d = O.query(grid(c, 4))[0].reshape(len(c), -1).max(1); strip = box(c.mean(1)) & (d > .006)        # any spot of it away from the Spyder's paint, so that the border has no gaps
    G = grid(c[strip]); T = cKDTree(G); N = np.repeat(nf(c[strip]), len(G) // strip.sum(), 0); black = 0
    for p in list(bump):
        if p['kind'] in ('paint', 'emit'): continue
        q = p['pos'][p['tris']]; d, i = T.query(q.mean(1)); d2, i2 = cKDTree(G[:, [0, 2]]).query(q.mean(1)[:, [0, 2]]); k = (d < .02) & ((N[i] * nf(q)).sum(1) > .3) | (d2 < .008) & (abs(G[i2, 1] - q.mean(1)[:, 1]) < .03) & (nf(q)[:, 1] < -.3)
        if k.any(): P.append({**p, 'bone': bone, 'tris': p['tris'][k], 'tag': 'spyder_panel'}); p['tris'] = p['tris'][~k]; black += k.sum()
    q, r = c[strip].reshape(-1, 3), n[strip].reshape(-1, 3); print('bumper: %d black triangles can be hidden, %d painted ones take their place' % (black, strip.sum())); return [dict(kind='paint', surf='00', bone=0, pos=q, nrm=r, tris=np.arange(len(q)).reshape(-1, 3), tag='bumper_skin', w=None)]
def behind(p, h=.012, down=.010):
    """a dark panel just under the louvres, so that from afar, where the honeycomb is thinned, no holes show"""
    from scipy import ndimage as nd
    g = np.einsum('wk,tkc->twc', np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)]) / 4, p['pos'][p['tris']]).reshape(-1, 3); o = g.min(0) - .06; c = ((g[:, :2] - o[:2]) / h).astype(int); M = np.zeros(c.max(0) + 8, bool); M[c[:, 0], c[:, 1]] = True; lb, n = nd.label(nd.binary_closing(M, iterations=2)); V, F = [], []
    for u in range(1, n + 1):
        m = lb == u
        if m.sum() < 60: continue
        k = m[c[:, 0], c[:, 1]]; A = lambda x, y: np.c_[np.ones(len(x)), x, y, x * x, x * y, y * y, x ** 4]; q = g[k]; low = A(q[:, 0], q[:, 1]); w, *_ = np.linalg.lstsq(low, q[:, 2], rcond=None); a, b = np.nonzero(nd.binary_erosion(m) | m & nd.binary_erosion(m, iterations=1)); at = {}
        for x, y in zip(a, b):
            r = []
            for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1)):
                e = x + dx, y + dy
                if e not in at: at[e] = len(V); X = o[0] + e[0] * h, o[1] + e[1] * h; V.append((*X, float((A(np.array([X[0]]), np.array([X[1]])) @ w)[0]) - down))
                r.append(at[e])
            F += [(r[0], r[1], r[2]), (r[0], r[2], r[3])]
    V, F = np.array(V), np.array(F); print('panel under the louvres:', len(F), 'triangles'); return dict(kind='trim', surf='09', bone=0, pos=V, nrm=np.tile([0, 0, 1.], (len(V), 1)), tris=F, tag='louvre_panel', w=None)
def main():
    from zft import Zft
    D, first = (pickle.load(open(f, 'rb')) for f in sys.argv[1:3]); A, B = (pickle.load(open(f, 'rb')) for f in sys.argv[3:5]); P = D['parts']; z = Zft(os.path.join(os.environ['COMET'], 'comet7_hi.zft'), 415568); nm = [b['name'] for b in z.bones]; S, t = fit(P, A)
    T = lambda X, n: np.concatenate([p['pos'] for p in X if p['mesh'] == n]) * S + t; hide = nm.index(HIDE); assert not any((np.asarray(p['bone']) == hide).any() for p in P), 'the bone is in use'
    both = {p['mesh'] for p in A} & {p['mesh'] for p in B}; only = [p for p in B if p['mesh'] not in both and p['mesh'] not in BUMPER + GLASS]
    # the coupe's cabin is the Spyder's without its bulkhead and top frame: those triangles
    cab = T(B, 'r8_int'); old = [p for p in first['parts'] if p['tag'] == 'r8_int.001']; now = [p for p in P if p['tag'] == 'r8_int.001']; assert [len(p['pos']) for p in old] == [len(p['pos']) for p in now]; new, area = [], lambda q: np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1).sum() / 2; n = a = 0
    for p, o in zip(now, old):
        k = missing(o['pos'][o['tris']], cab)
        if not k.any(): continue
        new.append({**p, 'bone': hide, 'tris': p['tris'][k], 'tag': 'spyder_cabin'}); n += k.sum(); a += area(p['pos'][p['tris'][k]]); p['tris'] = p['tris'][~k]
    P.extend(new); print('cabin: %d triangles (%.2f m2) only the Spyder has' % (n, a)); moved = 0
    for p in P:
        if p['tag'] in SPYDER and not isinstance(p['bone'], np.ndarray) and nm[p['bone']] not in SOFT: p['bone'] = hide; moved += len(p['tris'])
    print('other Spyder-only shapes now on', HIDE + ':', moved, 'triangles'); P[:] = [p for p in P if len(p['tris'])]
    left = {p['tag'] for p in P} & set(SPYDER); assert all(nm[p['bone']] in SOFT + (HIDE,) for p in P if p['tag'] in left)
    # the coupe: every shape the Spyder lacks
    C = []; drop = {}
    for p in only:
        q = p['pos'] * S + t; m = p['mesh']; s = surface(m, p['mat'])
        if m == 'r8_int': k = missing(q, T(A, 'r8_int.001')); q = q[k]; r = p['nrm'][k]
        else: r = p['nrm']
        if s is None or not len(q): drop[p['mat']] = drop.get(p['mat'], 0) + len(q); continue
        r = r * np.sign(S); f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        if (f * r.sum(1)).sum(1).mean() < 0: q, r = q[:, ::-1], r[:, ::-1]
        if m == 'r8_introof':         # the headliner has to face the seats, piece by piece
            _, i = np.unique(np.round(q.reshape(-1, 3) * 4000).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1, 3); from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
            lb = connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), shape=(i.max() + 1,) * 2), False)[1][i[:, 0]]; f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); to = (f * (np.array([0, .1, .35]) - q.mean(1))).sum(1); q, r = q.copy(), r.copy(); n = 0
            for u in np.unique(lb):
                k = lb == u
                if to[k].sum() < 0: q[k] = q[k][:, ::-1]; r[k] = -r[k][:, ::-1]; n += k.sum()
            print('   headliner', p['mat'], len(q), 'triangles,', n, 'turned to the seats')
        r = r / (np.linalg.norm(r, axis=2)[:, :, None] + 1e-20); C.append(dict(kind=s[0], surf=s[1], bone=0, pos=q.reshape(-1, 3), nrm=r.reshape(-1, 3), tris=np.arange(3 * len(q)).reshape(-1, 3), tag=m, w=None))
    C += [behind(p) for p in C if p['kind'] == 'louvre']; badge = skin(P, B, S, t, nm.index('splitter_r')); P[:] = [p for p in P if len(p['tris'])]
    print('coupe:', sum(len(p['tris']) for p in C), 'triangles from', sorted({p['tag'] for p in C}), '| flat pictures left out:', sum(drop.values())); pickle.dump(D, open(sys.argv[5], 'wb')); pickle.dump(dict(parts=C, bumper=badge), open(sys.argv[6], 'wb'))
if __name__ == '__main__': main()
