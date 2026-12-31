"""The coupe's V10 under the Spyder's cover, on the bone the game shakes. Runs after r8_coupe.py, before r8_inside.py.

  python -I r8_engine.py <parts.pkl> <coupe-parts.pkl> <new parts.pkl> <new coupe-parts.pkl> <folder with comet7*.zft>

The author made the detailed engine for the coupe only. The Spyder gets a copy, lower, without the cross brace, cut to what fits under the
cover and under the folded top. `engineblock` is the bone the Comet's engine hangs on; the game's program knows its name. The block (both
cars) goes on `engine_mesh`, the Spyder's V10 on `engine_belt`: both are children of it, and the hard top hides the second one.

The rear part of the cover, which stays when the top folds, goes on the Comet's engine lid (`bonnet`). It is hinged at the joint to the front
part and its rear end comes up, when the player opens the engine. A bar with two bent arms carries it. They turn with it about the bar, so they
are right at any angle; a strut would have to change its length, and only the game's own front lid has parts for that.
"""
import os, pickle, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from scipy import ndimage as nd; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
# the V10 sits this much lower than in the coupe, the coolant tank a little more; height at which the walls round the engine end. CENTRE: the cover's own joint, inside the Comet's dent zones for its lid. The latches are where the Comet has them
DOWN = .075; TANK = .020; WALL = .335; HINGE = (0., -1.320, .510); LATCH = (0., -2.029, .446); CENTRE = (0., -1.85, .47); HOOD_LATCH = (0., 2.152, .119); CELL = .02
def cells(P): return np.clip(((P[:, 0] + 1.) / CELL).astype(int), 0, 99), np.clip(((P[:, 1] + 2.2) / CELL).astype(int), 0, 99)
def spread(T, k=8): w = np.array([(i, j, k - i - j) for i in range(k + 1) for j in range(k + 1 - i)]) / k; return np.einsum('wk,tkc->twc', w, T).reshape(-1, 3)
def lowest(T): H = np.full((100, 100), 9.); P = spread(T); np.minimum.at(H, cells(P), P[:, 2]); return nd.minimum_filter(H, 3)
def folded(P, nm):
    """the soft top as it lies under the cover"""
    from r8_roof import moves, BONE, Move
    M = moves(np.arange(195) / 30.); K = {nm.index(BONE[k]): k for k in ('S1', 'S2', 'S3', 'fin')}; o = []
    for p in P:
        if p['tag'] != 'soft_top': continue
        q = np.zeros((len(p['pos']), 2))
        for c in range(p['bone'].shape[1]):
            for b in np.unique(p['bone'][:, c]):
                k = (p['bone'][:, c] == b) & (p['w'][:, c] > 0)
                if k.any(): m = M[K[int(b)]]; q[k] += p['w'][k, c][:, None] * Move(m.a[-1:], m.p, m.d[-1:])(p['pos'][k][:, 1:])[0]
        o.append(np.c_[p['pos'][:, 0], q][p['tris']])
    return np.concatenate(o)
def pieces(T):
    _, i = np.unique(np.round(T.reshape(-1, 3) * 4000).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1, 3); return connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 0]], np.r_[i[:, 1], i[:, 2]])), shape=(i.max() + 1,) * 2), False)[1][i[:, 0]]
def clip(q, r, axis, at, sign):
    """cut triangles straight at a plane; sign 1 keeps what is below it"""
    Q, R = [], []
    for t, n in zip(q, r):
        d = (at - t[:, axis]) * sign
        if (d >= 0).all(): Q.append(t); R.append(n); continue
        if (d < 0).all(): continue
        v, m = [], []
        for k in range(3):
            j = (k + 1) % 3
            if d[k] >= 0: v.append(t[k]); m.append(n[k])
            if (d[k] >= 0) != (d[j] >= 0): f = d[k] / (d[k] - d[j]); v.append(t[k] + (t[j] - t[k]) * f); m.append(n[k] + (n[j] - n[k]) * f)
        for k in range(1, len(v) - 1): Q.append(np.array([v[0], v[k], v[k + 1]])); R.append(np.array([m[0], m[k], m[k + 1]]))
    return np.array(Q).reshape(-1, 3, 3), np.array(R).reshape(-1, 3, 3)
def lining(rear, nu=40, nv=26, thick=.012):
    """a smooth inside for the rear part of the cover, in place of the rough one that nobody could see before: a net from edge to edge, just
    under its lowest points"""
    from r8_roof import SEAM
    T = np.concatenate([p['pos'][p['tris']] for p in rear if p['tag'] != 'lid_inner']); G = spread(T, 16); ax = abs(G[:, 0]); h = .02; o = G[:, :2].min(0) - 3 * h; n = np.ceil((G[:, :2].max(0) - o) / h).astype(int) + 4; H = np.full(n, 9.); c = ((G[:, :2] - o) / h).astype(int); np.minimum.at(H, (c[:, 0], c[:, 1]), G[:, 2]); near = nd.distance_transform_edt(H > 8, return_distances=False, return_indices=True); H = H[tuple(near)]
    H = np.minimum(nd.gaussian_filter(nd.minimum_filter(H, 5), 1.6), nd.minimum_filter(H, 3)); net = lambda x, y: nd.map_coordinates(H, [(x - o[0]) / h - .5, (y - o[1]) / h - .5], order=1, mode='nearest')
    X = np.linspace(0, ax.max() - .004, 40); back = np.array([G[abs(ax - x) < .012, 1].min() for x in X]); back = nd.gaussian_filter1d(back, 1.); y_f = lambda x: np.interp(x, *SEAM); y_b = lambda x: np.interp(x, X, back); Ys = np.linspace(G[:, 1].min() + .02, G[:, 1].max() - .02, 40); wide = np.array([ax[abs(G[:, 1] - y) < .012].max() for y in Ys]); g_ = np.nonzero(wide > wide.max() - .035)[0]; wide[:g_[0]] = wide[g_[0]]; wide[g_[-1]:] = wide[g_[-1]]; inset = .003          # both ends are bowed: there the corners count
    V = []; hull = __import__('scipy.spatial', fromlist=['cKDTree']).cKDTree(G[:, :2])
    for v in np.linspace(0, 1, nv):
        for u_ in np.linspace(-1, 1, nu):
            x = u_ * ax.max(); 
            for _ in range(4): y = y_f(abs(x)) + (y_b(abs(x)) - y_f(abs(x))) * v; x = u_ * (np.interp(y, Ys, wide) - inset)
            y = y_f(abs(x)) - inset + (y_b(abs(x)) - y_f(abs(x)) + 2 * inset) * v; edge = v in (0, 1) or abs(u_) == 1; i = hull.query([x, y], k=6)[1]; V.append((x, y, (G[i, 2].min() if edge else min(float(net(np.array([x]), np.array([y]))[0]), G[i, 2].min())) - thick))
    V = np.array(V); i = np.arange(nu * nv).reshape(nv, nu); a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1])); F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]); f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if f[:, 2].mean() > 0: F = F[:, ::-1]; f = -f
    N = np.zeros_like(V); [np.add.at(N, F[:, k], f) for k in range(3)]; N /= np.linalg.norm(N, axis=1)[:, None] + 1e-20
    for p in rear:
        if p['tag'] == 'lid_inner': p['tris'] = p['tris'][(abs(p['nrm'][p['tris']][:, :, 2]) < 1e-6).all(1)]          # only its closed edges stay
    return dict(kind='engine', surf='09', bone=None, pos=V, nrm=N, tris=F, tag='lid_inner', w=None)
def shields(P, nm):
    """dark walls between the engine and the wheels, from the inner edge of the rear wings down: without them one sees the ground past the engine"""
    T = np.concatenate([p['pos'][p['tris']] for p in P if p['tag'].startswith('SM_Fender') and p['kind'] == 'paint']); G = spread(T, 10); O = []
    for s in (-1, 1):
        q = G[G[:, 0] * s > 0] * [s, 1, 1]; Y = np.linspace(-.70, -1.90, 40); top = []          # further back it would come out in the tail lamp
        for y in Y: k = (abs(q[:, 1] - y) < .02) & (q[:, 2] > .33) & (q[:, 0] < .80) & (q[:, 0] > .640); top.append(q[k][q[k][:, 0].argmin()] if k.any() else [np.nan] * 3)
        top = np.array(top); ok = np.isfinite(top[:, 0]); assert ok.mean() > .7; top = np.stack([np.interp(-Y, -Y[ok], top[ok, j]) for j in range(3)], 1); top[:, 1] = Y; top[:, 0] = nd.gaussian_filter1d(top[:, 0], 1.5) + .004; lid = lowest(np.concatenate([p['pos'][p['tris']] for p in P if p['tag'] == 'lid_inner' or p['tag'].startswith('SM_Trunk')])); top[:, 2] = np.minimum(nd.gaussian_filter1d(top[:, 2], 1.5) - .004, lid[cells(top * [s, 1, 1])] - .006); foot = top.copy(); foot[:, 2] = .20; f_ = np.clip((-1.05 - Y) / .12, 0, 1); foot[:, 0] = foot[:, 0] * (1 - f_) + np.clip(foot[:, 0], .660, .692) * f_          # upright at the front, where the folded top lies beside it
        V = np.concatenate([top, foot]) * [s, 1, 1]; n = len(Y); F = np.array([f for i in range(n - 1) for f in ((i, i + 1, n + i), (i + 1, n + i + 1, n + i))]); f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        if f[:, 0].mean() * s > 0: F = F[:, ::-1]          # they face the engine
        N = np.tile([-s * .95, 0, .3], (len(V), 1)); O.append(dict(kind='engine', surf='09', bone=nm.index('fuel_tank'), pos=V, nrm=N / np.linalg.norm(N[0]), tris=F, tag='bay_side', w=None))
    return O
def beam(C, U, a, b, surf, bone, tag='flap_hinge'):
    """a bar of a x b along the points C; U: the direction of its side a"""
    C = np.asarray(C, float); t = np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; U = np.asarray(U, float) - 0 * t; W = np.cross(t, U); W /= np.linalg.norm(W, axis=1)[:, None]; P, N, F = [], [], []; n = len(C)
    for u, w, d in ((1, 1, 0), (1, -1, 1), (-1, -1, 2), (-1, 1, 3)):
        u2, w2 = ((1, -1), (-1, -1), (-1, 1), (1, 1))[d]; q0, q1 = (C + U * a / 2 * x + W * b / 2 * y for x, y in ((u, w), (u2, w2))); m = (q0 + q1) / 2 - C; m /= np.linalg.norm(m, axis=1)[:, None]; k = len(P); P += [*q0, *q1]; N += [*m, *m]
        for i in range(n - 1): F += [(k + i, k + i + 1, k + n + i), (k + i + 1, k + n + i + 1, k + n + i)]
    for i, s in ((0, -1), (n - 1, 1)): k = len(P); P += [C[i] + U[i] * a / 2 * x + W[i] * b / 2 * y for x, y in ((1, 1), (1, -1), (-1, -1), (-1, 1))]; N += [t[i] * s] * 4; F += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    P, N, F = np.array(P), np.array(N), np.array(F); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); back = (f * N[F].sum(1)).sum(1) < 0; F[back] = F[back][:, ::-1]; return dict(kind='engine', surf=surf, bone=bone, pos=P, nrm=N, tris=F, tag=tag, w=None)
def rod(x0, x1, y, z, r, surf, bone, k=14, tag='flap_hinge'):
    """a round bar across the car"""
    a = np.arange(k) * 2 * np.pi / k; c = np.c_[a * 0, np.cos(a), np.sin(a)]; A, B = (np.array([x, y, z]) + c * r for x in (x0, x1)); i = np.arange(k); j = (i + 1) % k; P = np.concatenate([A, B, A, B]); N = np.concatenate([c, c, c * 0 + [-1, 0, 0], c * 0 + [1, 0, 0]]); F = np.concatenate([np.stack([i, j, k + i], 1), np.stack([j, k + j, k + i], 1), np.stack([i * 0, i, j], 1)[1:-1] + 2 * k, np.stack([i * 0, i, j], 1)[1:-1] + 3 * k])
    f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); back = (f * N[F].sum(1)).sum(1) < 0; F[back] = F[back][:, ::-1]; return dict(kind='engine', surf=surf, bone=bone, pos=P, nrm=N, tris=F, tag=tag, w=None)
def hinge(under, flap, body, x=.33):
    """the bar the rear part of the cover turns on, held at both ends, and its two arms. Each arm goes down first and then
    back, so that it passes under the edge of the front part up to about 75 degrees"""
    y, z = HINGE[1:]; u = lambda y_: float(under[cells(np.array([[x, y_, 0.]]))][0]); O = [rod(-.415, .415, y, z, .0075, '1f', body)]; from scipy.interpolate import PchipInterpolator
    K = np.array([(y, z), (y - .006, z - .045), (y - .024, z - .083), (y - .075, z - .094), (y - .125, z - .080), (y - .175, z - .060), (-1.56, u(-1.56) - .010), (-1.67, u(-1.67) - .010)]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]; c = PchipInterpolator(s, K)(np.linspace(0, s[-1], 26))
    for g in (-1, 1):
        O += [beam(np.c_[np.full(len(c), g * x), c], (1, 0, 0), .010, .020, '08', flap), rod(g * x - .013, g * x + .013, y, z, .015, '08', flap)]          # the arm and its eye on the bar
        O += [beam([(g * x, v, u(v) - .003) for v in np.linspace(-1.55, -1.68, 6)], (1, 0, 0), .046, .005, '08', flap)] + [beam([(g * x + e, v, u(v) - .012), (g * x + e, v, u(v) - .004)], (1, 0, 0), .010, .010, '1f', flap) for e in (-.015, .015) for v in (-1.575, -1.655)]          # its plate under the cover, four bolts
        O += [beam([(g * .412, y + .004, z + .002), (g * .414, y - .010, z - .030), (g * .418, y - .040, z - .090), (g * .422, y - .058, z - .160), (g * .424, y - .062, z - .240), (g * .424, y - .062, z - .380)], (1, 0, 0), .010, .024, '09', body), rod(g * .412 - .008, g * .412 + .008, y, z, .014, '09', body)]          # the holder, down behind the air box; further out the folded wings need the room
    return O
def main():
    from zft import Zft
    D, C = (pickle.load(open(f, 'rb')) for f in sys.argv[1:3]); P = D['parts']; nm = [b['name'] for b in Zft(os.path.join(sys.argv[5], 'comet7_hi.zft'), 415568).bones]; block, own, body = (nm.index(n) for n in ('engine_mesh', 'engine_belt', 'fuel_tank')); rigid = lambda p: not isinstance(p['bone'], np.ndarray); assert not any(rigid(p) and p['bone'] in (block, own) for p in P)
    n = 0
    for p in P:
        if p['tag'] == 'r8_engine': p['bone'] = block; n += len(p['tris'])
    pipes = [p for p in P if p['tag'] == 'r8_intake_pipe_na']; P[:] = [p for p in P if p['tag'] != 'r8_intake_pipe_na']; C['parts'] += [{**p, 'bone': 0} for p in pipes]; print('block: %d triangles on engine_mesh | pipes that end in the air: %d triangles, now only in the coupe' % (n, sum(len(p['tris']) for p in pipes)))
    lid = lowest(np.concatenate([p['pos'][p['tris']] for p in P if p['tag'] == 'lid_inner' or p['tag'].startswith('SM_Trunk')])); top = lowest(folded(P, nm)); room = np.minimum(lid - .012, top - .010)
    E = [p for p in C['parts'] if p['tag'] == 'r8_enginebay']; T, N = (np.concatenate([p[f][p['tris']] for p in E]) for f in ('pos', 'nrm')); S = np.concatenate([np.full(len(p['tris']), p['surf']) for p in E]); L = pieces(T); put = {own: [], body: []}; left = dict(brace=0, small=0, loose=0, vents=0); cut = 0; touch = []
    for l in np.unique(L):
        k = L == l; q, r, s = T[k].copy(), N[k], S[k][0]; lo, hi = q.reshape(-1, 3).min(0), q.reshape(-1, 3).max(0); mid = (lo + hi) / 2; wide = hi - lo; big = wide[0] > .9
        brace = s == '1f' and lo[2] > .425 and mid[1] > -1.42 and hi[1] - lo[1] > .10 or s == '08' and wide[0] > .7 and wide[1] < .05 or abs(mid[0]) > .33 and lo[2] > .405 and wide[2] < .06 and mid[1] < -1.36       # the cross, the bar behind it, bolts and brackets
        if brace: left['brace'] += k.sum(); continue
        if len(q) < 12 and s == '1f' or hi[2] > .52 and not big or abs(mid[0]) > .43 and not big: left['small'] += k.sum(); continue          # screws, catches and rings on the coupe's side panels
        if len(q) > 80 and s == '08' and wide[1] < .12 and mid[1] > -.80 and mid[0] < -.25 or s == '08' and mid[0] < -.25 and mid[1] > -.78 or wide[0] > .5 and wide[1] < .03 and not big: left['loose'] += k.sum(); continue          # two hoses that end at the coupe's side panel, and a wire
        if .13 < abs(mid[0]) < .38 and lo[1] > -1.80 and hi[1] < -1.67 and lo[2] > .38: left['vents'] += k.sum(); continue          # the boxes under the coupe's outer vents
        q[:, :, 2] -= DOWN + (TANK if .28 < mid[0] < .33 and -.92 < mid[1] < -.88 and lo[2] > .34 else 0); h = room[cells(q.reshape(-1, 3))].reshape(-1, 3)
        if big:                                                 # the wall round the engine, much too high here: ends under the cover
            n = len(q); q, r = clip(q, r, 1, -.80, 1); q, r = clip(q, r, 2, WALL, 1); cut += n - len(q); e_ = np.linalg.norm(q - np.roll(q, 1, 1), axis=2).max(1); ok = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > .012 * e_ ** 2; q, r = q[ok], r[ok]          # no slivers
        else: over = (q[:, :, 2] - h).max(); touch.append((round(float(over) * 1000), int(l), s, q.reshape(-1, 3).min(0).round(2).tolist(), q.reshape(-1, 3).max(0).round(2).tolist()))
        if len(q): put[body if big else own].append((s, q, r))
    for b, X in put.items():
        for s in sorted({x[0] for x in X}): q, r = (np.concatenate([x[i] for x in X if x[0] == s]) for i in (1, 2)); P.append(dict(kind='engine', surf=s, bone=b, pos=q.reshape(-1, 3), nrm=r.reshape(-1, 3), tris=np.arange(3 * len(q)).reshape(-1, 3), tag='v10' if b == own else 'v10_wall', w=None)); print('   %s, surface %s: %d triangles' % (nm[b], s, len(q)))
    print('left out:', left, '| triangles fewer in the walls:', cut); print('closest to the cover or the folded top (mm over the limit, which has 12 and 10 mm to spare):', sorted(touch)[::-1][:8])
    rear = [p for p in P if rigid(p) and p['bone'] == body and (p['tag'] == 'lid_inner' or p['tag'].startswith('SM_Trunk'))]; flap = nm.index('bonnet_mesh'); assert not any(rigid(p) and nm[p['bone']].startswith('bonnet') for p in P)
    new = lining(rear); rear.append(new); P.append(new); P.extend(shields(P, nm)); P.extend(hinge(lowest(new['pos'][new['tris']]), flap, body)); P[:] = [p for p in P if len(p['tris'])]; rear = [p for p in rear if len(p['tris'])]
    for p in rear: p['bone'] = flap
    D['to'].update(bonnet=np.array(HINGE), bonnet_mesh=np.array(CENTRE), bonnet_latch=np.array(LATCH), bonnet_lock=np.array(LATCH), boot_latch=np.array(HOOD_LATCH), boot_breakin=np.array(HOOD_LATCH) + [0, -.006, .002]); print('rear part of the cover: %d triangles, hinge at Y %.3f Z %.3f' % (sum(len(p['tris']) for p in rear), *HINGE[1:]))
    pickle.dump(D, open(sys.argv[3], 'wb')); pickle.dump(C, open(sys.argv[4], 'wb'))
if __name__ == '__main__': main()
