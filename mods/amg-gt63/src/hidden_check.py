"""Flecks: does an inside or a piece of the hidden structure come out through the panel in front of it? python mods/amg-gt63/src/hidden_check.py <parts.pkl>

Looks at the closed, undamaged car from 60 sides, fronts only, as the game draws. A fleck is a place where something hidden lies up to 6 mm in FRONT
of what the car shows there without it. (What is seen through grille, arches and windows lies far from the next surface and doesn't count.)
"""
import collections, os, pickle, sys; sys.dont_write_bytecode = True; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src', 'car-tools')]
import numpy as np; from numba import njit, prange
from gt63_shape import around, _axes
@njit(parallel=True, cache=True, fastmath=True)
def look(t, c, hid, A, step, W, out):
    for k in prange(len(A)):
        z = np.full((2, W, W), np.float32(1e9)); who = np.full((W, W), -1, np.int32)
        for i in range(len(t)):
            p = np.empty((3, 3), np.float32)
            for a in range(3):
                for b in range(3): p[a, b] = (t[i, a, 0] - c[0]) * A[k, b, 0] + (t[i, a, 1] - c[1]) * A[k, b, 1] + (t[i, a, 2] - c[2]) * A[k, b, 2]
            nx = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[1, 1] - p[0, 1]) * (p[2, 0] - p[0, 0])
            if nx * A[k, 3, 0] <= 0: continue
            q = p[:, :2] / step + W / 2; a = max(0, int(np.ceil(q[:, 0].min()))); b = min(W - 1, int(np.floor(q[:, 0].max()))); e = max(0, int(np.ceil(q[:, 1].min()))); f = min(W - 1, int(np.floor(q[:, 1].max()))); D = (q[1, 1] - q[2, 1]) * (q[0, 0] - q[2, 0]) + (q[2, 0] - q[1, 0]) * (q[0, 1] - q[2, 1])
            if a > b or e > f or abs(D) < 1e-9: continue
            for y in range(e, f + 1):
                for x in range(a, b + 1):
                    u = ((q[1, 1] - q[2, 1]) * (x - q[2, 0]) + (q[2, 0] - q[1, 0]) * (y - q[2, 1])) / D; v = ((q[2, 1] - q[0, 1]) * (x - q[2, 0]) + (q[0, 0] - q[2, 0]) * (y - q[2, 1])) / D; w = 1 - u - v
                    if u < 0 or v < 0 or w < 0: continue
                    d = u * p[0, 2] + v * p[1, 2] + w * p[2, 2]; h = hid[i]
                    if d < z[h, y, x]:
                        z[h, y, x] = d
                        if h: who[y, x] = i
        for y in range(W):
            for x in range(W):
                if who[y, x] >= 0 and z[1, y, x] < z[0, y, x] - .00005 and z[0, y, x] - z[1, y, x] < .006: out[k, who[y, x]] += 1
def flecks(P):
    """-> pixels for every triangle of the parts that are not glass, and which part each triangle is of"""
    k = [i for i, p in enumerate(P) if p['kind'] not in ('glass', 'lamp_glass')]; v = np.concatenate([P[i]['pos'][P[i]['tris']] for i in k]).astype('f4'); own = np.repeat(k, [len(P[i]['tris']) for i in k]); hid = np.array([p['tag'] == 'inside' or p['kind'] == 'frame' for p in P])[own].astype('i4')
    c = (v.reshape(-1, 3).min(0) + v.reshape(-1, 3).max(0)) / 2; step = .003; W = int(np.linalg.norm(np.ptp(v.reshape(-1, 3), axis=0)) / step) + 2; dirs = around(60, -.12); A = np.zeros((len(dirs), 4, 3), 'f4')
    for i, d in enumerate(dirs): a = _axes(-d); A[i, :3] = a; A[i, 3, 0] = np.sign(np.cross(a[0], a[1]) @ d)          # the way a front turns in this view
    out = np.zeros((len(dirs), len(v)), 'i4'); look(v, c.astype('f4'), hid, A, step, W, out); return out.sum(0), own, v, len(dirs)
def settle(P, tags=('inner wing', 'lock carrier'), say=print):
    """the few triangles of these sheets that come out through the paint go. (Pushing them back made it worse: at a corner the way back isn't clear)"""
    n, own, v, _ = flecks(P)
    for i, p in enumerate(P):
        if p['tag'] in tags and p['kind'] == 'frame':
            k = n[own == i] > 2
            if k.any(): say('through the paint: %d triangles of %s, %d pixels, taken out' % (k.sum(), p['tag'], n[own == i][k].sum())); P[i] = dict(p, tris=p['tris'][~k])
    return P
def without(P, say=print):
    """the insides that would show as flecks go"""
    n, own, _, _ = flecks(P); gone = 0
    for i, p in enumerate(P):
        if p['tag'] == 'inside': k = n[own == i] == 0; gone += int((~k).sum()); p['tris'] = p['tris'][k]
    say('insides taken out because they would show:', gone); return [p for p in P if len(p['tris'])]
if __name__ == '__main__':
    P = pickle.load(open(sys.argv[1], 'rb'))['parts']; n, own, v, views = flecks(P); print('flecks:', int(n.sum()), 'pixels in', views, 'views'); T = collections.defaultdict(list)
    for i in np.flatnonzero(n): T[P[own[i]]['tag'], P[own[i]]['bone']].append((n[i], v[i].mean(0)))
    for k, L in sorted(T.items(), key=lambda t: -sum(x[0] for x in t[1]))[:16]: b = max(L, key=lambda x: x[0]); print('%6d on %s, %d triangles, most at %s' % (sum(x[0] for x in L), k, len(L), b[1].round(2).tolist()))
