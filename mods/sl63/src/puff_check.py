"""Where rounding off (round_off, near model) moves the car's skin away from the mod's own shape. Build 15 had the silver strip behind the doors puffed up by 12 mm (the author saw a blob).
  python -I mods/sl63/src/puff_check.py [wreck.pkl] [limit in mm]"""
import collections, os, pickle, sys; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); ROOT = os.path.abspath(HERE + '/../../..').replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', HERE]
import numpy as np; from scipy.spatial import cKDTree
from sl63_roof import beam
def near(p, a, b, c):
    """distance of points to triangles, pairwise"""
    ab, ac, ap = b - a, c - a, p - a; d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1); d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1); D = d00 * d11 - d01 ** 2; D = np.where(abs(D) < 1e-18, 1e-18, D); v = (d11 * d1 - d01 * d2) / D; w = (d00 * d2 - d01 * d1) / D; ins = (v >= 0) & (w >= 0) & (v + w <= 1); q = a + ab * v[:, None] + ac * w[:, None]; o = np.linalg.norm(p - q, axis=1); o[~ins] = 9
    for x, y in ((a, b), (b, c), (c, a)): e = y - x; t = np.clip(((p - x) * e).sum(1) / np.maximum((e * e).sum(1), 1e-18), 0, 1); o = np.minimum(o, np.linalg.norm(p - x - e * t[:, None], axis=1))
    return o
def off(q, a):
    """how far points are from a shape. Big triangles are found by many points on them, not only their middle"""
    e = np.linalg.norm(a - np.roll(a, 1, 1), axis=2).max(1); P, I = [a.mean(1)], [np.arange(len(a))]
    for n, k in ((3, e > .02), (8, e > .06), (20, e > .2)):
        u, v = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n); g = u + v <= 1.0001; u, v = u[g], v[g]; i = np.flatnonzero(k); P.append((a[i, None, 0] + (a[i, None, 1] - a[i, None, 0]) * u[:, None] + (a[i, None, 2] - a[i, None, 0]) * v[:, None]).reshape(-1, 3)); I.append(np.repeat(i, len(u)))
    P, I = np.concatenate(P), np.concatenate(I); _, j = cKDTree(P).query(q, min(24, len(P))); j = I[j.reshape(len(q), -1)]; o = np.full(len(q), 9.)
    for i in range(j.shape[1]): o = np.minimum(o, near(q, *(a[j[:, i], x] for x in range(3))))
    return o
def main():
    W = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else ROOT + '/mods/sl63/work/pkl/wreck.pkl', 'rb')); lim = float(sys.argv[2]) if len(sys.argv) > 2 else 3; key = lambda p: (p['tag'], p['bone'], str(p['surf'])); A, B = collections.defaultdict(list), collections.defaultdict(list); [A[key(p)].append(p['pos'][p['tris']]) for p in W['parts']]; [B[key(p)].append(p['pos'][p['tris']]) for p in W['round']]; rows = []
    for k in B:
        if k[0] == 'inside': continue          # made after the rounding
        a, b = np.concatenate(A[k]), np.concatenate(B[k])
        if len(a) == len(b): continue
        q = np.unique(b.reshape(-1, 3).round(5), axis=0); o = off(q, a)
        big = o > lim / 1000
        if big.any(): c = beam(q[o.argmax()][None])[0]; rows.append((o.max() * 1000, int(big.sum()), len(q), k, c.round(2).tolist()))
    print('pieces puffed up by more than %.0f mm: %d' % (lim, len(rows))); [print('%5.1f mm, %4d of %5d points  %s at %s' % r) for r in sorted(rows, key=lambda r: -r[0])[:28]]
if __name__ == '__main__': main()
