"""After round_off (mods/amg-gt63/src/gt63_shape.py): no point further from the mod's own shape than a rounding needs.

A model's shading normals often lean far away from its faces (a flat strip shaded like a bead). round_off takes them for the true shape and blows such pieces up: 12 mm on the SL63's
silver strip behind the doors, a blob in the game (build 15). settle(before, after) pulls every point back to within `most` of the old skin, on narrow pieces to `share` of their width.
"""
import numpy as np; from scipy.spatial import cKDTree
def closest(p, a, b, c):
    """the nearest point of triangles, pairwise. -> points, distances"""
    ab, ac, ap = b - a, c - a, p - a; d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1); d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1); D = d00 * d11 - d01 ** 2; D = np.where(abs(D) < 1e-18, 1e-18, D); v = (d11 * d1 - d01 * d2) / D; w = (d00 * d2 - d01 * d1) / D
    q = a + ab * v[:, None] + ac * w[:, None]; o = np.linalg.norm(p - q, axis=1); o[~((v >= 0) & (w >= 0) & (v + w <= 1))] = 9.
    for x, y in ((a, b), (b, c), (c, a)): e = y - x; t = np.clip(((p - x) * e).sum(1) / np.maximum((e * e).sum(1), 1e-18), 0, 1); r = x + e * t[:, None]; l = np.linalg.norm(p - r, axis=1); k = l < o; q[k], o[k] = r[k], l[k]
    return q, o
def nearest(q, a, look=24):
    """points -> (nearest place on the triangles a, distance, which triangle)"""
    e = np.linalg.norm(a - np.roll(a, 1, 1), axis=2).max(1); P, I = [a.mean(1)], [np.arange(len(a))]
    for n, k in ((3, e > .02), (8, e > .06), (20, e > .2)):          # big ones by many points on them
        u, v = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n); g = u + v <= 1.0001; u, v = u[g], v[g]; i = np.flatnonzero(k); P.append((a[i, None, 0] + (a[i, None, 1] - a[i, None, 0]) * u[:, None] + (a[i, None, 2] - a[i, None, 0]) * v[:, None]).reshape(-1, 3)); I.append(np.repeat(i, len(u)))
    P, I = np.concatenate(P), np.concatenate(I); _, j = cKDTree(P).query(q, min(look, len(P)), workers=4); j = I[j.reshape(len(q), -1)]; o = np.full(len(q), 9.); at = q.copy(); who = j[:, 0].copy()
    for i in range(j.shape[1]): r, l = closest(q, *(a[j[:, i], x] for x in range(3))); k = l < o; at[k], o[k], who[k] = r[k], l[k], j[k, i]
    return at, o, who
def settle(before, after, most=.002, share=.05, say=print):
    """parts before and after the rounding -> the parts after, held close to the shape before. Each piece (tag, joint, surface) to its own; where pieces meet they stay together"""
    key = lambda p: (p['tag'], p['bone'], str(p['surf'])); A = {}; [A.setdefault(key(p), []).append(p['pos'][p['tris']]) for p in before]; A = {k: np.concatenate(v).astype(float) for k, v in A.items()}
    v = np.concatenate([p['pos'] for p in after]).astype(float); n = np.r_[0, np.cumsum([len(p['pos']) for p in after])]; got = v.copy(); far = 0.; G = {}; [G.setdefault(key(p), []).append(np.arange(a, b)) for p, a, b in zip(after, n, n[1:])]
    for k, i in G.items():
        i = np.concatenate(i); a = A[k]; e = np.linalg.norm(a - np.roll(a, 1, 1), axis=2).max(1); high = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) / np.maximum(e, 1e-9); q, j = np.unique(np.round(v[i] * 2e4).astype(np.int64), axis=0, return_inverse=True); j = j.reshape(-1); x = np.zeros((len(q), 3)); x[j] = v[i]
        at, o, who = nearest(x, a); cap = np.minimum(most, np.maximum(share * high[who], .0003)); f = np.minimum(1, cap / np.maximum(o, 1e-12)); far = max(far, float((o - cap).max())); got[i] = np.where((o > cap)[:, None], at + (x - at) * f[:, None], x)[j]
    _, j = np.unique(np.round(v * 2e4).astype(np.int64), axis=0, return_inverse=True); j = j.reshape(-1); c = np.bincount(j); w = np.stack([np.bincount(j, got[:, k]) / c for k in range(3)], 1)[j]; say('held back after the rounding: %d of %d points, the furthest by %.1f mm' % ((np.linalg.norm(w - v, axis=1) > 1e-6).sum(), len(v), 1000 * far))
    return [dict(p, pos=w[a:b].astype(p['pos'].dtype)) for p, a, b in zip(after, n, n[1:])]
