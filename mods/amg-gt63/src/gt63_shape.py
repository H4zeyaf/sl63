"""Two steps before the models are written: leave out what nobody can see, and round off what is faceted.

visible(P): looks at the car from all sides, closed and with hood, boot lid and doors off, at each of those by itself, and from inside.
            A triangle no picture shows, and whose neighbours don't show either, goes. Glass and lamp lenses hide nothing.
backs(P):   triangles whose back shows, from outside, on the wreck or on a part that lies on the road. The game draws fronts only.
round_off(P): splits edges that cut a corner off the curve their normals describe (PN triangles), on all panels at once so no gaps open.
"""
import collections
import numpy as np
from numba import njit, prange, set_num_threads
import os; set_num_threads(max(1, min(12, (os.cpu_count() or 8) - 4)))          # leaves the computer usable

@njit(cache=True, fastmath=True)
def _raster(p, on, W, H, seen):
    """p: triangles x 3 x (x, y, depth) in pixels, nearest wins. Counts the pixels of each triangle into seen"""
    z = np.full((H, W), np.float32(1e9)); who = np.full((H, W), -1, np.int32)
    for i in range(len(p)):
        if not on[i]: continue
        x0, y0, z0 = p[i, 0]; x1, y1, z1 = p[i, 1]; x2, y2, z2 = p[i, 2]
        if not (z0 > .02 and z1 > .02 and z2 > .02): continue
        a = max(0, int(np.ceil(min(x0, x1, x2)))); b = min(W - 1, int(np.floor(max(x0, x1, x2)))); c = max(0, int(np.ceil(min(y0, y1, y2)))); d = min(H - 1, int(np.floor(max(y0, y1, y2))))
        if a > b or c > d: continue
        D = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(D) < 1e-12: continue
        for y in range(c, d + 1):
            for x in range(a, b + 1):
                u = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / D; v = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / D; w = 1 - u - v
                if u < 0 or v < 0 or w < 0: continue
                q = u * z0 + v * z1 + w * z2
                if q < z[y, x]: z[y, x] = q; who[y, x] = i
    for y in range(H):
        for x in range(W):
            if who[y, x] >= 0: seen[who[y, x]] += 1
@njit(parallel=True, cache=True)
def _all(q, on, W, H, out):
    for k in prange(len(q)): _raster(q[k], on, W, H, out[k])

@njit(cache=True, fastmath=True)
def _raster_back(p, on, front, W, H, seen):
    """like _raster, but counts the pixels in which the nearest triangle shows its back. front: the sign of a front in this view"""
    z = np.full((H, W), np.float32(1e9)); who = np.full((H, W), -1, np.int32)
    for i in range(len(p)):
        if not on[i]: continue
        x0, y0, z0 = p[i, 0]; x1, y1, z1 = p[i, 1]; x2, y2, z2 = p[i, 2]
        a = max(0, int(np.ceil(min(x0, x1, x2)))); b = min(W - 1, int(np.floor(max(x0, x1, x2)))); c = max(0, int(np.ceil(min(y0, y1, y2)))); d = min(H - 1, int(np.floor(max(y0, y1, y2))))
        if a > b or c > d: continue
        D = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(D) < 1e-12: continue
        for y in range(c, d + 1):
            for x in range(a, b + 1):
                u = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / D; v = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / D; w = 1 - u - v
                if u < 0 or v < 0 or w < 0: continue
                q = u * z0 + v * z1 + w * z2 + (np.float32(.0004) if D * front < 0 else np.float32(0))
                if q < z[y, x]: z[y, x] = q; who[y, x] = i
    for y in range(H):
        for x in range(W):
            i = who[y, x]
            if i >= 0:
                D = (p[i, 1, 1] - p[i, 2, 1]) * (p[i, 0, 0] - p[i, 2, 0]) + (p[i, 2, 0] - p[i, 1, 0]) * (p[i, 0, 1] - p[i, 2, 1])
                if D * front < 0: seen[i] += 1
@njit(parallel=True, cache=True)
def _all_back(q, on, front, W, H, out):
    for k in prange(len(q)): _raster_back(q[k], on, front, W, H, out[k])
def back_views(v, on, dirs, step=.004):
    n = np.zeros(len(v), np.int64); k = np.flatnonzero(on)
    if not len(k): return n
    t = v[k].astype(np.float32); c = (t.reshape(-1, 3).min(0) + t.reshape(-1, 3).max(0)) / 2; R = np.linalg.norm(np.ptp(t.reshape(-1, 3), axis=0)) / 2; step = min(step, 2 * R / 300); W = int(2 * R / step) + 2; yes = np.ones(len(k), np.bool_)
    A = _axes(-dirs[0]); probe = np.array([[0, 0, 0], A[0], A[1]]) @ A.T; front = -np.sign(np.cross(probe[1] - probe[0], probe[2] - probe[0])[2]) * np.sign(np.cross(A[0], A[1]) @ -dirs[0]) * -1.
    D = (probe[1, 1] - probe[2, 1]) * (probe[0, 0] - probe[2, 0]) + (probe[2, 0] - probe[1, 0]) * (probe[0, 1] - probe[2, 1]); front = np.sign(D) * np.sign(np.cross(A[0], A[1]) @ dirs[0])          # a triangle whose normal points at the eye
    for a in range(0, len(dirs), 8):
        q = np.stack([((t - c) @ _axes(-d).T.astype(np.float32)) * np.float32([1 / step, 1 / step, 1]) + np.float32([W / 2, W / 2, 10]) for d in dirs[a:a + 8]]); out = np.zeros((len(q), len(k)), np.int32); _all_back(q, yes, float(front), W, W, out); n[k] += out.sum(0)
    return n

def _axes(f):
    f = np.asarray(f, float); f = f / np.linalg.norm(f); r = np.cross(f, [0, 0, 1.]); r = np.array([1., 0, 0]) if np.linalg.norm(r) < 1e-3 else r / np.linalg.norm(r); return np.array([r, np.cross(r, f), f])
def around(n, low): i = np.arange(4 * n) + .5; z = 1 - i / (2 * n); a = np.pi * (1 + 5 ** .5) * i; d = np.c_[np.cos(a) * np.sqrt(np.clip(1 - z * z, 0, 1)), np.sin(a) * np.sqrt(np.clip(1 - z * z, 0, 1)), z]; return d[d[:, 2] > low]
def far_views(v, on, dirs, step=.0028):
    n = np.zeros(len(v), np.int64); k = np.flatnonzero(on); t = v[k].astype(np.float32); c = (t.reshape(-1, 3).min(0) + t.reshape(-1, 3).max(0)) / 2; R = np.linalg.norm(np.ptp(t.reshape(-1, 3), axis=0)) / 2; W = int(2 * R / step) + 2; yes = np.ones(len(k), np.bool_)
    for a in range(0, len(dirs), 8):
        q = np.stack([((t - c) @ _axes(-d).T.astype(np.float32)) * np.float32([1 / step, 1 / step, 1]) + np.float32([W / 2, W / 2, 10]) for d in dirs[a:a + 8]]); out = np.zeros((len(q), len(k)), np.int32); _all(q, yes, W, W, out); n[k] += out.sum(0)
    return n
def near_views(v, on, eyes, size=1100):
    n = np.zeros(len(v), np.int64); k = np.flatnonzero(on); t = v[k]; yes = np.ones(len(k), np.bool_); Q = []
    for e in eyes:
        for f in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, .001, 1), (0, .001, -1)):
            p = (t - e) @ _axes(f).T; z = np.where(p[..., 2] > .02, p[..., 2], -1); Q.append(np.dstack([p[..., 0] / np.abs(z) * size / 2 + size / 2, p[..., 1] / np.abs(z) * size / 2 + size / 2, z]).astype(np.float32))
    for a in range(0, len(Q), 6): q = np.stack(Q[a:a + 6]); out = np.zeros((len(q), len(k)), np.int32); _all(q, yes, size, size, out); n[k] += out.sum(0)
    return n

# what the game breaks off a car: each lies on the road by itself, and lays bare what is under it
LOOSE = {'bumper_f': ('bumper_f', 'plate_f'), 'bumper_r': ('bumper_r', 'plate_r'), 'wing_l': ('wing_lf',), 'wing_r': ('wing_rf',), 'hood': ('bonnet_mesh',), 'boot': ('boot',), 'door_l': ('door_dside_f', 'doorcard_dside_f', 'window_lf'), 'door_r': ('door_pside_f', 'doorcard_pside_f', 'window_rf'), 'mirror_l': ('mirror_l', 'mirrorglass_l', 'indicator_lm'), 'mirror_r': ('mirror_r', 'mirrorglass_r', 'indicator_rm'), 'sills': ('sills',)}
def backs(P, say=print):
    """-> P and, for every triangle whose back can be seen, its inside: matt black, a millimetre and a half behind it"""
    v = np.concatenate([p['pos'][p['tris']] for p in P]); own = np.repeat(np.arange(len(P)), [len(p['tris']) for p in P]); bone = np.array([p['bone'] for p in P]); solid = np.array([p['kind'] not in ('glass', 'lamp_glass', 'emit') for p in P])[own]; part = {k: np.isin(bone, b)[own] for k, b in LOOSE.items()}; n = np.zeros(len(v), np.int64); off = lambda *k: solid & ~np.any([part[x] for x in k], 0)
    for on, dirs in ((solid, around(24, -.3)), (off('hood'), around(20, .1)), (off('boot'), around(20, .1)), (off('door_l', 'door_r', 'mirror_l', 'mirror_r'), around(20, -.1)), (off('bumper_f', 'bumper_r', 'wing_l', 'wing_r', 'hood', 'mirror_l', 'mirror_r'), around(36, -.5)), *((solid & k, around(16, -2)) for k in part.values())): n += back_views(v, on, dirs)
    show = n >= 6
    # two sheets back to back a millimetre apart: an inside would come out through the other one's front (dark flecks on the paint)
    from r8_scratch import points; from scipy.spatial import cKDTree
    f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); f /= np.linalg.norm(f, axis=1)[:, None] + 1e-12
    def covered(k):
        near = np.flatnonzero(solid); q = v[k].reshape(-1, 3); near = near[(v[near].max(1) > q.min(0) - .01).all(1) & (v[near].min(1) < q.max(0) + .01).all(1)]; A, a = points(v[near].reshape(-1, 3).astype(float), np.arange(3 * len(near)).reshape(-1, 3), .005); T = cKDTree(A); B, b = points(v[k].reshape(-1, 3).astype(float), np.arange(3 * len(k)).reshape(-1, 3), .008); d, j = T.query(B, k=12, distance_upper_bound=.009); ok = np.isfinite(d); j = np.where(ok, j, 0); g = f[k][b]
        high = -((A[j] - B[:, None]) * g[:, None]).sum(2); away = -(f[near][a[j]] * g[:, None]).sum(2); hit = (ok & (away > .6) & (high > -.0008) & (high < .005)).any(1); return np.bincount(b[hit], minlength=len(k)) > 0
    u, i = np.unique(np.round(v.reshape(-1, 3) * 1e4).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1, 3); mark = np.zeros(len(u), bool); mark[i[show].ravel()] = True; show |= solid & (mark[i].sum(1) == 3); k = np.flatnonzero(show); c = covered(k); show[k[c]] = False; say(f'insides left out, another sheet lies on them: {int(c.sum()):,}'); out = list(P); at = 0; count = collections.Counter()
    for p in P:
        k = show[at:at + len(p['tris'])]; at += len(k)
        if not k.any(): continue
        q, m = p['pos'][p['tris'][k]], p['nrm'][p['tris'][k]]; count[p['bone']] += int(k.sum()); out.append(dict(kind='cabin' if p['kind'] == 'cabin' else 'trim', surf='2c' if p['kind'] == 'cabin' else '0a', bone=p['bone'], tag='inside', pos=(q - m * .0008)[:, ::-1].reshape(-1, 3), nrm=-m[:, ::-1].reshape(-1, 3), tris=np.arange(3 * int(k.sum())).reshape(-1, 3)))
    say(f'backs that can be seen: {int(show.sum()):,} of {len(v):,} triangles, on', dict(count.most_common(12))); return out

DOORS = ('door_', 'doorcard_', 'mirror_', 'mirrorglass_', 'window_lf', 'window_rf')
def visible(P, say=print):
    """P: the parts of parts.pkl. -> the same without what can't be seen"""
    v = np.concatenate([p['pos'][p['tris']] for p in P]); own = np.repeat(np.arange(len(P)), [len(p['tris']) for p in P]); bone = np.array([p['bone'] for p in P]); solid = np.array([p['kind'] not in ('glass', 'lamp_glass') for p in P])[own]
    of = lambda f: np.array([bool(f(b)) for b in bone])[own]; hood, boot, door = of(lambda b: b == 'bonnet_mesh'), of(lambda b: b in ('boot', 'boot_mesh') or b.startswith('reversinglight')), of(lambda b: b.startswith(DOORS)); n = np.zeros(len(v), np.int64)
    n += far_views(v, solid, around(60, -.4)); n += far_views(v, solid & ~hood, around(45, .15)); n += far_views(v, solid & ~boot, around(45, .05)); n += far_views(v, solid & ~door, around(45, -.05))
    gone = np.isin(bone, sum((LOOSE[k] for k in ('bumper_f', 'bumper_r', 'wing_l', 'wing_r', 'hood', 'mirror_l', 'mirror_r')), ()))[own]; n += far_views(v, solid & ~gone, around(45, -.4)); n += far_views(v, solid & gone, around(30, -2))          # after a crash
    for k in (hood, boot, door): n += far_views(v, solid & k, around(30, -2))
    seat = np.isin(bone, [b for b in bone if b.startswith('seat_')])[own]
    n += far_views(v, solid & seat, around(24, -.3))          # they move
    n += near_views(v, solid, np.array([[-.37, -.2, .50], [.37, -.2, .50], [0, .05, .45], [0, -1.35, .45], [-.37, .1, .3], [.37, .1, .3]]))
    see = (n > 0) | ~solid; u, i = np.unique(np.round(v.reshape(-1, 3) * 1e4).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1, 3)
    for _ in range(2): mark = np.zeros(len(u), bool); mark[i[see].ravel()] = True; see = see | mark[i].sum(1) >= 2          # neighbours stay, so no holes
    out = []; at = 0; lost = collections.Counter()
    for p in P:
        m = see[at:at + len(p['tris'])]; at += len(m); lost[p['tag']] += int((~m).sum())
        if m.any(): out.append(dict(p, tris=p['tris'][m]))
    say(f'not to be seen: {int((~see).sum()):,} of {len(see):,} triangles; most in', dict(lost.most_common(8))); return out

def round_off(P, take, tol=.0005, shortest=.012, rounds=3, say=print):
    """take(p): which parts. tol: how far an edge may cut a corner, in metres"""
    k = [i for i, p in enumerate(P) if take(p)]; v = np.concatenate([P[i]['pos'][P[i]['tris']] for i in k]).astype(float); n = np.concatenate([P[i]['nrm'][P[i]['tris']] for i in k]).astype(float); own = np.repeat(k, [len(P[i]['tris']) for i in k]); before = len(v)
    for r in range(rounds):
        u, i = np.unique(np.round(v.reshape(-1, 3) * 2e4).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1, 3); a, b = i, np.roll(i, -1, 1); lo, hi = np.minimum(a, b), np.maximum(a, b); e, j = np.unique((lo.astype(np.int64) * len(u) + hi).ravel(), return_inverse=True); j = j.reshape(-1, 3)
        A, B, nA, nB = v, np.roll(v, -1, 1), n, np.roll(n, -1, 1); d = B - A; L = np.linalg.norm(d, axis=2); s = -((d * nA).sum(2)[..., None] * nA - (d * nB).sum(2)[..., None] * nB) / 8          # how far the curve's middle is from the edge's
        c = np.bincount(j.ravel(), minlength=len(e)); S = np.stack([np.bincount(j.ravel(), s[..., x].ravel(), len(e)) for x in range(3)], 1) / c[:, None]; Le = np.zeros(len(e)); Le[j.ravel()] = L.ravel(); h = np.linalg.norm(S, axis=1); S *= np.minimum(1, .08 * Le / (h + 1e-12))[:, None]
        cut = ((h > tol) & (Le > shortest))[j]; m = (A + B) / 2 + S[j]; nm = nA + nB; nm /= np.linalg.norm(nm, axis=2)[..., None] + 1e-12; q = cut.sum(1); V, N, O = [v[q == 0]], [n[q == 0]], [own[q == 0]]
        def add(k, tri): V.append(np.stack([t[0][k] for t in tri], 1)); N.append(np.stack([t[1][k] for t in tri], 1)); O.append(own[k])
        c_ = lambda x: (v[:, x % 3], n[:, x % 3]); m_ = lambda x: (m[:, x % 3], nm[:, x % 3])
        for x in range(3):
            k1 = (q == 1) & cut[:, x]
            if k1.any(): add(k1, (c_(x), m_(x), c_(x + 2))); add(k1, (m_(x), c_(x + 1), c_(x + 2)))
            k2 = (q == 2) & ~cut[:, x]          # edges x+1 and x+2 are cut
            if k2.any(): add(k2, (m_(x + 1), c_(x + 2), m_(x + 2))); add(k2, (c_(x), c_(x + 1), m_(x + 1))); add(k2, (c_(x), m_(x + 1), m_(x + 2)))
        k3 = q == 3
        if k3.any(): [add(k3, (c_(x), m_(x), m_(x + 2))) for x in range(3)]; add(k3, (m_(0), m_(1), m_(2)))
        v, n, own = np.concatenate(V), np.concatenate(N), np.concatenate(O)
        if not cut.any(): break
    out = [p for i, p in enumerate(P) if i not in set(k)]
    for i in k: w = own == i; out.append(dict(P[i], pos=v[w].reshape(-1, 3), nrm=n[w].reshape(-1, 3), tris=np.arange(3 * w.sum()).reshape(-1, 3)))
    say(f'rounded off: {before:,} -> {len(v):,} triangles'); return out
