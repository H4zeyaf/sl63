"""The Mansory model's own panels onto our car's seams: its hood line, headlight outline, fender edge and wheel arch lie on ours exactly, all between follows in one smooth bend (thin plate).
Used by mansory_kit.py. Both bumpers have the same seams, only up to 8 cm apart (seen on 30 December 2026)."""
import numpy as np
from scipy.interpolate import RBFInterpolator; from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
def rim(t, g=5e3):
    """points and open edges"""
    _, i = np.unique(np.round(t.reshape(-1, 3) * g).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1, 3); p = np.zeros((i.max() + 1, 3)); p[i.ravel()] = t.reshape(-1, 3); e = np.sort(np.concatenate([i[:, [0, 1]], i[:, [1, 2]], i[:, [2, 0]]]), 1); e = e[e[:, 0] != e[:, 1]]; u, n = np.unique(e, axis=0, return_counts=True); return p, u[n == 1]
def along(q, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; at = np.linspace(0, s[-1], n); return np.stack([np.interp(at, s, q[:, k]) for k in range(3)], 1)
def path(p, e, a, b):
    """from corner a to corner b along open edges; a, b: about where (y, z of the left side)"""
    on = np.unique(e); on = on[p[on, 0] < .004]; k = [on[np.argmin(np.hypot(p[on, 1] - c[0], p[on, 2] - c[1]) + (abs(p[on, 0]) if c[2:] else 0))] for c in (a, b)]; w = np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1); G = coo_matrix((w, (e[:, 0], e[:, 1])), (len(p), len(p))).tocsr(); d, pr = dijkstra(G, False, k[0], return_predecessors=True); assert np.isfinite(d[k[1]]), ('no way between', a, b); r = [k[1]]
    while r[-1] != k[0]: r.append(pr[r[-1]])
    return p[r[::-1]]
#          model (y, z)              ours (y, z)
CORNERS = [((2.106, .388, 0), (2.187, .366, 0)), ((1.820, .420), (1.893, .400)), ((1.750, .371), (1.797, .354)), ((2.115, .283), (2.163, .265)), ((2.030, .186), (2.075, .165)), ((1.640, .369), (1.655, .352)), ((1.527, .347), (1.553, .326)), ((1.720, -.173), (1.763, -.186))]          # ours goes on below, where the kit's lip is: pinned to its end the lip sank by 11 cm
def bend(A, B, smooth=1e-7):
    """A -> B, the same on both sides"""
    m = [-1, 1, 1]; A, B = np.r_[A, A * m], np.r_[B, B * m]; _, i = np.unique(np.round(A * 500).astype(int), axis=0, return_index=True); f = RBFInterpolator(A[i], (B - A)[i], kernel='thin_plate_spline', degree=1, smoothing=smooth); print('   pinned at %d points, moved %.0f mm at most, left over %.2f mm' % (len(i), 1e3 * np.linalg.norm(B - A, axis=1).max(), 1e3 * np.linalg.norm(A + f(A) - B, axis=1).max()))
    def go(t):
        v = t.reshape(-1, 3); u, k = np.unique(v, axis=0, return_inverse=True); return (u + np.concatenate([f(u[j:j + 20000]) for j in range(0, len(u), 20000)]))[k.reshape(-1)].reshape(t.shape)
    return go
REAR = [((-2.290, .418, 0), (-2.285, .409, 0)), ((-2.110, .328), (-2.070, .321)), ((-1.770, .405), (-1.735, .397)), ((-1.555, .325), (-1.515, .310)), ((-1.780, -.162), (-1.750, -.169))]          # boot's edge, tail lamp, fender, wheel arch
def rear(theirs, ours):
    A, B = pairs(theirs, ours, REAR); low = np.array([(-x, y, z) for x, y, z in ((0, -2.37, .04), (.45, -2.30, .09), (.7, -2.2, .04), (0, -2.3, -.24), (.45, -2.3, -.24), (.8, -2.1, -.24))]); return bend(np.concatenate(A + [low]), np.concatenate(B + [low]))          # exhausts and diffuser stay where they are
def fine(t, n, most):
    """long edges halved, positions and normals: a coarse edge cuts straight across the seam's curve and leaves peaks"""
    for _ in range(14):
        e = np.linalg.norm(t - np.roll(t, -1, 1), axis=2); m = e.max(1) > most
        if not m.any(): break
        a = e[m].argmax(1); i = np.arange(len(a)); V, N = t[m], n[m]; A, B, C = V[i, a], V[i, (a + 1) % 3], V[i, (a + 2) % 3]; nA, nB, nC = N[i, a], N[i, (a + 1) % 3], N[i, (a + 2) % 3]; M = (A + B) / 2; nM = nA + nB; nM /= np.linalg.norm(nM, axis=1)[:, None] + 1e-12; t = np.concatenate([t[~m], np.stack([A, M, C], 1), np.stack([M, B, C], 1)]); n = np.concatenate([n[~m], np.stack([nA, nM, nC], 1), np.stack([nM, nB, nC], 1)])
    return t, n
def snap(edge, target, reach=.05, far=.02):
    """-> function(triangles): what lies at the edge goes onto the target line exactly, less and less up to 'reach' away"""
    m = [-1, 1, 1]; target = np.r_[target, target * m]; edge = np.r_[edge, edge * m]; d, i = cKDTree(target).query(edge); g = d < far; edge, by = edge[g], (target[i] - edge)[g]; T = cKDTree(edge)
    def go(t):
        v = t.reshape(-1, 3); d, i = T.query(v, k=4); w = 1 / (d + 1e-5) ** 2; s = np.clip(1 - d[:, 0] / reach, 0, 1); return (v + (by[i] * w[..., None]).sum(1) / w.sum(1)[:, None] * (s * s * (3 - 2 * s))[:, None]).reshape(t.shape)
    return go
def on_seams(t, line, times=3):
    for _ in range(times): p, e = rim(t); t = snap(p[np.unique(e)], line)(t)
    p, e = rim(t); q = p[np.unique(e)]; d = cKDTree(np.r_[line, line * [-1, 1, 1]]).query(q)[0]; d = d[d < .02]; print('   edge on the stock line: %.2f mm off at most, %d points' % (1e3 * d.max(), len(d))); return t
def line_of(ours, corners): q, g = rim(ours); return np.concatenate([along(outward(y) if b[2:] else y, 900) for y, b in ((path(q, g, b, d), b) for (_, b), (_, d) in zip(corners, corners[1:]))])
def hood_edge(ts, ours, times=4):
    """ts[0]: the hood's skin. Its edge onto the stock hood's, all the way round"""
    line = np.concatenate([along(x, 1500) for x in outline(ours)])
    for _ in range(times): go = snap(np.concatenate(outline(ts[0])), line); ts = [go(t) for t in ts]
    e = np.concatenate(outline(ts[0])); d, i = cKDTree(line).query(e); print('   hood against the stock one, all round: sideways %.2f mm half, %.2f at most; height %.2f half, %.2f at most' % (*(1e3 * f(np.hypot(*(line[i] - e)[:, :2].T)) for f in (np.median, np.max)), *(1e3 * f(abs(line[i] - e)[:, 2]) for f in (np.median, np.max)))); return ts
def outward(q):
    """from the car's middle on, only ever outward: the model's boot edge runs back and forth over itself there, which folded the panel"""
    k = [0]
    for i in range(1, len(q)):
        if q[i, 0] < q[k[-1], 0] - .001: k.append(i)
    q = q[k]; return np.r_[[[0, q[0, 1], q[0, 2]]], q]
def pairs(theirs, ours, corners):
    p, e = rim(theirs); q, g = rim(ours); A, B = [], []
    for (a, b), (c, d) in zip(corners, corners[1:]):
        x, y = path(p, e, a, c), path(q, g, b, d); x, y = (outward(x), outward(y)) if a[2:] else (x, y); n = max(3, int(np.linalg.norm(np.diff(y, axis=0), axis=1).sum() / .03)); A.append(along(x, n)); B.append(along(y, n)); print('   seam %s: theirs %.2f m, ours %.2f m' % (b[:2], *(np.linalg.norm(np.diff(z, axis=0), axis=1).sum() for z in (x, y))))
    return A, B
def front(theirs, ours):
    """theirs, ours: the painted bumper skins"""
    A, B = pairs(theirs, ours, CORNERS)
    low = np.array([(-x, y, z) for x, y, z in ((0, 2.33, -.24), (.35, 2.33, -.24), (.65, 2.25, -.25), (.95, 1.95, -.25), (0, 2.0, -.25), (.5, 2.0, -.25), (.9, 1.75, -.25))])          # the lip, below all seams: moves along with the grille, not wherever the curve would swing
    return bend(np.concatenate(A + [low]), np.concatenate(B + [low + [0, .040, -.012]]))
def outline(t, mid=(0, 1.35)):
    """a hood's edge from above, left half: front middle -> rear corner -> rear middle"""
    from mansory_fit import dense
    v, _ = dense(t, .003); v = v[v[:, 0] < .004]; a = np.arctan2(-v[:, 0], v[:, 1] - mid[1]); r = np.hypot(v[:, 0], v[:, 1] - mid[1]); k = np.clip((a / np.pi * 240).astype(int), 0, 239); o = []
    for j in range(240):
        i = np.flatnonzero(k == j); e = v[i[np.argmax(r[i])]]; i = i[r[i] > r[i].max() - .012]; o.append([e[0], e[1], v[i, 2].max()])          # where the edge is, at the height of the skin: the rolled lip under it differs
    o = np.array(o); c = np.argmin(o[:, 1] + .6 * o[:, 0]); return o[:c + 1], o[c:]
def hood(theirs, ours):
    A, B = [], []
    for x, y in zip(outline(theirs), outline(ours)): n = max(4, int(np.linalg.norm(np.diff(y, axis=0), axis=1).sum() / .04)); A.append(along(x, n)); B.append(along(y, n)); print('   hood edge: theirs %.2f m from %s to %s, ours %.2f m from %s to %s' % (*sum(([np.linalg.norm(np.diff(z, axis=0), axis=1).sum(), z[0].round(2).tolist(), z[-1].round(2).tolist()] for z in (x, y)), []),))
    return bend(np.concatenate(A), np.concatenate(B), 1e-5)
