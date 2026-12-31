"""Where the folding cloth cuts through the painted body (and the trim in front of the opening), frame by frame.
  python -I mods/sl63/src/clip_check.py [parts.pkl]
A corner-to-corner edge of the cloth counts when one end is above the body's skin and the other below, outside the opening. Slid in under the boot lid through the opening does not count."""
import os, pickle, sys; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); ROOT = os.path.abspath(HERE + '/../../..').replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', HERE]
import numpy as np, sl63_roof as R
STEP = .01; X0, X1, Y0, Y1 = -.95, .95, .95, 2.0
def height(tri):
    """the highest skin over a grid of places, nan where there is none"""
    nx, ny = int((X1 - X0) / STEP) + 1, int((Y1 - Y0) / STEP) + 1; H = np.full((nx, ny), np.nan)
    for a, b, c in tri:
        lo = np.minimum(np.minimum(a, b), c); hi = np.maximum(np.maximum(a, b), c); i0, i1 = max(0, int(np.ceil((lo[0] - X0) / STEP))), min(nx - 1, int((hi[0] - X0) / STEP)); j0, j1 = max(0, int(np.ceil((lo[1] - Y0) / STEP))), min(ny - 1, int((hi[1] - Y0) / STEP))
        if i1 < i0 or j1 < j0: continue
        d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-10: continue
        x, y = np.meshgrid(X0 + STEP * np.arange(i0, i1 + 1), Y0 + STEP * np.arange(j0, j1 + 1), indexing='ij'); u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / d; v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / d; z = np.where((u >= -.001) & (v >= -.001) & (u + v <= 1.001), a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]), np.nan); H[i0:i1 + 1, j0:j1 + 1] = np.fmax(H[i0:i1 + 1, j0:j1 + 1], z)
    return H
class Clip:
    def __init__(self, parts, every=1):
        D = pickle.load(open(parts, 'rb'))['parts']; near = lambda q: q[(q[..., 1].max(1) > Y0) & (q[..., 1].min(1) < Y1) & (q[..., 2].max(1) > .85)]
        self.body = height(near(np.concatenate([R.beam(p['pos'])[p['tris']] for p in D if p['kind'] == 'paint' and not R.who_of(p)]))); self.trim = height(near(np.concatenate([R.beam(p['pos'])[p['tris']] for p in D if p['kind'] in ('cabin', 'trim') and not R.who_of(p) and not p['tag'].startswith(('soft', 'roof')) and p['bone'] in ('interior', 'chassis', 'bodyshell')])))
        t = np.concatenate([R.beam(p['pos'])[p['tris']] for p in D if p['tag'] == 'softcloth' and p['surf'] == 'd5']); t = t[t[..., 1].min(1) < 1.1][::every]; q, i = np.unique(t.reshape(-1, 3).round(4), axis=0, return_inverse=True); i = i.reshape(-1, 3); self.q = q; self.e = np.unique(np.sort(np.concatenate([i[:, [0, 1]], i[:, [1, 2]], i[:, [2, 0]]]), 1), axis=0); self.W = R.skin(q)
    def cut(self, M, f, skin=None):
        """-> the places where the cloth goes through, at frame f of M: n x 3, and how long the cut is (m)"""
        H = self.body if skin is None else skin; p = sum(self.W[:, i][:, None] * (self.q @ M[k][0][f].T + M[k][1][f]) for i, k in enumerate(R.ORDER) if self.W[:, i].any()); i, j = np.round((p[:, 0] - X0) / STEP).astype(int), np.round((p[:, 1] - Y0) / STEP).astype(int); ok = (i >= 0) & (j >= 0) & (i < H.shape[0]) & (j < H.shape[1]); d = np.full(len(p), np.nan); d[ok] = p[ok, 2] - H[i[ok], j[ok]]
        a, b = self.e.T; k = (d[a] * d[b] < 0) & (abs(d[a] - d[b]) < .25); w = np.abs(d[a][k]) / (np.abs(d[a][k]) + np.abs(d[b][k])); c = p[a][k] + (p[b][k] - p[a][k]) * w[:, None]; return c, d
if __name__ == '__main__':
    C = Clip(sys.argv[1] if len(sys.argv) > 1 else R.PARTS); M = R.moves(np.arange(R.FRAMES) / R.FPS); rim = [Y0 + STEP * np.flatnonzero(~np.isnan(C.body[int(round((x - X0) / STEP))])) for x in (0, .2, .4, .5, .55, .6, .65)]; print('the opening ends at y', [round(float(r[r > 1.2].min()), 2) if (r > 1.2).any() else None for r in rim], 'for x 0 .2 .4 .5 .55 .6 .65')
    n = 0
    for f in range(0, R.FRAMES, 4):
        c, _ = C.cut(M, f); t, _ = C.cut(M, f, C.trim); n += len(c) > 3
        if len(c) > 3 or len(t) > 25: r = np.array([np.interp(abs(x), (0, .2, .4, .5, .55, .6, .65), [x_[x_ > 1.2].min() if (x_ > 1.2).any() else 1.3 for x_ in rim]) for x in c[:, 0]]) if len(c) else np.zeros(0); print('%.2f s  through the paint: %4d places%s | through the trim: %d' % (f / R.FPS, len(c), ', up to %3.0f mm behind the edge, x %.2f..%.2f' % (1000 * (c[:, 1] - r).max(), np.abs(c[:, 0]).min(), np.abs(c[:, 0]).max()) if len(c) else '', len(t)))
    print('frames with a cut, of', len(range(0, R.FRAMES, 4)), ':', n)
    D = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else R.PARTS, 'rb'))['parts']; told = {}
    for p, Q in R.pose_all(D, np.arange(R.FRAMES) / R.FPS):
        e = np.unique(np.sort(np.concatenate([p['tris'][:, [0, 1]], p['tris'][:, [1, 2]], p['tris'][:, [2, 0]]]), 1), axis=0); a, b = e.T
        for f in range(0, R.FRAMES, 4):
            q = Q[f]; i, j = np.clip(np.round((q[:, 0] - X0) / STEP).astype(int), 0, C.body.shape[0] - 1), np.clip(np.round((q[:, 1] - Y0) / STEP).astype(int), 0, C.body.shape[1] - 1); d = q[:, 2] - C.body[i, j]; k = (d[a] * d[b] < 0) & (abs(d[a] - d[b]) < .25)
            if k.any(): told.setdefault((p['tag'], R.who_of(p), p['surf']), []).append((round(f / R.FPS, 2), int(k.sum()), round(float(np.minimum(abs(d[a][k]), abs(d[b][k])).max() * 1000))))
    for k, L in told.items(): print(k, len(L), 'of 51 moments, most places at', max(L, key=lambda x: x[1]), 'first', L[0][0], 'last', L[-1][0])
