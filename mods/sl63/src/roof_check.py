"""Where the folded soft top ends up, and whether anything of it shows: above the flat cover, or in the rear wheel arches.
  python -I mods/sl63/src/roof_check.py"""
import pickle, sys; sys.dont_write_bytecode = True; sys.path.insert(0, __file__.replace('\\', '/').rsplit('/', 1)[0])
import numpy as np
from scipy.spatial import cKDTree
import sl63_roof as R
from sl63_frame import COVER_DROP, S
D = pickle.load(open(R.PARTS, 'rb'))['parts']; A = R.pose_all(D, np.arange(R.FRAMES) / R.FPS); of = {id(p) for p, _ in A}; LAST = {'softcloth': 'cloth'}
def points(q, t): q = q[t]; return np.concatenate([q.reshape(-1, 3), q.mean(1), (q + q.mean(1)[:, None]).reshape(-1, 3) / 2])
Q = {}
for p, q in A:
    w = R.who_of(p)
    if w == 'lid' or w.startswith('flap'): continue          # these are to be seen
    if w == 'cloth': k = R.skin(R.beam(p['pos'])).argmax(1)[p['tris'][:, 0]]; [Q.setdefault('cloth, ' + R.ORDER[i], []).append(points(q[-1], p['tris'][k == i])) for i in np.unique(k)]
    else: Q.setdefault(w, []).append(points(q[-1], p['tris']))
Q = {k: np.concatenate(x) for k, x in Q.items()}; points_ = lambda p: points(R.beam(p['pos']), p['tris'])
seen = lambda p: R.who_of(p) in ('lid', 'flap_l', 'flap_r'); end = {id(p): q[-1] for p, q in A}
C = np.concatenate([points(end[id(p)], p['tris']) for p in D if p['bone'] == 'roof_cover'])
def height(T, cell=.01):
    """the highest surface over each spot of a grid around the well, from triangles (t x 3 x 3)"""
    H = np.full((160, 100), -9.); lo = np.array([-.80, .85])
    for t in T:
        a = (t[:, :2].min(0) - lo) / cell; b = (t[:, :2].max(0) - lo) / cell
        if b[0] < 0 or b[1] < 0 or a[0] >= 160 or a[1] >= 100: continue
        x, y = np.meshgrid(np.arange(max(int(a[0]), 0), min(int(b[0]) + 2, 160)), np.arange(max(int(a[1]), 0), min(int(b[1]) + 2, 100)), indexing='ij'); q = lo + np.stack([x, y], -1) * cell
        u, v = t[1, :2] - t[0, :2], t[2, :2] - t[0, :2]; det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 1e-9: continue
        w = q - t[0, :2]; s_ = (w[..., 0] * v[1] - w[..., 1] * v[0]) / det; r = (u[0] * w[..., 1] - u[1] * w[..., 0]) / det; k = (s_ >= -.02) & (r >= -.02) & (s_ + r <= 1.04)
        if k.any(): z = t[0, 2] + s_ * (t[1, 2] - t[0, 2]) + r * (t[2, 2] - t[0, 2]); np.maximum.at(H, (x[k], y[k]), z[k])
    return H, lo, cell
T = np.concatenate([(end[id(p)] if seen(p) else R.beam(p['pos']))[p['tris']] for p in D if (seen(p) or id(p) not in of) and p['kind'] not in ('glass', 'lamp_glass')])
T = T[(T[:, :, 1].max(1) > .85) & (T[:, :, 1].min(1) < 1.85) & (T[:, :, 2].max(1) > .6)]; H, lo, cell = height(T)
for k, q in Q.items():
    i = np.floor((q[:, :2] - lo) / cell + .5).astype(int); ok = (i >= 0).all(1) & (i < [160, 100]).all(1); top = np.full(len(q), -9.); top[ok] = H[i[ok, 0], i[ok, 1]]
    over = (q[:, 2] > top + .004) & (q[:, 2] > .90); wheel = (np.hypot(q[:, 1] - 1.295, q[:, 2] - .35) < .37) & (np.abs(q[:, 0]) > .60)
    print('%-20s end: y %.2f..%.2f z %.2f..%.2f | to be seen from above %d, in a wheel arch %d of %d points' % (k, q[:, 1].min(), q[:, 1].max(), q[:, 2].min(), q[:, 2].max(), over.sum(), wheel.sum(), len(q)))
    if over.any(): b = q[over]; print('    showing: |x| %.2f..%.2f y %.2f..%.2f z %.2f..%.2f' % (np.abs(b[:, 0]).min(), np.abs(b[:, 0]).max(), b[:, 1].min(), b[:, 1].max(), b[:, 2].min(), b[:, 2].max()))
print('cover: |x| %.2f, y %.2f..%.2f, z %.2f..%.2f' % (np.abs(C[:, 0]).max(), C[:, 1].min(), C[:, 1].max(), C[:, 2].min(), C[:, 2].max()))
print('highest point over the movement: %.2f m above the road' % max(q[:, :, 2].max() for _, q in A))
