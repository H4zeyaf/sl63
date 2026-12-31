"""Is any kit part wavier than in the model it came from? Folds between neighbouring faces that are nearly flat, before and after fitting.  python -I mods/sl63/src/wave_check.py"""
import sys, pickle; sys.path[:0] = ['src/car-tools', 'mods/sl63/src']
import numpy as np
from mansory_fit import raw, turn, W; from mansory_kit import Bend, clean, lay_panel
R = raw(); P = pickle.load(open(W + 'pkl/parts.pkl', 'rb'))['parts']; f = np.load(W + 'mansory/fit.npz'); B = Bend(R, P); T = pickle.load(open(W + 'mansory/bent.pkl', 'rb')); ours = lambda b: np.concatenate([p['pos'][p['tris']] for p in P if p['bone'] == b and p['kind'] == 'paint'])
def folds(a, b):
    """angle between neighbours, in both shapes, for the same pairs"""
    q = np.round(a.reshape(-1, 3) * 1e5).astype(np.int64); _, i = np.unique(q, axis=0, return_inverse=True); i = i.reshape(-1, 3); e = np.sort(np.concatenate([i[:, [0, 1]], i[:, [1, 2]], i[:, [2, 0]]]), 1); w = np.tile(np.arange(len(a)), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, w = e[o], w[o]; k = np.flatnonzero((e[1:] == e[:-1]).all(1)); r = []
    for t in (a, b): n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15; r.append(np.degrees(np.arccos(np.clip((n[w[k]] * n[w[k + 1]]).sum(1), -1, 1))))
    return r
bad = 0
for i, area in ((117, 'front'), (122, 'front'), (119, 'front'), (124, 'rear'), (127, 'rear'), (125, 'rear'), (131, 'rear'), (127, 'side'), (90, 'hood'), (101, 'spoiler')):
    a = turn(R[i]['pos']) * f['s'] + f['t']; e = np.linalg.norm(a - np.roll(a, 1, 1), axis=2); g = (e.min(1) > 1.5e-3) & (np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) > 2e-6); a = a[g]
    if area in ('hood', 'spoiler'): v = B(R[i]['pos'][g]); b, = lay_panel([v], v, ours('bonnet_mesh' if area == 'hood' else 'spoiler'), deg=3 if area == 'hood' else 2)
    else: b = B(R[i]['pos'][g], area)
    x, y = folds(a, b); m = x < 12; d = np.abs(x - y)[m]; bad += np.percentile(d, 90) > 1.5; print('%s %d: nearly flat neighbours changed by %.2f degrees (half), %.2f (90 %%), %.1f at most' % (area, i, np.median(d), np.percentile(d, 90), d.max()))
from mansory_kit import normals
K = pickle.load(open(W + 'mansory/kit.pkl', 'rb'))          # and the light on them: the normals must be those of the shape (the front frame is smoothed on purpose)
for k, L in K.items():
    for p in L:
        if p.get('tag') != 'kit' or k == 'front': continue
        n = normals(p['pos'][p['tris']].astype(float)).reshape(-1, 3); m = p['nrm'][p['tris']].reshape(-1, 3); a = np.degrees(np.arccos(np.clip((n * m).sum(1), -1, 1))); q = np.percentile(a, 95); bad += q > 1.5
        if q > 1.5: print('%s %s: light off its shape by %.1f degrees (95 %%)' % (k, p['surf'], q))
print('WAVES' if bad else 'no waves: every part as smooth as the model')
