"""The separate shells of a mesh of a .pkl, biggest first.  python -I shells.py <car.pkl> <mesh> [least triangles]"""
import pickle, sys
import numpy as np
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
P = [p for p in pickle.load(open(sys.argv[1], 'rb')) if p['mesh'] == sys.argv[2]]; least = int(sys.argv[3]) if len(sys.argv) > 3 else 60
v = np.concatenate([p['pos'] for p in P]); m = np.concatenate([[p['mat']] * len(p['pos']) for p in P])
u, i = np.unique(np.round(v.reshape(-1, 3) * 2e3).astype(int), axis=0, return_inverse=True); i = i.reshape(-1, 3)
l = connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), shape=(len(u),) * 2), False)[1][i[:, 0]]
print(len(v), 'triangles in', l.max() + 1, 'shells')
for k in np.argsort(-np.bincount(l)):
    s = l == k
    if s.sum() < least: break
    q = v[s].reshape(-1, 3); import collections
    print('%3d %6d' % (k, s.sum()), q.min(0).round(2), q.max(0).round(2), dict(collections.Counter(m[s].tolist())))
