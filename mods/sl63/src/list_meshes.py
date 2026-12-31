"""Every shape of an assembled configuration: part, mesh, materials, triangles, box.  python -I list_meshes.py <car.pkl> [word]"""
import pickle, sys, collections
import numpy as np
P = pickle.load(open(sys.argv[1], 'rb')); G = collections.defaultdict(list)
for p in P: G[(p['mesh'], p['part'])].append(p)
allv = np.concatenate([p['pos'].reshape(-1, 3) for p in P]); print('car box', allv.min(0).round(3), allv.max(0).round(3))
for (m, part), l in sorted(G.items()):
    if len(sys.argv) > 2 and sys.argv[2] not in (m + part).lower(): continue
    v = np.concatenate([p['pos'].reshape(-1, 3) for p in l]); print('%-34s %-26s %7d' % (m, part, len(v) // 3), v.min(0).round(2), v.max(0).round(2), ','.join(sorted({p['mat'].replace('SL63_', '') for p in l}))[:90])
