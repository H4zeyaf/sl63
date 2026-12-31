"""The Mansory model (Sketchfab, 190 .obj pieces without names) into one .pkl.   python -I mods/sl63/src/mansory_read.py
Each piece: number, material name if the file has one, points, normals, places on the picture per triangle corner."""
import glob, os, pickle, re, sys; sys.dont_write_bytecode = True
import numpy as np
from concurrent.futures import ProcessPoolExecutor
D = 'mods/sl63/source/mansory-sketchfab/'
def read(f):
    v, t, n, T, names = [], [], [], [], set()
    for l in open(f, encoding='utf-8', errors='replace'):
        if l.startswith('v '): v.append(l.split()[1:4])
        elif l.startswith('vt '): t.append(l.split()[1:3])
        elif l.startswith('vn '): n.append(l.split()[1:4])
        elif l.startswith('f '):
            c = [(x.split('/') + ['', ''])[:3] for x in l.split()[1:]]
            for i in range(1, len(c) - 1): T.append([c[0], c[i], c[i + 1]])
        elif l.startswith(('o ', 'g ', 'usemtl ', 'mtllib ')): names.add(l.strip())
    v, t, n = (np.array(x, float).reshape(-1, k) for x, k in ((v, 3), (t, 2), (n, 3))); I = np.array([[[int(x or 0) for x in c] for c in q] for q in T]).reshape(-1, 3, 3)
    return dict(id=int(re.search(r'(\d+)\.obj', f)[1]), names=sorted(names), pos=v[I[..., 0] - 1], uv=t[I[..., 1] - 1] if len(t) else None, nrm=n[I[..., 2] - 1] if len(n) else None)
if __name__ == '__main__':
    with ProcessPoolExecutor(8) as X: P = sorted(X.map(read, glob.glob(D + '*.obj')), key=lambda p: p['id'])
    os.makedirs('mods/sl63/work/mansory', exist_ok=True); pickle.dump(P, open('mods/sl63/work/mansory/raw.pkl', 'wb')); a = np.concatenate([p['pos'].reshape(-1, 3) for p in P]); print('whole', a.min(0).round(3), a.max(0).round(3), sum(len(p['pos']) for p in P))
    for p in P: q = p['pos'].reshape(-1, 3); print(p['id'], len(p['pos']), q.min(0).round(2).tolist(), q.max(0).round(2).tolist(), *p['names'][:3])
