"""The game draws a face from its front only. A panel without an inside is seen through from there: BeamNG draws both sides, the game doesn't.
This looks at the car from many places, inside and out, with the top in all stages, and gives an inside to the faces whose back can be seen.

  python -I r8_inside.py <parts.pkl> <coupe-parts.pkl> <r8 _hi.zft> <blender.exe> <folder for scratch> [--check]

Changes both files. --check only measures how much back is seen.
"""
import argparse, os, pickle, subprocess, sys; sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np; from concurrent.futures import ThreadPoolExecutor; from scipy.spatial import cKDTree
from r8_roof import BONE, Move, moves; from zft import Zft; from r8_coupe import SOFT, HIDE; from r8_engine import HINGE; FLAP = 50          # how far the rear part of the cover stands open here, in degrees
STAGES = dict(shut=(0, 0), lid=(62, 0), fold=(100, 0), stow=(140, 0), open=(194, 0), flap=(0, 0), hard=(0, 1), bare=(0, 0), hood=(0, 0))        # frame of the roof clip, hard top or not. bare: without bumpers, as after a crash
def pose(P, nm, f, M):
    K = {v: k for k, v in BONE.items()}; K['roof_cover'] = 'lid'; mv = lambda q, k: Move(M[k].a[f:f + 1], M[k].p, M[k].d[f:f + 1])(q[:, 1:])[0]; O = []
    for p in P:
        if isinstance(p['bone'], np.ndarray):
            o = np.zeros((len(p['pos']), 2))
            for c in range(p['bone'].shape[1]):
                for b in np.unique(p['bone'][:, c]):
                    k = (p['bone'][:, c] == b) & (p['w'][:, c] > 0)
                    if k.any(): o[k] += p['w'][k, c][:, None] * mv(p['pos'][k], K[nm[b]])
            O.append(np.c_[p['pos'][:, 0], o])
        else: O.append(np.c_[p['pos'][:, 0], mv(p['pos'], K[nm[p['bone']]])] if nm[p['bone']] in K else p['pos'])
    return O
def views():
    V = [(x, -.08, z, x + np.sin(a), -.08 + np.cos(a), z - .25, 18) for x in (-.38, .38) for z in (.60, .70) for a in np.radians(range(0, 360, 45))]
    return np.array(V + [(r * np.sin(a), -.7 + r * np.cos(a), z, 0, -.8, .35, 38) for z, r in ((1.3, 2.6), (2.2, 2.8), (.75, 2.7)) for a in np.radians(range(0, 360, 40))], float)
def low():
    """into the wheel arches and at both ends, near the ground; and into the open front lid"""
    return np.array([(sx * 2., y + d, .1, sx * .7, y, .0, 45) for sx in (-1, 1) for y in (1.22, -1.43) for d in (-.7, 0, .7)] + [(x, sy * 3.6, z, x * .3, sy * 1.7, .0, 40) for sy in (-1, 1) for x in (-1.8, 0, 1.8) for z in (-.05, .6)], float), np.array([(x, 2.95, z, x * .3, 1.45, .1, 32) for x in (-.8, 0, .8) for z in (.8, 1.25)], float)
def main():
    a = argparse.ArgumentParser(); [a.add_argument(x) for x in ('parts', 'coupe', 'model', 'blender', 'tmp')]; a.add_argument('--check', action='store_true'); a = a.parse_args(); os.makedirs(a.tmp, exist_ok=True)
    D, C = pickle.load(open(a.parts, 'rb')), pickle.load(open(a.coupe, 'rb')); z = Zft(a.model, 415568); nm = [b['name'] for b in z.bones]; M = moves(np.arange(195) / 30.); V0 = views(); L0, H0 = low(); V = {n: np.concatenate([V0, L0]) if n == 'shut' else L0 if n == 'bare' else H0 if n == 'hood' else V0 for n in STAGES}; [np.save(os.path.join(a.tmp, n + 'views.npy'), v) for n, v in V.items()]; glass = ('window', 'lglass')
    if not a.check:
        for L in (D['parts'], C['parts']): L[:] = [p for p in L if p['tag'] != 'inside']
    P, Q = D['parts'], C['parts'] + C['bumper']; gone = SOFT + (HIDE, 'splitter_r', 'engine_belt', 'bonnet_mesh'); jobs = {}
    for n, (f, hard) in STAGES.items():
        pos = pose(P, nm, f, M); T, I = [], []; t = np.radians(-FLAP); turn = lambda q: np.c_[q[:, 0], HINGE[1] + (q[:, 1] - HINGE[1]) * np.cos(t) - (q[:, 2] - HINGE[2]) * np.sin(t), HINGE[2] + (q[:, 1] - HINGE[1]) * np.sin(t) + (q[:, 2] - HINGE[2]) * np.cos(t)]
        if n == 'flap': pos = [turn(q) if not isinstance(p['bone'], np.ndarray) and nm[p['bone']] == 'bonnet_mesh' else q for p, q in zip(P, pos)]
       
        if n == 'hood': t2 = np.radians(55); pos = [np.c_[q[:, 0], .783 + (q[:, 1] - .783) * np.cos(t2) - (q[:, 2] - .405) * np.sin(t2), .405 + (q[:, 1] - .783) * np.sin(t2) + (q[:, 2] - .405) * np.cos(t2)] if not isinstance(p['bone'], np.ndarray) and nm[p['bone']] == 'boot_mesh' else q for p, q in zip(P, pos)]
        for j, (p, q) in enumerate(zip(P, pos)):
            if n == 'bare' and not isinstance(p['bone'], np.ndarray) and nm[p['bone']] in ('bumper_f', 'bumper_r', 'splitter_r'): continue
            if p['kind'] in glass or p['tag'] == 'cut' or not len(p['tris']) or hard and (isinstance(p['bone'], np.ndarray) or nm[p['bone']] in gone): continue
            T.append(q[p['tris']]); I.append((0, j))
        if hard: [(T.append(p['pos'][p['tris']]), I.append((1, j))) for j, p in enumerate(Q) if p['kind'] not in glass and len(p['tris'])]
        jobs[n] = np.concatenate(T), I, np.cumsum([0] + [len(t) for t in T]); np.save(os.path.join(a.tmp, n + '.npy'), jobs[n][0])
    def run(n): r = subprocess.run([a.blender, '-b', '--factory-startup', '--python', os.path.join(HERE, 'r8_inside_view.py'), '--', os.path.join(a.tmp, n + '.npy'), os.path.join(a.tmp, n), os.path.join(a.tmp, n + 'views.npy')], capture_output=True, text=True); return np.load(os.path.join(a.tmp, n + 'hits.npy'))
    with ThreadPoolExecutor(3) as ex: hits = dict(zip(jobs, ex.map(run, jobs)))
    see = {}; total = {}; who = {}
    for n, (T, I, at) in jobs.items():
        c = T.mean(1); f = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); H = hits[n][:, 1:]; assert H.shape == (len(V[n]), len(T)); back = np.stack([(f * (v[:3] - c)).sum(1) < 0 for v in V[n]]); B = (H * back).sum(0); total[n] = 100 * B.sum() / H.sum()
        for (w, j), x, y in zip(I, at, at[1:]):
            p = (P, Q)[w][j]; see.setdefault((w, j), np.zeros(y - x)); see[w, j] += B[x:y]; who[p['tag']] = who.get(p['tag'], 0) + B[x:y].sum()
    print('part of the picture that is a back, in %:', {n: round(float(v), 2) for n, v in total.items()}); print('   mostly', sorted(((k, int(v)) for k, v in who.items() if v > 0), key=lambda x: -x[1])[:9])
    if a.check: return
    for w, L, keep in ((0, P, D['parts']), (1, Q, C['parts'])):
        n0 = n1 = 0; new = {}
        for j, p in enumerate(L):
            s = see.get((w, j))
            if s is None or not (s > 0).any() or isinstance(p['bone'], np.ndarray) or not w and (nm[p['bone']] in ('bumper_r', 'bumper_f') or p['tag'] in ('v10', 'bay_side')): continue       # behind the grilles there is a dark wall already; the V10 is closed enough
            k = s > 2; u, i = np.unique(np.round(p['pos'][p['tris']].reshape(-1, 3) * 5000).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1, 3)
            for _ in range(2): v = np.zeros(len(u), bool); v[i[k].ravel()] = True; k = v[i].any(1)
            q = p['pos'][p['tris'][k]]; f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); ok = np.linalg.norm(f, axis=1) > 2e-7; new.setdefault(p['bone'], []).append((q[ok], f[ok]))
        for b, G in new.items():
            q, f = (np.concatenate([g[x] for g in G]) for x in (0, 1)); u, first, i = np.unique(np.round(q.reshape(-1, 3) * 5000).astype(np.int64), axis=0, return_index=True, return_inverse=True); i = i.reshape(-1, 3); N = np.zeros((len(u), 3)); [np.add.at(N, i[:, x], f) for x in range(3)]; N /= np.linalg.norm(N, axis=1)[:, None] + 1e-20; i = i[(i[:, 0] != i[:, 1]) & (i[:, 1] != i[:, 2]) & (i[:, 0] != i[:, 2])]
            if len(i) < 16: continue          # crumbs: thinning would leave nothing of them
            keep.append(dict(kind='trim' if w or b > 255 else 'bay', surf='09', bone=b, pos=q.reshape(-1, 3)[first] - N * .0015, nrm=-N, tris=i[:, ::-1], tag='inside', w=None)); n0 += len(i); n1 += len(u)
        print('coupe' if w else 'car', 'insides:', n0, 'triangles,', n1, 'points')
    pickle.dump(D, open(a.parts, 'wb')); pickle.dump(C, open(a.coupe, 'wb'))
if __name__ == '__main__': main()
