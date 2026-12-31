"""The soft top part way, in the game's materials, fronts only, straight from parts.pkl (no build needed).

  python -I mods/sl63/src/roof_look.py <parts.pkl> <out prefix> <times in s, 0 to 6.7> <views> [only: tags, or -tags to leave out]      views: video1 video2 game inside top side (joined by +)
"""
import json, os, pickle, subprocess, sys; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); ROOT = os.path.abspath(HERE + '/../../..').replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', HERE]
import numpy as np, game_look as GL
import sl63_roof as R
from sl63_frame import game, TURN
VIEWS = dict(sa='.55,.75,.95,-.37,-.45,.25,38', sb='-.37,-.62,.78,-.36,.35,.42,28', sc='.9,-.25,.6,-.37,-.2,.35,45', ra='1.9,-3.3,.55,.55,-2.1,.15,62', rb='.3,-3.5,.35,.0,-2.25,.2,75', rc='-1.9,-3.0,.45,-.75,-2.0,.2,75', rd='1.5,-3.2,.75,.5,-2.1,.36,75', ha='-.9,2.9,1.15,-.38,2.0,.38,60', hb='.9,2.9,1.15,.38,2.0,.38,60', hc='-1.9,1.5,1.3,-.68,1.3,.45,60', ba='0,2.75,.62,0,2.24,.31,70', bb='.05,3.2,.14,0,2.3,.12,75', wa='-2.9,2.0,.35,-.9,1.36,.12,55', wb='-2.9,-2.0,.35,-.9,-1.33,.12,55', wc='2.9,2.0,.35,.9,1.36,.12,55', wd='2.9,-2.0,.35,.9,-1.33,.12,55', ke='-1.9,-3.0,.25,-.84,-2.0,.05,75', kg='-1.0,3.3,.0,-.55,2.1,-.14,80', kc='-2.0,3.6,.15,-.62,2.0,-.08,62', kd='-1.1,4.4,-.1,-.45,2.1,-.1,66', kf='-2.6,4.6,1.0,.1,1.5,.05,52', kr='-2.7,-4.6,1.0,.1,-1.5,.05,52', ks='-5.6,.0,.5,0,0,.1,48', kn='0,5.2,.45,0,2,.05,60', kb='0,-5.2,.45,0,-2,.1,60', kt='-1.6,3.6,2.2,0,1.2,.3,50', kl='-1.8,3.9,-.05,-.4,2,-.1,70', corner='-1.05,-2.0,1.15,-.62,-1.42,.80,60', head='.38,-.05,.80,-.55,-.62,.86,24', video1='-2.9,1.9,1.55,-.1,-.75,.72,62', video2='-1.75,-2.9,1.45,-.25,-.95,.62,50', game='0,-4.4,1.75,0,-1.0,.62,46', inside='.35,.25,1.02,-.5,-1.0,.72,34', top='-1.0,-.95,2.9,-.25,-.95,.6,48', side='-4.6,-.75,.95,0,-.75,.78,72', near='-1.65,.35,1.05,-.45,-.85,.80,52', close='-1.75,-.55,.95,-.5,-1.0,.72,40', hinge='-1.15,-1.9,1.25,-.45,-1.1,.62,42')
B = 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe'; SH = ROOT + '/mods/amg-gt63/work/sheets/'
def main():
    src, out, times, views = sys.argv[1:5]; only = sys.argv[5].split(',') if len(sys.argv) > 5 else []; S = GL.surfaces(ROOT + '/src/car-tools/surfaces.json'); D = pickle.load(open(src, 'rb'))['parts']
    T = np.arange(R.FRAMES) / R.FPS; times = [float(x) for x in times.split(',')]; f = [int(round(t * R.FPS)) for t in times]; A = {id(p): q[f] for p, q in R.pose_all(D, T)}; jobs = []
    neg = [x[1:] for x in only if x[0] == '-']; pos = [x for x in only if x[0] != '-']
    for i, t in enumerate(times):
        G = {}
        for p in D:
            if p['kind'] == 'emit' or p['tag'] in neg or pos and p['tag'] not in pos: continue
            v = p['pos'][p['tris']]; n = p['nrm'][p['tris']]
            if v[:, :, 1].max() < -2.9: continue
            if id(p) in A:
                q = game(A[id(p)][i])[p['tris']]; a, b = (np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) for x in (v, q)); la, lb = (np.linalg.norm(x, axis=1)[:, None] + 1e-15 for x in (a, b)); a, b = a / la, b / lb          # each triangle's turn, laid on its corners' normals
                c = np.cross(a, b); w = (a * b).sum(1)[:, None]; k = 1 / np.maximum(1 + w, 1e-3); c, w, k = c[:, None], w[:, None], k[:, None]; n = n * w + np.cross(np.broadcast_to(c, n.shape), n) + c * (c * n).sum(2, keepdims=True) * k; v = q
            glass = p['kind'] in ('glass', 'lamp_glass'); c, m = GL.look(int(p['surf'], 16), S) if not glass and isinstance(p['surf'], str) and p['surf'] else ((.1,) * 3, (0, .1, .1)); m = tuple(m)
            key = ('', '', 'red' if p['kind'] == 'lamp_glass' and p['surf'] and p['surf'][0] == 14 else 'clear') if glass else (SH + 'fd20991ad6795c9f.png', SH + 'fcf01033b7e3fab1.png', False)
            uv = (p['uv'][p['tris']] if p.get('uv') is not None else np.tile([.005, .994], (*p['tris'].shape, 1))).reshape(-1, 2) * [1, -1] + [0, 1]; N = 3 * len(v)
            G.setdefault(key, []).append((v.reshape(-1, 3), n.reshape(-1, 3), uv, np.tile(c, (N, 1)), np.tile(m, (N, 1))))
        o, L = {}, []
        for j, (k, x) in enumerate(G.items()): L.append(dict(normal=k[0], detail=k[1], glass=k[2])); [o.__setitem__('PNUCM'[h] + str(j), np.concatenate([y[h] for y in x]).astype('f')) for h in range(5)]
        pre = os.path.abspath('%s_%03d_' % (out, round(t * 100))).replace('\\', '/'); np.savez(pre + '.npz', groups=json.dumps(L), **o); open(pre + 'v.py', 'w').write(GL.SIDE)
        jobs.append((pre, subprocess.Popen([B, '-b', '--factory-startup', '--python', pre + 'v.py', '--', pre + '.npz', ';'.join(VIEWS[x] for x in views.split('+')), pre], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))
        if len(jobs) >= 4: jobs.pop(0)[1].wait()          # not too many on the graphics card at once
    [j.wait() for _, j in jobs]
    for t in times: pre = '%s_%03d_' % (out, round(t * 100)); [os.remove(pre + x) for x in ('.npz', 'v.py') if os.path.exists(pre + x)]
if __name__ == '__main__': main()
