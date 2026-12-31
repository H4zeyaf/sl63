"""The two screens as they sit in the dashboard, from the driver's eyes: pixel by pixel, nearest wins, printed colours from the Zion's sheet, live pieces as places on the film (its picture isn't ours to draw: yellow).
  python -I mods/sl63/src/dash_view.py <parts.pkl> <out.png> [ex,ey,ez,tx,ty,tz,fov] [far]"""
import os, pickle, sys; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); ROOT = os.path.abspath(HERE + '/../../..').replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', HERE]
import numpy as np; from PIL import Image
def draw(D, eye, at, fov, W, H, far=False):
    f = at - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); u = np.cross(r, f); fo = W / 2 / np.tan(np.radians(fov) / 2); Z = np.full((H, W), 1e9); C = np.full((H, W, 3), 18.); own = np.full((H, W), -1); names = []
    pic = np.asarray(Image.open(ROOT + '/mods/sl63/work/screens/e1bde819a33b697b.png').convert('RGB')).astype(float)
    G = {'2c': (62, 60, 60), '2e': (120, 100, 80), '1f': (150, 150, 155), '09': (34, 34, 36), 'b5': (70, 68, 68)}
    L = [(p['pos'], p['tris'], p['nrm'], None, G.get(str(p['surf']), (70, 70, 74)), (p['tag'], p['bone'], str(p['surf']))) for p in D['parts'] if p['kind'] in ('cabin', 'trim', 'paint') and not str(p['bone']).startswith(('SoftTop', 'top_frame'))] + [(p['pos'], p['tris'], p['nrm'], p['uv'], (235, 200, 30) if p['live'] else None, ('screen', p['live'], '')) for p in D['screens'] if p.get('far', False) == far]
    for pos, tri, nrm, uv, col, name in L:
        names.append(name); d = pos - eye; z = d @ f; x = W / 2 + fo * (d @ r) / np.maximum(z, 1e-6); y = H / 2 - fo * (d @ u) / np.maximum(z, 1e-6); t = tri[(z[tri] > .05).all(1)]
        if not len(t): continue
        X, Y = x[t], y[t]; k = (X.max(1) > 0) & (X.min(1) < W) & (Y.max(1) > 0) & (Y.min(1) < H); a = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0]); k &= a < -1e-9          # fronts only
        for q, xx, yy, ar in zip(t[k], X[k], Y[k], a[k]):
            i0, i1, j0, j1 = max(0, int(np.ceil(xx.min() - .5))), min(W - 1, int(xx.max() - .5)), max(0, int(np.ceil(yy.min() - .5))), min(H - 1, int(yy.max() - .5))
            if i1 < i0 or j1 < j0: continue
            px, py = np.meshgrid(np.arange(i0, i1 + 1) + .5, np.arange(j0, j1 + 1) + .5); w0 = ((xx[1] - px) * (yy[2] - py) - (xx[2] - px) * (yy[1] - py)) / ar; w1 = ((xx[2] - px) * (yy[0] - py) - (xx[0] - px) * (yy[2] - py)) / ar; w2 = 1 - w0 - w1; m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0); iz = w0 / z[q[0]] + w1 / z[q[1]] + w2 / z[q[2]]; zz = 1 / np.maximum(iz, 1e-9); S = Z[j0:j1 + 1, i0:i1 + 1]; m &= zz < S
            if not m.any(): continue
            S[m] = zz[m]; own[j0:j1 + 1, i0:i1 + 1][m] = len(names) - 1
            if uv is None: c = np.array(col) * (.35 + .65 * abs(nrm[q].mean(0) @ np.array([.2, -.5, .84])))
            elif col is not None: c = np.array(col)
            else: g = (w0[..., None] * uv[q[0]] + w1[..., None] * uv[q[1]] + w2[..., None] * uv[q[2]])[m]; c = pic[np.clip((g[:, 1] * pic.shape[0]).astype(int), 0, pic.shape[0] - 1), np.clip((g[:, 0] * pic.shape[1]).astype(int), 0, pic.shape[1] - 1)] * 1.15
            C[j0:j1 + 1, i0:i1 + 1][m] = c
    return C, own, names
if __name__ == '__main__':
    D = pickle.load(open(sys.argv[1], 'rb')); v = [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 and ',' in sys.argv[3] else [-.36, -.42, .66, -.2, .3, .46, 62]; W, H = 1500, 900
    C, own, names = draw(D, np.array(v[:3]), np.array(v[3:6]), v[6], W, H, sys.argv[-1] == 'far'); Image.fromarray(np.clip(C, 0, 255).astype('u1')).save(sys.argv[2])
