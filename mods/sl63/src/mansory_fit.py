"""Lays the Mansory model over our SL63: one move and size for the whole car, then a soft bend that takes its body onto ours. Writes work/mansory/fit.npz.
  python -I mods/sl63/src/mansory_fit.py
Its own painted panels (fenders 22, bumpers 118, boot 30, doors) are the same car as ours, so where they have to go is known; the kit's pieces ride along."""
import os, pickle, sys; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', ROOT + '/mods/sl63/src']
import numpy as np; from scipy.spatial import cKDTree
W = ROOT + '/mods/sl63/work/'
def raw(): return {p['id']: p for p in pickle.load(open(W + 'mansory/raw.pkl', 'rb'))}
def turn(v): return np.asarray(v, float)[..., [0, 2, 1]] * [1, -1, 1]          # its front at -z, up y -> the game's front +y, up z
def dense(t, step=.015, seed=0):
    f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); a = np.linalg.norm(f, axis=1) / 2; r = np.random.default_rng(seed); k = r.choice(len(t), int(a.sum() / step ** 2) + 1, p=a / a.sum()); u, v = r.random(len(k)), r.random(len(k)); s = u + v > 1; u[s], v[s] = 1 - u[s], 1 - v[s]; return t[k, 0] + (t[k, 1] - t[k, 0]) * u[:, None] + (t[k, 2] - t[k, 0]) * v[:, None], f[k] / (2 * a[k][:, None] + 1e-12)
def main():
    R = raw(); BASE = (22, 118, 30, 43, 54); q, qn = zip(*(dense(turn(R[i]['pos'])) for i in BASE)); own = np.repeat(BASE, [len(x) for x in q]); q, qn = np.concatenate(q), np.concatenate(qn)
    D = pickle.load(open(W + 'pkl/parts.pkl', 'rb'))['parts']; ours, on = dense(np.concatenate([p['pos'][p['tris']] for p in D if p['kind'] == 'paint' and p['bone'] in ('bodyshell', 'bumper_f', 'bumper_r', 'boot_mesh', 'spoiler', 'wing_lf', 'wing_rf', 'door_dside_f', 'door_pside_f')]), .010); T = cKDTree(ours)
    for name, x in (('Mansory', q), ('ours', ours)): print(name, x.min(0).round(3), x.max(0).round(3))
    A = np.eye(3); t = (ours.min(0) + ours.max(0)) / 2 - (q.min(0) + q.max(0)) / 2; s = np.ones(3)
    for k in range(60):          # nearest places, the far ones left out; a size for each direction
        p = q * s + t; d, i = T.query(p); m = (d < max(.012, .10 * .93 ** k)) & (np.abs((qn * on[i]).sum(1)) > .75); w = ours[i][m]
        for a in range(3):          # along the skin's normal only: it may slide
            pass
        n = on[i][m]; J = np.c_[n * q[m], n]; r = (n * w).sum(1); x, *_ = np.linalg.lstsq(np.r_[J, np.c_[np.eye(3) * 3, np.zeros((3, 3))]], np.r_[r, np.ones(3) * 3 * x[:3].mean() if k else np.ones(3) * 3], rcond=None); s, t = x[:3], x[3:]
    p = q * s + t; d, i = T.query(p); off = np.abs(((p - ours[i]) * on[i]).sum(1)); print('size', s.round(4), 'move', t.round(4)); 
    for b in BASE: k = own == b; print('  piece %d: off our skin, median %.1f mm, 90%% %.1f mm' % (b, 1000 * np.median(d[k]), 1000 * np.percentile(d[k], 90)))
    wheel = lambda ids: np.mean([(turn(R[j]['pos']).reshape(-1, 3).min(0) + turn(R[j]['pos']).reshape(-1, 3).max(0)) / 2 for j in ids], 0) * s + t; print('its wheels, laid over: front', wheel((3, 12)).round(3), 'rear', wheel((7, 9)).round(3))
    np.savez(W + 'mansory/fit.npz', s=s, t=t)
if __name__ == '__main__': main()
