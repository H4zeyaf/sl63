"""Places inside the right rear corner of the car that nobody outside can see: for a lamp's one point of light when its bars glow by themselves. Looks from each place in 1,500 directions; only a surface
whose front faces the outside hides it (the game draws fronts only). Boot lid shut and off.   python -I mods/sl63/src/hidden_spot.py <parts.pkl>"""
import pickle, sys, numpy as np
P = [p for p in pickle.load(open(sys.argv[1], 'rb'))['parts'] if p['kind'] not in ('glass', 'lamp_glass')]; V = np.concatenate([p['pos'][p['tris']] for p in P]); lid = np.concatenate([[p['bone'].startswith('boot') or p['bone'].startswith('brakelight_m')] * len(p['tris']) for p in P]); k = (V[..., 1].min(1) < -1.3) & (V[..., 0].max(1) > -.2); V, lid = V[k], lid[k]
A, e1, e2 = V[:, 0], V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]; N = np.cross(e1, e2); n = 1500; i = np.arange(n) + .5; z = 1 - 2 * i / n; a = np.pi * (1 + 5 ** .5) * i; D = np.c_[np.cos(a) * np.sqrt(1 - z * z), np.sin(a) * np.sqrt(1 - z * z), z]
def seen(p, off):
    s = p - A; q = np.cross(s, e1); ok = ~off; out = 0
    for d in D:
        det = N @ -d; f = ok & (det < -1e-12); h = np.cross(d, e2[f]); a_ = (e1[f] * h).sum(1); u = (s[f] * h).sum(1) / a_; v = q[f] @ d / a_; t = (e2[f] * q[f]).sum(1) / a_; out += not ((u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4)).any()
    return out / n
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    C = [np.array([x, y, z_]) for x in (.60, .70, .78) for y in (-2.0, -2.1, -2.2) for z_ in (.08, .18, .28)]
    with ProcessPoolExecutor(9) as ex: r = sorted(zip(ex.map(seen, C, [lid] * len(C)), [c.tolist() for c in C]))
    for share, c in r[:6]: print(c, 'open to the outside: %.1f %% with the lid off, %.1f %% shut' % (100 * share, 100 * seen(np.array(c), lid & False)))
