"""The second video (youtu.be/EOXj7xrIcaQ, from behind on the left, the top goes down from 0:54): camera per frame, as video_solve.py. Also the side rails' ends from the first.
  python -I mods/sl63/src/video_solve2.py"""
import json, pickle, sys; sys.dont_write_bytecode = True; sys.path.insert(0, __file__.replace('\\', '/').rsplit('/', 1)[0])
import numpy as np; from scipy.optimize import least_squares
CX, CY = 255., 143.5; ROOT = __file__.replace('\\', '/').rsplit('/src/', 1)[0]
O = pickle.load(open(ROOT + '/work/pkl/open.pkl', 'rb')); allp = lambda w: np.concatenate([p['pos'].reshape(-1, 3) for p in O if w(p)])
tl = allp(lambda p: 'taillight' in p['mesh'].lower() and p['pos'][:, :, 0].mean() > 0); sw = allp(lambda p: p['mesh'].endswith('steeringwheel')).mean(0); hd = allp(lambda p: p['mesh'].endswith('seat_L')); hd = hd[hd[:, 2] > hd[:, 2].max() - .02].mean(0)
RIM = np.array([(.70, 1.20, .975), (.67, 1.35, .978), (.60, 1.50, .985), (.53, 1.53, .99), (.46, 1.55, .995), (.33, 1.58, 1.), (.17, 1.60, 1.01), (0, 1.605, 1.015), (-.17, 1.60, 1.01), (-.33, 1.58, 1.), (-.46, 1.55, .995)])          # the rear edge of the opening
P3 = dict(gap=(.80, .71, .965), end=(.74, 1.03, .985), hd=tuple(hd), sw=tuple(sw), tip=tuple(tl[tl[:, 1].argmin()]))
F = {54.5: dict(gap=(357, 237), sw=(150, 180), hd=(305, 130)), 54.9: dict(gap=(342, 256), sw=(118, 190), hd=(283, 122), end=(432, 235)), 55.3: dict(gap=(272, 258), sw=(44, 202), hd=(222, 128), end=(372, 230), rim=(492, 200)), 55.7: dict(gap=(210, 240), hd=(170, 117), end=(322, 210), rim=(427, 178)),
     56.1: dict(gap=(163, 232), hd=(132, 105), end=(287, 200), rim=(393, 155)), 56.5: dict(gap=(85, 235), hd=(70, 90), end=(243, 195), rim=(373, 147), tip=(470, 240)), 57.0: dict(end=(180, 200), rim=(357, 142), tip=(465, 255)), 57.5: dict(end=(160, 195), rim=(347, 127), tip=(454, 247)),
     58.0: dict(end=(163, 190), rim=(347, 125), tip=(450, 243)), 58.5: dict(end=(160, 180), rim=(349, 120), tip=(455, 240)), 59.0: dict(end=(165, 180), rim=(353, 120), tip=(460, 240)), 59.5: dict(end=(172, 185), rim=(364, 120), tip=(475, 247)), 60.0: dict(end=(202, 262), rim=(401, 165)), 60.5: dict(end=(222, 282), rim=(420, 197))}
T = list(F); n = len(T)
def rot(yaw, pitch, roll):
    f = np.array([-np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)]); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); d = np.cross(f, r); c, s = np.cos(roll), np.sin(roll); return np.array([c * r + s * d, -s * r + c * d, f])
def proj(c, foc, p): q = (np.atleast_2d(p) - c[:3]) @ rot(*c[3:]).T; return np.c_[CX + foc * q[:, 0] / q[:, 2], CY + foc * q[:, 1] / q[:, 2]]
def res(v):
    C = v[:-1].reshape(n, 6); o = []
    for c, t in zip(C, T):
        for k, d in F[t].items():
            u = proj(c, v[-1], RIM) if k == 'rim' else proj(c, v[-1], P3[k]); u = u[u[:, 0].argmax()] if k == 'rim' else u[0]; o += list((u - d) / (8 if k in ('hd', 'tip', 'sw') else 5))
        o += [(c[0] - 2.4) / .8, (c[2] - 1.65) / .15, c[5] / .12]
    dt = np.diff(T)[:, None]; o += list((np.diff(C, axis=0) / dt / [1, 1, .3, .5, .4, .3] / 1.5).ravel()); return np.array(o + [(v[-1] - 420) / 150])
if __name__ == '__main__':
    best = min((least_squares(res, np.r_[np.concatenate([[2.4, y0 + .15 * (t - 54.5), 1.65, yaw, -.25, 0] for t in T]), f], loss='soft_l1', max_nfev=60, x_scale='jac') for y0, yaw, f in ((.6, 0, 420), (1.2, -.4, 380))), key=lambda s: s.cost); C, foc = best.x[:-1].reshape(n, 6), best.x[-1]
    print('cost %.1f focal %.0f' % (best.cost, foc), {k: np.round(v, 2).tolist() for k, v in P3.items()})
    for c, t in zip(C, T):
        e = [np.hypot(*(((lambda u: u[u[:, 0].argmax()])(proj(c, foc, RIM)) if k == 'rim' else proj(c, foc, P3[k])[0]) - np.array(d))) for k, d in F[t].items()]; print('%.1f camera %s yaw %.0f pitch %.0f | off %s' % (t, c[:3].round(2).tolist(), *np.degrees(c[3:5]), np.round(e).astype(int).tolist()))
    json.dump(dict(focal=foc, frames={'%.1f' % t: dict(at=c[:3].tolist(), axes=rot(*c[3:]).tolist()) for t, c in zip(T, C)}), open(ROOT + '/work/video_cameras2.json', 'w'))
    J = json.load(open(ROOT + '/work/video_cameras.json')); print('side rail in the first video: hung up at / lower end / its link\'s end')
    R_ = {5.25: ((240, 208), (172, 273)), 5.40: ((242, 185), (194, 278)), 5.55: ((242, 170), (205, 268), (127, 275)), 5.85: ((225, 125), (222, 240), (122, 255)), 6.10: ((192, 125), (222, 243), (109, 258)), 6.40: ((155, 145), (218, 255), (100, 278)), 6.70: ((90, 192), (190, 280), (62, 305)), 7.00: ((88, 262), (215, 322), (62, 350)), 7.20: ((105, 292), (238, 330))}
    for t, q in R_.items():
        c = J['frames']['%.2f' % t]; A = np.array(c['axes']); o = []
        for x, y in q: r = A.T @ np.array([(x - 255) / J['focal'], (y - 425) / J['focal'], 1]); w = np.array(c['at']) + r * (-.58 - c['at'][0]) / r[0]; o.append('%.2f %.2f' % (w[1], w[2]))
        print(t, ' | '.join(o))
