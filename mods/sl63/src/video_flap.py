"""The flap beside the rear seats, from the second video (youtu.be/EOXj7xrIcaQ, 63.2 to 66.4 s): camera and flap together, from its corners read off by eye.
  python -I mods/sl63/src/video_flap.py"""
import sys; sys.dont_write_bytecode = True
import numpy as np; from scipy.optimize import least_squares; from scipy.spatial.transform import Rotation as Ro
FOC, UP = 453.78 / 510 * 1920, .2899          # the closed flap lies this much above where parts.pkl has it
FLAP = dict(FI=(.56, 1.00, .737), IR=(.484, 1.25, .754), ST=(.578, 1.268, .730), TIP=(.595, 1.487, .706), FO=(.655, 1.002, .713), NO=(.667, 1.04, .706), OU=(.716, 1.056, .687))
STILL = dict(lid=(-.484, 1.25, .754 + UP), seam=(.70, 1.42, .985), seat=(.36, 1.02, 1.02), far=(-.36, 1.02, 1.02), star=(-.36, 1.17, 1.05)); LOOSE = dict(lid=.012, seam=.06, seat=.12, far=.12, star=.08)
P = {66.4: dict(seat=(175, 104), lid=(231, 50), seam=(555, 293), star=(223, 84), far=(170, 35), FI=(80, 283), IR=(310, 216), ST=(343, 275), TIP=(521, 295)),
     65.4: dict(seat=(190, 125), lid=(238, 66), seam=(578, 322), star=(234, 103), far=(178, 50), FI=(144, 268), IR=(370, 196), ST=(418, 251), TIP=(601, 275)),
     65.0: dict(seat=(187, 131), lid=(234, 74), seam=(580, 332), star=(233, 110), far=(176, 56), FI=(140, 278), IR=(370, 203), ST=(413, 258), TIP=(602, 284)),
     64.8: dict(seat=(184, 136), lid=(234, 79), seam=(580, 338), star=(230, 115), far=(174, 61), FI=(152, 305), IR=(349, 198), ST=(414, 240), TIP=(571, 236)),
     64.6: dict(seat=(185, 143), lid=(232, 84), seam=(582, 348), star=(229, 121), far=(175, 68), FI=(199, 345), IR=(335, 177), ST=(415, 202), TIP=(545, 155)),
     64.45: dict(seat=(187, 146), lid=(234, 87), seam=(588, 352), star=(231, 124), far=(177, 70), FI=(238, 353), IR=(317, 154), ST=(414, 171), TIP=(495, 88)),
     64.3: dict(seat=(195, 145), lid=(237, 87), seam=(597, 354), star=(235, 123), far=(179, 71), FI=(273, 339), IR=(295, 137), ST=(390, 143), TIP=(437, 54), FO=(410, 391), NO=(420, 360), OU=(474, 363)),
     64.15: dict(seat=(195, 148), lid=(240, 87), seam=(601, 357), star=(236, 126), far=(180, 72), FI=(291, 332), IR=(273, 129), ST=(367, 128), TIP=(382, 46), FO=(431, 357), NO=(438, 326), OU=(477, 323)),
     64.0: dict(seat=(197, 150), lid=(240, 89), seam=(603, 360), star=(239, 126), far=(181, 73), FI=(293, 308), IR=(246, 121), ST=(329, 114), TIP=(334, 44), FO=(427, 320), NO=(430, 289), OU=(462, 289)),
     63.8: dict(seat=(198, 152), lid=(244, 92), seam=(608, 365), far=(186, 76), FI=(273, 275), IR=(203, 114), ST=(280, 106), TIP=(275, 50), FO=(396, 281), NO=(396, 256), OU=(421, 254)),
     63.6: dict(lid=(250, 95), seam=(611, 369), far=(186, 76), FI=(212, 242), IR=(145, 106), ST=(220, 106), FO=(333, 254), NO=(332, 234), OU=(360, 236)),
     63.2: dict(lid=(244, 90), seam=(616, 369), far=(186, 76), FI=(159, 224), IR=(117, 105), ST=(198, 106), FO=(290, 242), NO=(292, 226), OU=(324, 232))}
T = list(P); n = len(T); FK, SK = list(FLAP), list(STILL); F0 = np.array([FLAP[k] for k in FK]) + [0, 0, UP]; S0 = np.array([STILL[k] for k in SK]); sl = np.array([LOOSE[k] for k in SK])[:, None]; mid = F0.mean(0)
def px(q): return np.array([480 + q[0] * 1100 / 638.4, 60 + q[1] * 687 / 398.4])
def cam(c): yaw, pitch, roll = c[3:]; f = np.array([-np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)]); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); d = np.cross(f, r); a, b = np.cos(roll), np.sin(roll); return np.array([a * r + b * d, -b * r + a * d, f])
def proj(c, p, foc): q = (p - c[:3]) @ cam(c).T; return np.c_[960 + foc * q[:, 0] / q[:, 2], 540 + foc * q[:, 1] / q[:, 2]]
def unpack(v): return v[:6 * n].reshape(n, 6), np.r_[np.zeros((1, 6)), v[6 * n:12 * n - 6].reshape(n - 1, 6)], v[12 * n - 6:12 * n - 6 + F0.size].reshape(F0.shape), v[12 * n - 6 + F0.size:-1].reshape(S0.shape), v[-1] * FOC
def res(v):
    C, W, F, S, foc = unpack(v); o = [((F - F0) / .02).ravel(), ((S - S0) / sl).ravel(), [(v[-1] - 1) / .06]]
    for c, w, t in zip(C, W, T):
        f = Ro.from_rotvec(w[:3]).apply(F - mid) + mid + w[3:]; a, b = proj(c, f, foc), proj(c, S, foc)
        for k, q in P[t].items(): o.append(((a[FK.index(k)] if k in FLAP else b[SK.index(k)]) - px(q)) / (4 if k != 'TIP' else 12))
        o.append([c[5] / .1, (c[2] - 1.75) / .15])
    c, w = C[-1], W[-1]; m = Ro.from_rotvec(w[:3]).apply([0, 0, 1.]) * [-1, 1, 1]; d = (mid + w[3:]) * [-1, 1, 1] - c[:3]; o.append([(m @ d / np.linalg.norm(d) + .03) / .015])          # 63.2: the other side's flap is seen on its edge, a little of its upper side
    dt = np.abs(np.diff(T))[:, None]; o += [(np.diff(C, axis=0) / dt / [.4, .4, .2, .3, .3, .2]).ravel(), (np.diff(W, axis=0)[1:] / dt[1:] / [6, 6, 6, 1.5, 1.5, 1.5]).ravel()]; return np.concatenate([np.ravel(x) for x in o])
def solve(seed):
    if len(sys.argv) > 1: return least_squares(res, np.load(sys.argv[1])['v'], loss='soft_l1', x_scale='jac', max_nfev=60)
    r = np.random.default_rng(seed); ax = np.array([.6, .5, .1]) + r.normal(0, .35, 3); ax /= np.linalg.norm(ax); W = [ax * a + 0 for a in np.radians(np.interp(T[1:], (63.2, 63.6, 64.15, 64.6, 65), (140, 125, 80, 35, 4))) * r.choice([1, -1])]
    v = np.concatenate([np.tile([1.7 + r.normal(0, .2), .95 + r.normal(0, .2), 1.75, r.normal(-.05, .15), -.5, 0], n), np.c_[np.array(W), np.tile([0, 0, .15], (n - 1, 1))].ravel(), F0.ravel(), S0.ravel(), [1]]); return least_squares(res, v, loss='soft_l1', x_scale='jac', max_nfev=80)
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(1 if len(sys.argv) > 1 else 8) as X: L = sorted(X.map(solve, range(1 if len(sys.argv) > 1 else 24)), key=lambda s: s.cost)
    print('costs', [round(s.cost, 1) for s in L[:10]])
    C, W, F, S, foc = unpack(L[0].x); print('focal', round(foc), 'camera', C[0].round(2), C[-1].round(2)); print('flap corners against the mod, mm', dict(zip(FK, ((F - F0) * 1000).round().astype(int).tolist())))
    for c, w, t in zip(C, W, T):
        f = Ro.from_rotvec(w[:3]).apply(F - mid) + mid + w[3:]; a, b = proj(c, f, foc), proj(c, S, foc); e = max(np.hypot(*((a[FK.index(k)] if k in FLAP else b[SK.index(k)]) - px(q))) for k, q in P[t].items() if k != 'TIP'); g = np.linalg.norm(w[:3]); u = Ro.from_rotvec(w[:3]).apply([[0, 0, 1], [0, 1, 0]])
        print('%.2f turned %4.0f about %s | up side looks %s, tail points %s | middle at %s | off %.0f px' % (t, np.degrees(g), (w[:3] / (g + 1e-9)).round(2), u[0].round(2), u[1].round(2), (mid + w[3:]).round(3), e))
    np.savez(__file__.replace('\\', '/').rsplit('/src/', 1)[0] + '/work/video_flap.npz', T=T, C=C, W=W, F=F, S=S, foc=foc, mid=mid, v=L[0].x)
