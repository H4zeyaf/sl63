"""Where the real car's roof is at each moment of the video (youtube.com/shorts/5fYKal2uWoU): the camera of every frame is worked out from fixed points of the
car, read off gridded frames by eye (+-3 of 510 across), and with it the front panel's place. BeamNG frame of the mod.   python -I mods/sl63/src/video_solve.py"""
import numpy as np; from scipy.optimize import least_squares
CX, CY = 255., 425.          # middle of the picture. Units: 510 across
P3 = dict(hr=(-.90, .585, .80), hf=(-.90, .355, .77), cr=(-.925, .635, .54), hd=(-.36, .61, 1.20), ws=(-.60, .12, 1.225), hub=(-.88, 1.293, .35), gap=(-.80, .71, .965))          # handle's ends, crease at the door gap, headrest's top, windscreen frame's upper corner, rear hub, gap's top
F = {4.50: dict(hr=(92, 453), hf=(173, 472), cr=(83, 549), hd=(168, 307), ws=(305, 290), n=(305, 290), f=(450, 244)),
     4.70: dict(hr=(92, 455), hf=(175, 474), cr=(85, 550), hd=(170, 306), ws=(308, 290), n=(307, 285), f=(451, 243)),
     4.95: dict(hr=(105, 452), hf=(184, 470), cr=(94, 547), hd=(190, 287), ws=(319, 293), n=(304, 228), f=(441, 206)),
     5.25: dict(hr=(147, 452), hf=(223, 470), cr=(131, 547), hd=(222, 285), ws=(341, 290), n=(291, 177), f=(437, 165), r=(207, 182), pt=(75, 245), pb=(38, 357)),
     5.40: dict(hr=(175, 452), hf=(254, 472), cr=(160, 548), hd=(250, 283), ws=(370, 288), n=(300, 155), f=(442, 152), r=(208, 162), pt=(93, 245), pb=(57, 357)),
     5.55: dict(hr=(207, 452), hf=(285, 471), cr=(191, 548), hd=(282, 279), ws=(400, 285), fc=(43, 423), n=(306, 138), f=(445, 133), r=(222, 140), pt=(112, 240), pb=(87, 355)),
     5.85: dict(hr=(241, 442), hf=(328, 464), cr=(226, 547), hd=(313, 257), fc=(62, 412), hub=(5, 590), gap=(212, 366), n=(274, 95), f=(424, 88), r=(186, 108), pt=(105, 215), pb=(105, 345)),
     6.10: dict(hr=(270, 455), hf=(365, 476), cr=(252, 564), hd=(334, 255), fc=(76, 423), hub=(10, 612), gap=(237, 368), n=(244, 95), f=(398, 88), r=(148, 108), pt=(92, 225), pb=(107, 350)),
     6.40: dict(hr=(315, 465), hf=(418, 488), cr=(295, 582), hd=(365, 258), fc=(99, 434), hub=(25, 636), gap=(275, 373), n=(200, 108), f=(354, 103), r=(97, 122), pt=(58, 232), pb=(108, 355)),
     6.70: dict(hr=(334, 476), hf=(444, 500), cr=(307, 600), hd=(369, 258), fc=(93, 445), hub=(12, 664), gap=(287, 376), n=(127, 145), f=(280, 135), r=(18, 170), pt=(18, 262), pb=(92, 360)),
     7.00: dict(hr=(400, 485), cr=(369, 611), hd=(408, 237), fc=(144, 455), hub=(45, 680), gap=(340, 381), n=(122, 215), f=(247, 178), r=(6, 238), pt=(10, 310), pb=(98, 368)),
     7.20: dict(hr=(440, 485), cr=(407, 612), hd=(430, 238), fc=(179, 458), hub=(77, 690), gap=(373, 386), n=(130, 262), f=(230, 203), r=(8, 290)),
     7.40: dict(cr=(450, 634), hd=(452, 253), fc=(216, 481), hub=(112, 715), gap=(412, 399), n=(137, 330), f=(215, 240), r=(8, 338)),
     7.70: dict(fc=(294, 504), hub=(177, 750), gap=(479, 418), n=(185, 375), f=(214, 262), r=(48, 372))}
T = list(F); n = len(T)
def cams(v): return v[:6 * n].reshape(n, 6)
def rot(yaw, pitch, roll):
    """camera axes (right, down, forward) for one that looks along +x from the car's right side; yaw turns it to the back"""
    f = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)]); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); d = np.cross(f, r); c, s = np.cos(roll), np.sin(roll); return np.array([c * r + s * d, -s * r + c * d, f])
def proj(c, foc, p): q = rot(*c[3:]) @ (np.asarray(p, float) - c[:3]); return CX + foc * q[0] / q[2], CY + foc * q[1] / q[2]
A = np.array([.06, 1.30])          # the panel's front edge in the middle: what sl63_roof.py moves
def panel(m, p): b, h, a = m; a = np.radians(a); y, z = p[1] - A[0], p[2] - A[1]; return p[0], A[0] + b + y * np.cos(a) + z * np.sin(a), A[1] + h - y * np.sin(a) + z * np.cos(a)          # nose up by a
def parts(v): return cams(v), v[6 * n], v[6 * n + 1:6 * n + 3], v[6 * n + 3:6 * n + 7], v[6 * n + 7:].reshape(n, 3)
def res(v):
    C, foc, fc, (fx, fy, ry, rz), M = parts(v); o = []
    for c, t, m in zip(C, T, M):
        d = F[t]
        for k, p in [*P3.items(), ('fc', (-.90, *fc))]:
            if k in d: u = proj(c, foc, p); o += [(u[0] - d[k][0]) / (6 if k in ('hd', 'ws') else 4), (u[1] - d[k][1]) / (6 if k in ('hd', 'ws') else 4)]
        for k, p in (('n', (-.60, .12, 1.225)), ('f', (fx, fy, 1.30)), ('r', (-.60, ry, rz))):
            if k in d: u = proj(c, foc, panel(m, p)); o += [(u[0] - d[k][0]) / 4, (u[1] - d[k][1]) / 4]
        o += [(c[0] + 3) / 1.5, (c[2] - 1.6) / .25, c[5] / .05, m[2] / 40]
    o += [(fx - .35) / .25, (fy - .08) / .04, (ry - .75) / .15, (rz - 1.22) / .06, (foc - 520) / 200, (fc[0] - 1.25) / .2, (fc[1] - .82) / .1]
    dt = np.diff(T); o += list((np.diff(C[:, 0]) / dt / 2).ravel()) + list((np.diff(C[:, 2]) / dt / .6).ravel()); M0 = M / [1, 1, 60]; s = np.diff(M0, axis=0) / dt[:, None]; o += list((np.diff(s, axis=0) / 6).ravel()); o += list(M[0] / [.01, .01, 1]); return np.array(o)
def pattern(v):
    """which number depends on which unknown: found by nudging one after another once"""
    r = res(v); J = np.zeros((len(r), len(v)), bool)
    for k in (1e-3, 2.3e-2):
        w = v + k * np.sin(np.arange(len(v)) + 1); r0 = res(w)
        for i in range(len(v)): x = w.copy(); x[i] += 1e-4; J[:, i] |= res(x) != r0
    return J
def solve(a):
    y0, foc = a; v = np.concatenate([np.concatenate([[-3, y0 + .3 * (t - 4.5), 1.6, 0, -.15, 0] for t in T]), [foc, 1.25, .82, .35, .08, .75, 1.22], np.concatenate([[.35 * max(0, t - 4.6), .1, 5] for t in T])])
    s = least_squares(res, v, loss='soft_l1', jac_sparsity=pattern(v), x_scale='jac', max_nfev=70); return s.cost, s.x
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex: R_ = sorted(ex.map(solve, ((.2, 480), (.6, 620), (0, 700), (.4, 420))), key=lambda x: x[0])
    print('costs', [round(c, 1) for c, _ in R_]); class_ = type('B', (), {}); best = class_(); best.cost, best.x = R_[0]
    import json; C, foc, fc, g, M = parts(best.x); json.dump(dict(focal=foc, frames={'%.2f' % t: dict(at=c[:3].tolist(), axes=rot(*c[3:]).tolist()) for t, c in zip(T, C)}), open(__file__.replace('\\', '/').rsplit('/src/', 1)[0] + '/work/video_cameras.json', 'w')); print('cost %.1f, focal %.0f, fuel cap y %.2f z %.2f, far corner x %.2f y %.2f, rear corner y %.2f z %.2f' % (best.cost, foc, *fc, *g))
    for c, t, m in zip(C, T, M):
        d = F[t]; e = [np.hypot(*np.subtract(proj(c, foc, p), d[k])) for k, p in P3.items() if k in d]; q = []
        for k in ('pt', 'pb'):          # the glass part's side edge: where the sight line meets the plane it lies in
            if k in d: r = rot(*c[3:]).T @ np.array([(d[k][0] - CX) / foc, (d[k][1] - CY) / foc, 1]); w = c[:3] + r * (-.62 - c[0]) / r[0]; q.append(w[1:])
        print('%.2f camera x %.2f y %.2f z %.2f yaw %4.0f | off %.0f of 510 | panel back %.3f rise %.3f nose %.1f' % (t, *c[:3], np.degrees(c[3]), np.mean(e), *m), '| glass edge top y %.2f z %.2f, at the deck y %.2f z %.2f, leans %.0f' % (*q[0], *q[1], np.degrees(np.arctan2(q[0][1] - q[1][1], q[0][0] - q[1][0]))) if len(q) == 2 else '')
