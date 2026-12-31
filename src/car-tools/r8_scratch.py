"""Scratches on the R8's paint. Used by r8_build.py and r8_part.py.

What the game needs for them, read from the Comet (24 December 2026):
- Coordinate set 30 is one sheet for the whole car, on which no two panels overlap. The mod shop's hood lies on the same spot as the normal one.
- The last byte of slot 25 is the number of the panel: hood 0 and 1, rear deck 6 and 7 ... 63 is 'none'. The third byte is 254 on the outside.
- The first byte of slot 24 mixes in the material's second layer. It is 0 on the Comet's paint, up to 254 on the Phoenix's, on panels with numbers
  too. The R8 stays on 254: see look() in r8_build.py.
The R8 had one point of set 30, number 63 and 254, as the Opel mod has. The tangent follows the sheet's u, as on the Comet.

Set 31 is a template all cars share, for hand prints and splashes. Every piece takes the Comet's place on it. Set 28 is one point on part of the
Comet's paint too, so it stays.

Sheet: every panel is seen from up to six sides, each view is a flat piece, laid beside the others. Pieces keep their scale.
"""
import numpy as np
from scipy.spatial import cKDTree; from scipy.ndimage import binary_dilation; from scipy.signal import fftconvolve
GONE = ('fuel_tank', 'roof_cover', 'bonnet_mesh', 'doorlight_lf', 'doorlight_rf')          # painted parts the hard top hides
DIRS = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)
RIGHT = np.array([(0, 1, 0), (0, -1, 0), (-1, 0, 0), (1, 0, 0), (1, 0, 0), (-1, 0, 0)], float); UP = np.cross(DIRS, RIGHT)          # seen from outside: u to the right, v down
def number(bone, c, hard=False):
    """the panel's number, by the joint it is on and the middle of the triangle (x, y, z), as on the Comet"""
    x, y, z = c.T; r = x > 0; w = np.where
    if bone in ('bumper_r', 'panel'): return w(z < .08, w(r, 23, 22), w(np.abs(x) > .65, w(r, 21, 18), w(r, 20, 19)))
    if hard:
        top = z > .47; return w(top & (y > .1), w(r, 56, 51), w(top & (y > -.6), w(r, 53, 52), w(top, w(r, 55, 54), w(np.abs(x) < .5, w(r, 7, 6), w(r, 77, 71)))))
    if bone in ('skirt_l', 'skirt_r'): return w(r, 60, 58)
    if bone == 'boot_mesh': return w(r, 1, 0)
    if bone == 'roof_cover': return w(r, 7, 6)
    if bone == 'bonnet_mesh': return w(r, 9, 8)
    if bone == 'bumper_f': return w(z > .07, w(r, 15, 12), w(r, 14, 13))
    if bone in ('door_dside_f', 'doorlight_lf'): return w(z > .37, 24, 25)
    if bone in ('door_pside_f', 'doorlight_rf'): return w(z > .37, 32, 33)
    if bone == 'fuel_tank': return w(r, 77, 71)
    if bone == 'bodyshell': return w((z > .43) & (y > .1), w(r, 56, 51), w(z < -.14, w(r, 60, 58), w(y > .75, w(r, 87, 83), w(r, 77, 71))))
    raise ValueError(bone)
def points(pos, tris, step=.008):
    """points all over a surface, and the triangle each is on"""
    c = pos[tris]; long = np.max([np.linalg.norm(c[:, i] - c[:, i - 1], axis=1) for i in range(3)], 0); n = np.clip(np.ceil(long / step), 1, 60).astype(int); P, T = [], []
    for q in np.unique(n):
        k = np.flatnonzero(n == q); w = np.array([(i + 1 / 3, j + 1 / 3, q - i - j - 2 / 3) for i in range(q) for j in range(q - i)] + [(i + 2 / 3, j + 2 / 3, q - i - j - 4 / 3) for i in range(q - 1) for j in range(q - 1 - i)]) / q
        P.append(np.einsum('wk,tkc->twc', w, c[k]).reshape(-1, 3)); T.append(np.repeat(k, len(w)))
    return np.concatenate(P), np.concatenate(T)
CELL, SIDE = .012, 700
def views():
    k = np.arange(48) + .5; h = 1 - 2 * k / 48; a = 2 * np.pi * k / ((1 + 5 ** .5) / 2); v = np.c_[np.cos(a) * np.sqrt(1 - h * h), np.sin(a) * np.sqrt(1 - h * h), h]
    for v in v[v[:, 2] > -.35]: r = np.cross(v, (0, 0, 1.)); r /= np.linalg.norm(r); yield v, r, np.cross(r, v)
def place(p, r, u): q = np.floor(np.c_[p @ r, p @ u] / CELL).astype(np.int64) + SIDE // 2; return q[:, 0] * SIDE + q[:, 1]
def outline(shapes):
    """for every view, how near the car comes in each small square. shapes: [(pos, tris)]"""
    B = np.concatenate([points(p, t, .011)[0] for p, t in shapes if len(t)]); B = B[np.unique(np.floor(B / .005).astype(np.int64) @ (1, 4096, 4096 ** 2), return_index=True)[1]]; tops = []
    for v, r, u in views():
        q = place(B, r, u); h = B @ v; o = np.argsort(h, kind='stable'); top = np.full(SIDE * SIDE, -9., np.float32); top[q[o]] = h[o]; tops.append(top)          # the last one written is the nearest
    return tops
def seen(pos, tris, tops, slack=.03):
    """which triangles can be seen from outside"""
    P, T = points(pos, tris, .011); t = pos[tris]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12; hit = np.zeros(len(t), bool)
    for (v, r, u), top in zip(views(), tops): m = (n @ v > .15)[T] & ~hit[T]; hit[T[m][P[m] @ v > top[place(P[m], r, u)] - slack]] = True
    return hit
def template(z):
    """where the Comet's paint lies in set 31: {(panel, seen from): (map from place to u, v, middle)}"""
    from zft import decode
    o, rest = {}, 0.; P, U, Q, N = [], [], [], []
    for g in z.lod[0]:
        if z.mats[g['mat']]['shader'] != 0x4aa38282: continue
        d = decode(z, g)
        if 'c25' not in d or 'uv31' not in d: continue
        t = d['tris']; k = (d['c25'][t[:, 0], 2] == 254) & (d['c25'][t[:, 0], 3] != 63) & (d['c24'][t[:, 0], 3] != 9); t = t[k]; c = d['pos'][t]; n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]); P.append(c); U.append(d['uv31'][t].astype(float)); Q.append(d['c25'][t[:, 0], 3].astype(int)); N.append((n @ DIRS.T).argmax(1))
    P, U, Q, N = map(np.concatenate, (P, U, Q, N))
    for q in np.unique(Q):
        for v in range(6):
            k = (Q == q) & (N == v)
            if k.sum() < 25: continue
            p, u = P[k].reshape(-1, 3), U[k].reshape(-1, 2); A = np.c_[p @ RIGHT[v], p @ UP[v], np.ones(len(p))]; m, _, rank, _ = np.linalg.lstsq(A, u, rcond=None)
            off = float(np.percentile(np.abs(A @ m - u), 90))
            if rank == 3 and off < .03: o[int(q), v] = m, p.mean(0), off
    return o
class Sheet30:
    """the layout. full: [(what it hangs on, hard top or not, pos, nrm, tris)], in the way: {hard: [(pos, tris)]}"""
    def __init__(s, full, blockers, comet):
        s.like = template(comet)
        s.tree, s.box = {}, {}; jobs = []; tops = {h: outline(L) for h, L in blockers.items()}
        for bone, hard, pos, nrm, tris in full:
            out = seen(pos, tris, tops[hard]); c = pos[tris].mean(1); f = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]); area = np.linalg.norm(f, axis=1) / 2; f /= 2 * area[:, None] + 1e-12; m = nrm[tris].mean(1); m /= np.linalg.norm(m, axis=1)[:, None] + 1e-12; no = number(bone, c, hard); P, T = points(pos, tris, .015); s.tree[bone, hard] = cKDTree(P), f[T], out[T]; dots = m @ DIRS.T
            for q in np.unique(no[out]):
                k = out & (no == q); best = dots[k].argmax(1); share = np.bincount(best, area[k], 6); use = np.flatnonzero(share >= max(.04 * share.sum(), 1e-3)); use = use if len(use) else [share.argmax()]; to = np.asarray(use)[dots[k][:, use].argmax(1)]
                for d in np.unique(to):
                    w = pos[tris[k][to == d]].reshape(-1, 3); xy = np.c_[w @ RIGHT[d], -(w @ UP[d])]; wp = points(pos, tris[k][to == d], .008)[0]; wp = np.r_[w, wp]; jobs.append(((bone, hard, int(q), int(d)), xy.min(0), xy.max(0), np.c_[wp @ RIGHT[d], -(wp @ UP[d])]))
        GRID = 384; most = .214          # as fine as the Comet's, not finer
        def lay(scale):
            """every piece in the first free spot its real shape fits in, biggest first. The hard top's pieces may lie where the parts are that it hides"""
            used = {h: np.zeros((GRID, GRID), bool) for h in (False, True)}; spots = []
            for key, a, b, w in jobs:
                best = None; q = (w - a) * scale; H = (b - a)[1] * scale
                for turn in (False, True):
                    g = (np.c_[H - q[:, 1], q[:, 0]] if turn else q) * GRID; n = np.ceil(g.max(0)).astype(int) + 3
                    if n.max() > GRID: continue
                    mask = np.zeros(n, bool); c = np.floor(g).astype(int) + 1; mask[c[:, 0], c[:, 1]] = True; mask = binary_dilation(mask, np.ones((3, 3), bool)); free = used[True] if key[1] else used[False] if key[0] in GONE else used[False] | used[True]
                    hits = fftconvolve(free.astype(np.float32), mask[::-1, ::-1].astype(np.float32), 'valid') if free.any() else np.zeros((GRID - n[0] + 1, GRID - n[1] + 1)); ok = np.argwhere(hits < .5)
                    if len(ok): i = np.argmin(np.maximum(ok[:, 0] + n[0], ok[:, 1] + n[1]) * 1000 + ok.sum(1)); x = ok[i]; score = max(x + n); best = min(best or (9e9,), (score, turn, x.tolist(), mask), key=lambda t: t[0])
                if best is None: return None
                _, turn, x, mask = best; spots.append(((np.array(x) + 1.) / GRID, turn))
                for h in (False, True):
                    if h == key[1] or not key[1] and key[0] not in GONE: used[h][x[0]:x[0] + mask.shape[0], x[1]:x[1] + mask.shape[1]] |= mask
            return spots, used
        jobs.sort(key=lambda j: -np.prod(j[2] - j[1])); s.scale = most
        while (r := lay(s.scale)) is None: s.scale *= .97
        for (key, a, b, _), (at, turn) in zip(jobs, r[0]): s.box[key] = a, b, at, turn
        print(f'   scratches: {len(jobs)} pieces on the sheet, {s.scale:.3f} of it a metre (the Comet .214), {r[1][False].mean():.2f} of it used, {r[1][True].mean():.2f} with the hard top')
    def uv(s, key, p):
        a, b, at, turn = s.box[key]; d = key[3]; q = (np.clip(np.c_[p @ RIGHT[d], -(p @ UP[d])], a, b) - a) * s.scale
        return at + (np.c_[(b - a)[1] * s.scale - q[:, 1], q[:, 0]] if turn else q), (-(-UP[d]) if turn else RIGHT[d])
    def splash(s, key, p):
        """place in set 31: like the Comet's same panel seen from the same side, else like its nearest panel seen from there"""
        m = s.like.get(key[2:]) or min((v for k, v in s.like.items() if k[1] == key[3]), key=lambda v: np.linalg.norm(v[1] - p.mean(0))); return np.c_[p @ RIGHT[key[3]], p @ UP[key[3]], np.ones(len(p))] @ m[0]
    def dress(s, bone, hard, pos, nrm, tris, base):
        """a painted piece, of any level of detail -> (which old point each new one is, triangles, look, tangents). base: look() of plain paint"""
        tree, f, out = s.tree[bone, hard]; c = pos[tris].mean(1); n = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12; j = tree.query(c, k=12)[1]; fit = (f[j] * n[:, None]).sum(2) > .5; first = np.where(fit.any(1), fit.argmax(1), 0); vis = out[j[np.arange(len(c)), first]] & fit.any(1)
        m = nrm[tris].mean(1); no = number(bone, c, hard); dots = m @ DIRS.T; piece = np.full(len(tris), -1); keys = [k for k in s.box if k[:2] == (bone, hard)]
        for q in np.unique(no[vis]):
            K = [i for i, k in enumerate(keys) if k[2] == q]
            if K: k = vis & (no == q); piece[k] = np.array(K)[dots[k][:, [keys[i][3] for i in K]].argmax(1)]
        u, inv = np.unique(np.c_[tris.ravel(), np.repeat(piece, 3)], axis=0, return_inverse=True); old, pc = u.T; N = len(old); o = {k: np.tile(np.asarray(v, float), (N, 1)) for k, v in base.items()}; T = None
        v = nrm[old]; r = np.where((np.abs(v[:, 1]) < .9)[:, None], [[0, 1., 0]], [[1., 0, 0]])
        for i, key in enumerate(keys):
            k = pc == i
            if k.any(): w, du = s.uv(key, pos[old[k]]); o[30][k] = o[29][k] = w; o[31][k] = np.clip(s.splash(key, pos[old[k]]), -3.9, 3.9); o[25][k, 2] = 254; o[25][k, 3] = key[2]; r[k] = du
        T = r - v * (r * v).sum(1)[:, None]; l = np.linalg.norm(T, axis=1); bad = l < .05; alt = np.cross(v, np.where((np.abs(v[:, 2]) < .9)[:, None], [[0, 0, 1.]], [[1., 0, 0]])); T[bad] = alt[bad]; T /= np.linalg.norm(T, axis=1)[:, None]
        return old, inv.reshape(-1, 3), o, T, vis
def sheet(car, coupe, names, comet):
    """the layout for the whole car: car and coupe are the two .pkl contents"""
    from r8_build import groups, weld
    HARD = ('SoftTop_01', 'SoftTop_02', 'SoftTop_03', 'frame_base_mesh', 'roof_cover', 'top_frame_front_mesh', 'top_frame_mid_mesh', 'tension_frame_front_mesh', 'fuel_tank', 'doorlight_lf', 'doorlight_rf', 'engine_belt', 'splitter_r', 'bonnet_mesh'); f = lambda p: (p['pos'], p['tris']); extra = coupe['parts'] + coupe['bumper']; gone = {names.index(n) for n in HARD}
    full = [(names[p['bone']], False, p['pos'], p['nrm'], p['tris']) for p in map(weld, groups([dict(p, surf='00') if p['kind'] == 'paint' else p for p in car['parts']])) if p['kind'] == 'paint'] + [(n, True, p['pos'], p['nrm'], p['tris']) for n, k in (('chassis', 'parts'), ('panel', 'bumper')) for p in map(weld, groups(coupe[k])) if p['kind'] == 'paint']
    assert len({x[:2] for x in full}) == len(full), 'two painted pieces on one joint'
    return Sheet30(full, {False: [f(p) for p in car['parts']], True: [f(p) for p in car['parts'] if isinstance(p['bone'], np.ndarray) or p['bone'] not in gone] + [f(p) for p in extra]}, comet)
