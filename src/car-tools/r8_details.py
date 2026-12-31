"""Everything of the BeamNG R8 that was left out before. Run after r8_engine.py and before r8_inside.py.

  python -I r8_details.py <parts.pkl> <coupe-parts.pkl> <beamng-spyder.pkl> <beamng-coupe.pkl> <folder with the mod's pictures> <r8 _hi.zft> <out parts> <out coupe-parts> <comet7_hi.zft>

- The machinery behind the bumpers and under the car: frames, radiators, hoses, gearbox, headers, tanks, liners of the front wheel arches.
  Not the wheels, brakes, arms, shafts, steering rack and front sway bar: the game has its own, and these could not move.
  The liners are the Comet's, made for the game's tyre: the mod's leave 3 cm too little room.
- What the mod shows as pictures: button signs, badges, screws, stickers, stitches, the dials. They are cut out as real shapes, in the
  surfaces the game has: silver for light print, black, and red lamp glass for red, as in the Opel mod.
Left out: warning lights and the two live screens (BeamNG's own pictures), and the needle, which would stand still.
"""
import os, pickle, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numba, numpy as np; from contourpy import contour_generator, FillType; from PIL import Image; from scipy import ndimage as nd; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from zft_write import Zft, Mesh, decode
S, T = np.array((-.98592, -.99161, .98851)), np.array((-.0001, -.1132, -.4199))          # BeamNG's places to ours, fitted anew below
MACHINE = ('front_subframe', 'radiator', 'radhose', 'diff_F', 'lowerarm_mount', 'upperarm_mount', 'rear_subframe', 'transaxle', 'header_na', 'fuel_', 'transfercase', 'driveshaft', 'coolantlines', 'tierod_mount', 'swaybar_R', 'swaybar_mount_R')
ENGINE = ('transaxle', 'header_na')          # hang on the engine, so they shake with it
PICTURE = {'r8_intsym': 'aud_r8v10plus_16_symbols_001_diff', 'r8_intsym2': 'tex_audi_r8_v10_decals_a_sdf_miphr', 'r8_doorsym': 'textured2a_diff', 'r8_quattro1': 'quattro_001_opac', 'r8_gauge': 'r8_plus_gauges', 'r8_symemb': 'aud_r8v10plus_16_symbols_embossed_opac', 'r8_bumpersym': 'car_audi_r8v10_2019_badge_d',
           'r8_bumpersymrear': 'r8_004_glos', 'r8_stitching': '', 'r8_stitching2': 'stitch_005_opac', 'r8_badge14': 'aud_badge_014_nrml', 'r8_screw3': 'screw_003_opac', 'r8_screw17': 'screw_017_diff', 'r8_screw29': 'screw_029_opac', 'r8_screw36': 'screw_036_opac', 'r8_screw37': 'screw_037_opac', 'r8_screw43': 'screw_043_opac', 'r8_bulletscrew': 'rivet_003_nrml', 'r8_capsule': 'capsule_016_nrml', 'r8_capsule16': 'capsule_016_nrml'}
ONE = {'r8_badge14': 'light', 'r8_bulletscrew': 'dark', 'r8_capsule': 'dark', 'r8_capsule16': 'dark', 'r8_stitching2': 'red'}          # pictures whose colours don't count
PLATE = {'r8_doorsym'}; NOBLACK = {'r8_gauge', 'r8_intsym', 'r8_intsym2'}          # stickers get a black plate; black on black isn't needed
SURF = dict(light=('detail', '1f'), dark=('detail', '09'), red=('lglass', (14, 255)), amber=('lglass', (10, 255)))
def simplify(p, tol):
    """Douglas-Peucker on a closed line"""
    n = len(p)
    if n < 5: return p
    a = int(np.argmin(p[:, 0])); p = np.roll(p, -a, 0); b = int(np.argmax(((p - p[0]) ** 2).sum(1))); keep = np.zeros(n + 1, bool); q = np.r_[p, p[:1]]; keep[[0, b, n]] = True; st = [(0, b), (b, n)]
    while st:
        i, j = st.pop()
        if j - i < 2: continue
        d = q[j] - q[i]; l = np.hypot(*d); r = q[i + 1:j] - q[i]; e = np.abs(r[:, 0] * d[1] - r[:, 1] * d[0]) / l if l > 1e-12 else np.hypot(*r.T); k = int(e.argmax())
        if e[k] > tol: keep[i + 1 + k] = True; st += [(i, i + 1 + k), (i + 1 + k, j)]
    return q[:-1][keep[:-1]]
def area(p): x, y = p.T; return .5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))
def inside(p, a, b, c): f = lambda u, v: (v[0] - u[0]) * (p[:, 1] - u[1]) - (v[1] - u[1]) * (p[:, 0] - u[0]); return (f(a, b) >= -1e-12) & (f(b, c) >= -1e-12) & (f(c, a) >= -1e-12)
def cut_up(outer, holes):
    """a flat shape with holes in triangles: holes are joined to the outline, then ears are cut off"""
    P = outer if area(outer) > 0 else outer[::-1]
    for h in sorted((h if area(h) < 0 else h[::-1] for h in holes), key=lambda h: -h[:, 0].max()):
        i = int(h[:, 0].argmax()); m = h[i]; A, B = P, np.roll(P, -1, 0); k = ((A[:, 1] <= m[1]) & (B[:, 1] > m[1])) | ((B[:, 1] <= m[1]) & (A[:, 1] > m[1]))
        if not k.any(): continue
        t = (m[1] - A[k, 1]) / (B[k, 1] - A[k, 1]); x = A[k, 0] + t * (B[k, 0] - A[k, 0]); ok = x >= m[0]
        if not ok.any(): continue
        e = np.flatnonzero(k)[ok][x[ok].argmin()]; hit = np.array([x[ok].min(), m[1]]); j = e if P[e, 0] > P[(e + 1) % len(P), 0] else (e + 1) % len(P); tri = (m, hit, P[j]); tri = tri if area(np.array(tri)) > 0 else (tri[0], tri[2], tri[1]); c = np.flatnonzero(inside(P, *tri) & (np.abs(P - P[j]).sum(1) > 1e-12))
        if len(c): d = P[c] - m; j = int(c[np.lexsort((np.hypot(*d.T), np.abs(np.arctan2(d[:, 1], d[:, 0])).round(9)))[0]])
        P = np.concatenate([P[:j + 1], np.roll(h, -i, 0), h[i:i + 1], P[j:]])
    ix = list(range(len(P))); out = []
    while len(ix) > 3:
        best = None
        for s in range(len(ix)):
            a, b, c = ix[s - 1], ix[s], ix[(s + 1) % len(ix)]; u, v, w = P[a], P[b], P[c]; cr = (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
            if cr <= 1e-14:
                if cr > -1e-14: best = (s, None); break
                continue
            o = P[[q for q in ix if q not in (a, b, c)]]; o = o[(np.abs(o - u).sum(1) > 1e-12) & (np.abs(o - v).sum(1) > 1e-12) & (np.abs(o - w).sum(1) > 1e-12)]
            if not len(o) or not inside(o, u, v, w).any(): best = (s, (a, b, c)); break
        if best is None: break
        if best[1]: out.append(best[1])
        del ix[best[0]]
    if len(ix) == 3: out.append(tuple(ix))
    return P, np.array(out, int).reshape(-1, 3)
def clip(poly, tri):
    """the part of a convex shape inside a triangle (both counter-clockwise)"""
    for i in range(3):
        a, b = tri[i], tri[(i + 1) % 3]; d = (b[0] - a[0]) * (poly[:, 1] - a[1]) - (b[1] - a[1]) * (poly[:, 0] - a[0]); o = []
        for j in range(len(poly)):
            k = (j + 1) % len(poly)
            if d[j] >= 0: o.append(poly[j])
            if d[j] * d[k] < 0: o.append(poly[j] + (poly[k] - poly[j]) * d[j] / (d[j] - d[k]))
        if len(o) < 3: return None
        poly = np.array(o)
    return poly
def classes(im, mat):
    """how much each colour covers each point of the picture"""
    r, g, b, a = (im[..., k].astype(float) for k in range(4)); a = a / 255
    if mat in ('r8_bulletscrew', 'r8_capsule', 'r8_capsule16'): h, w = a.shape; y, x = np.ogrid[:h, :w]; a = ((((x + .5) / w - .5) ** 2 + ((y + .5) / h - .5) ** 2) < .2).astype(float)          # these pictures only hold relief, the round shape is meant
    if mat in ONE: return {ONE[mat]: a}
    lum = .3 * r + .59 * g + .11 * b; red = (r > 110) & (g < .5 * r) & (b < .5 * r); am = (r > 140) & (g >= .5 * r) & (b < .5 * g) & ~red | (r > 150) & (g >= .4 * r) & (b < .35 * r) & ~red; li = (lum > (118 if mat == 'r8_gauge' else 100)) & ~red & ~am; o = dict(light=li, red=red, amber=am)
    if mat not in NOBLACK | PLATE: o['dark'] = ~(li | red | am)
    return {k: a * v for k, v in o.items() if v.any()}
def cut_out(pos, uv, nrm, im, mat, fine=.00010, least=2.5e-8):
    """pos, uv: the triangles that carry the picture. -> {colour: triangles in space}, normals the same way"""
    H, W = im.shape[:2]; px = np.stack([uv[..., 0] * W, (1 - uv[..., 1]) * H], -1); key = np.round(np.c_[pos.reshape(-1, 3) * 2e4]).astype(np.int64); _, i = np.unique(key, axis=0, return_inverse=True); i = i.ravel().reshape(-1, 3); n = i.max() + 1
    lab = connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 0]], np.r_[i[:, 1], i[:, 2]])), shape=(n, n)), directed=False)[1][i[:, 0]]; O = {}
    for u in np.unique(lab):
        k = lab == u; q, x, m = pos[k], px[k], nrm[k]; e1, e2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]; det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; ok = np.abs(det) > 1e-9; A = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1); ok &= A > 1e-12
        if not ok.any(): continue
        q, x, m, det, A = q[ok], x[ok], m[ok], det[ok], A[ok]; mm = np.sqrt(np.median(A / np.abs(det))); lo = np.floor(x.min((0, 1))).astype(int) - 2; hi = np.ceil(x.max((0, 1))).astype(int) + 3
        if np.prod(hi - lo) > 4e7: print('   picture too long, left out:', mat, hi - lo); continue
        part = im[np.ix_(np.arange(lo[1], hi[1]) % H, np.arange(lo[0], hi[0]) % W)]
        for colour, f in classes(part, mat).items():
            f = nd.gaussian_filter(f, .45); f[[0, -1]] = 0; f[:, [0, -1]] = 0
            if f.max() < .5: continue
            pts, offs = contour_generator(z=f, fill_type=FillType.OuterOffset).filled(.5, 9.)
            for P, o in zip(pts, offs):
                R = [simplify(P[a:b - 1].astype(float), max(.3, fine / mm)) for a, b in zip(o, o[1:])]
                if len(R[0]) < 3 or abs(area(R[0])) * mm ** 2 < least: continue
                V, t = cut_up(R[0], [h for h in R[1:] if len(h) > 2 and abs(area(h)) * mm ** 2 > least]); V = V + lo + .5; box = V.min(0), V.max(0)
                for j in np.flatnonzero((x.max(1) > box[0]).all(1) & (x.min(1) < box[1]).all(1)):
                    y = x[j] if det[j] > 0 else x[j][::-1]; Q = q[j] if det[j] > 0 else q[j][::-1]; N = m[j] if det[j] > 0 else m[j][::-1]; B = np.linalg.inv(np.c_[y, np.ones(3)]); fn = np.cross(q[j, 1] - q[j, 0], q[j, 2] - q[j, 0])
                    for a in t:
                        if (V[a].max(0) < y.min(0)).any() or (V[a].min(0) > y.max(0)).any(): continue
                        c = clip(V[a], y)
                        if c is None: continue
                        w = np.c_[c, np.ones(len(c))] @ B; z, zn = w @ Q, w @ N
                        for h in range(1, len(c) - 1):
                            r = np.array([0, h, h + 1]); g = np.cross(z[r[1]] - z[r[0]], z[r[2]] - z[r[0]])
                            if np.linalg.norm(g) < 1e-11: continue
                            r = r if g @ fn > 0 else r[::-1]; O.setdefault(colour, []).append((z[r], zn[r]))
    return {c: (np.array([a for a, _ in L]), np.array([b for _, b in L])) for c, L in O.items()}
def pieces(pos):
    key = np.round(pos.reshape(-1, 3) * 2e4).astype(np.int64); _, i = np.unique(key, axis=0, return_inverse=True); i = i.ravel().reshape(-1, 3); n = i.max() + 1
    return connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 0]], np.r_[i[:, 1], i[:, 2]])), shape=(n, n)), directed=False)[1][i[:, 0]]
def stitches(pos, uv, nrm, rows=(.225, .92), at=(.14, .74), wide=.045):
    """a seam: the picture has two rows of thread. One flat thread a repeat and row, instead of cutting out every hair"""
    O = []; lab = pieces(pos)
    for u in np.unique(lab):
        k = lab == u; q, x, m = pos[k], uv[k].astype(float), nrm[k]; det = (x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1]) - (x[:, 1, 1] - x[:, 0, 1]) * (x[:, 2, 0] - x[:, 0, 0]); ok = np.abs(det) > 1e-9; q, x, m, det = q[ok], x[ok], m[ok], det[ok]
        for j in range(len(q)):
            w = [0, 1, 2] if det[j] > 0 else [2, 1, 0]; y, Q, N = x[j][w], q[j][w], m[j][w]; B = np.linalg.inv(np.c_[y, np.ones(3)]); fn = np.cross(q[j, 1] - q[j, 0], q[j, 2] - q[j, 0])
            for a in range(int(np.floor(y[:, 0].min())), int(np.ceil(y[:, 0].max()))):
                for b in range(int(np.floor(y[:, 1].min())), int(np.ceil(y[:, 1].max()))):
                    for r in rows:
                        c = clip(np.array([(a + at[0], b + r - wide), (a + at[1], b + r - wide), (a + at[1], b + r + wide), (a + at[0], b + r + wide)]), y)
                        if c is None: continue
                        w_ = np.c_[c, np.ones(len(c))] @ B; z, zn = w_ @ Q, w_ @ N
                        for h in range(1, len(c) - 1):
                            t = np.array([0, h, h + 1]); g = np.cross(z[t[1]] - z[t[0]], z[t[2]] - z[t[0]])
                            if np.linalg.norm(g) > 2e-8: t = t if g @ fn > 0 else t[::-1]; O.append((z[t], zn[t]))
    return dict(red=(np.array([a for a, _ in O]), np.array([b for _, b in O]))) if O else {}
# the tyres are 70 cm high and reach 13 cm out and 15 cm in from the wheel's middle (measured on the game's Comet). Middle of the wheels on the R8:
WHEEL = [(np.array([.795, 1.219, -.077]), True), (np.array([.792, -1.431, -.063]), False)]; TYRE = .350
def tyre(p, more=.003, lift=(0., .02)):
    """is a place inside a tyre, standing, turned up to 36 degrees or a little sprung"""
    q = p * [1, 1, 1]; q[:, 0] = np.abs(q[:, 0]); hit = np.zeros(len(p), bool)
    for c, turns in WHEEL:
        near = np.flatnonzero(np.abs(q - c).max(1) < .5); d0 = q[near] - c; h = np.zeros(len(near), bool)
        for a in (np.radians(range(-36, 37, 6)) if turns else (0.,)):
            for z in lift: d = d0 - [0, 0, z]; u = d[:, 0] * np.cos(a) + d[:, 1] * np.sin(a); h |= (u < .130 + more) & (u > -.150 - more) & ((d ** 2).sum(1) - u ** 2 < (TYRE + more) ** 2)
        hit[near] = h
    return hit
CUT = ('lid_arms', 'bay_side')          # hidden behind the wheelhouse: these lose what is in the way. All others are skins and give way
def halve(v, n):
    e = np.linalg.norm(v - np.roll(v, -1, 1), axis=2); i = e.argmax(1); r = np.arange(len(v)); g = lambda q: (q[r, i], q[r, (i + 1) % 3], q[r, (i + 2) % 3]); (a, b, c), (x, y, w) = g(v), g(n); m, o = (a + b) / 2, (x + y) / 2; return np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)]), np.concatenate([np.stack([x, o, w], 1), np.stack([o, y, w], 1)])
def touching(v, test):
    """does any part of a triangle lie where test says so: 0 none, 1 some, 2 all"""
    long = np.linalg.norm(v - np.roll(v, -1, 1), axis=2).max(1); size = np.clip(np.ceil(long / .012), 2, 70).astype(int); o = np.zeros(len(v), int)          # long triangles need more places, or a small bump slips through
    for k in np.unique(size): m = size == k; w = np.array([(i, j, k - i - j) for i in range(k + 1) for j in range(k + 1 - i)]) / k; h = test(np.einsum('wk,tkc->twc', w, v[m]).reshape(-1, 3)).reshape(m.sum(), -1); o[m] = h.any(1).astype(int) + h.all(1)
    return o
def refine(v, n, test, longest):
    """splits only what crosses. -> triangles that are clear, triangles that touch (short sides)"""
    clear, touch = [], []
    while len(v):
        k = touching(v, test); clear.append((v[k == 0], n[k == 0])); e = np.linalg.norm(v - np.roll(v, -1, 1), axis=2).max(1); done = (k > 0) & ((e <= longest) | (k == 2)); touch.append((v[done], n[done])); go = (k > 0) & ~done; v, n = halve(v[go], n[go]) if go.any() else (v[:0], n[:0])
    j = lambda L: (np.concatenate([x[0] for x in L]), np.concatenate([x[1] for x in L])); return j(clear), j(touch)
def aside(p):
    """places inside a tyre's room move out of it the shortest way: up and round, or to the middle of the car"""
    q = p.copy(); sg = np.where(q[:, 0] < 0, -1., 1.); q[:, 0] *= sg; e = .004
    for turn_ in range(40):
        if turn_ and not tyre(q, .001).any(): break
        for c, turns in WHEEL:
            for a in (np.radians(range(-36, 37, 6)) if turns else (0.,)):
                for z in (0., .02):
                    ax = np.array([np.cos(a), np.sin(a), 0]); d = q - c - [0, 0, z]; u = d @ ax; y = d - u[:, None] * ax; r = np.linalg.norm(y, axis=1); k = (u < .130 + e) & (u > -.150 - e) & (r < TYRE + e)
                    if not k.any(): continue
                    out, inn = TYRE + e - r[k], u[k] + .150 + e; radial = out < inn * (1. if turn_ < 8 else .25); q[k] += np.where(radial[:, None], y[k] / (r[k, None] + 1e-9) * out[:, None], -ax * inn[:, None])
    q[:, 0] *= sg; return q
def room(P, again=5, first=True):
    """nothing in the way of the wheels"""
    far = {}; cut = {}
    for p in P:
        if isinstance(p['bone'], np.ndarray) or not len(p['tris']) or p['tag'] in ('cut', 'liner') or p['kind'] in ('lglass', 'window', 'emit', 'lamp'): continue
        if p['kind'] == 'paint' and not first: continue
        if p['kind'] in ('paint', 'trim') and first:          # the body's arches: only the edges, only for a wheel that stands or turns in place
            v = p['pos'].copy(); ax = np.abs(v[:, 0]); w = np.clip((ax - .60) / .05, 0, 1) * np.clip((.985 - ax) / .03, 0, 1)
            for c, _ in WHEEL: d = v[:, 1:] - c[1:]; r = np.hypot(*d.T); f = np.where(r < TYRE, .354 - r, .004 * np.clip((.40 - r) / .05, 0, 1)) * (r > .325) * w; k = f > 0; v[k, 1:] += d[k] / r[k, None] * f[k, None]
            m = np.linalg.norm(v - p['pos'], axis=1).max(); p['pos'] = v
            if m > .001: far[p['tag'] + ' edge'] = round(float(m) * 1e3)          # millimetres
            if p['kind'] == 'paint' or p['tag'] == 'r8_front_bumper_stock': continue
        q, m = p['pos'][p['tris']], p['nrm'][p['tris']]; near = np.min([np.abs(np.abs(q.reshape(-1, 3)) * [1, 0, 0] + q.reshape(-1, 3) * [0, 1, 1] - c).max(1).reshape(-1, 3).min(1) for c, _ in WHEEL], 0) < 1.; j = np.flatnonzero(near); j = j[touching(q[j], tyre) > 0] if len(j) else j
        if p['tag'] == 'r8_hoodunder': j = j[np.abs(q[j][:, :, 0]).max(1) < .75]          # its posts, not its edge
        if not len(j): continue
        (a, an), (b, bn) = refine(q[j], m[j], tyre, .012 if p['tag'] in CUT else .035); keep = np.ones(len(q), bool); keep[j] = False; n0 = len(p['pos'])
        if p['tag'] in CUT: cut[p['tag']] = cut.get(p['tag'], 0) + round(float(np.linalg.norm(np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=1).sum()) * 5e3); new, nn = a, an
        else:
            g = aside(np.concatenate([a, b]).reshape(-1, 3)).reshape(-1, 3, 3); far[p['tag']] = max(far.get(p['tag'], 0), round(float(np.linalg.norm(g - np.concatenate([a, b]), axis=2).max()) * 1e3)); new, nn = g, np.concatenate([an, bn])
        l = np.linalg.norm(np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0]), axis=1); new, nn = new[l > 1e-8], nn[l > 1e-8]; p['pos'] = np.concatenate([p['pos'], new.reshape(-1, 3)]); p['nrm'] = np.concatenate([p['nrm'], nn.reshape(-1, 3)]); p['tris'] = np.concatenate([p['tris'][keep], n0 + np.arange(3 * len(new)).reshape(-1, 3)])
    if again and any(touching(p['pos'][p['tris']], lambda q: tyre(q, -.002)).any() for p in P if p['tag'] in far and (p['kind'] == 'bay' or p['tag'] == 'r8_hoodunder')): return room(P, again - 1, False)          # a moved corner can swing a long neighbour into the way
    P[:] = [p for p in P if len(p['tris'])]; print('wheels: pushed aside, mm at most:', far); print('        cut away, cm2:', cut)
@numba.njit(parallel=True, cache=False)
def crossed(o, d, a, e1, e2, lo=.05, hi=1.):
    out = np.zeros(len(o), numba.boolean)
    for i in numba.prange(len(o)):
        dx, dy, dz = d[i]
        for j in range(len(a)):
            hx, hy, hz = dy * e2[j, 2] - dz * e2[j, 1], dz * e2[j, 0] - dx * e2[j, 2], dx * e2[j, 1] - dy * e2[j, 0]; det = hx * e1[j, 0] + hy * e1[j, 1] + hz * e1[j, 2]
            if abs(det) < 1e-13: continue
            rx, ry, rz = o[i, 0] - a[j, 0], o[i, 1] - a[j, 1], o[i, 2] - a[j, 2]; u = (rx * hx + ry * hy + rz * hz) / det
            if u < 0 or u > 1: continue
            kx, ky, kz = ry * e1[j, 2] - rz * e1[j, 1], rz * e1[j, 0] - rx * e1[j, 2], rx * e1[j, 1] - ry * e1[j, 0]; v = (dx * kx + dy * ky + dz * kz) / det
            if v < 0 or u + v > 1: continue
            t = (e2[j, 0] * kx + e2[j, 1] * ky + e2[j, 2] * kz) / det
            if lo < t < hi: out[i] = True; break
    return out
def beyond(q, c, T):
    """which places lie behind a skin T (triangles), seen from the wheel: the line from the wheel's axle to the place goes through it"""
    o = np.c_[np.sign(q[:, 0]) * np.clip(np.abs(q[:, 0]), .68, .90), np.full(len(q), c[1]), np.full(len(q), c[2])]; return crossed(o, q - o, T[:, 0].copy(), T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
def behind(P, tags):
    """parts that would come through a liner into the wheel's room end behind it"""
    c = WHEEL[0][0]; T = np.concatenate([p['pos'][p['tris']] for p in P if p['tag'] == 'liner'])
    def out(q):
        o = np.c_[np.sign(q[:, 0]) * np.clip(np.abs(q[:, 0]), .68, .90), np.full(len(q), c[1]), np.full(len(q), c[2])]; a = T[:, 0].copy(), T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; return ~crossed(o, q - o, *a, .05, .985) & crossed(o, q - o, *a, .985, 9.) & (np.hypot(q[:, 1] - c[1], q[:, 2] - c[2]) < .62)
    for p in P:
        if not any(t in p['tag'] for t in tags) or p['kind'] != 'detail': continue
        (a, an), (b, _) = refine(p['pos'][p['tris']], p['nrm'][p['tris']], out, .012)
        if len(b): p.update(pos=a.reshape(-1, 3), nrm=an.reshape(-1, 3), tris=np.arange(3 * len(a)).reshape(-1, 3)); print('   ends behind the liner:', p['tag'])
    P[:] = [p for p in P if len(p['tris'])]
def trim_liner(P):
    """the Comet's liner reaches into the R8's footwell and luggage tub: it ends where it meets them"""
    c = WHEEL[0][0]; skin = np.concatenate([p['pos'][p['tris']] for p in P if not isinstance(p['bone'], np.ndarray) and p['tag'] in ('r8_int.001', 'spyder_cabin', 'r8_hoodunder', 'r8_hood', 'r8_fenderfiller', 'SM_Body_201.mo.001', 'r8_door_L', 'r8_door_R')]); near = (np.abs(skin[:, :, 1] - c[1]).min(1) < .6) & (np.abs(skin[:, :, 0]).max(1) > .35); skin = skin[near]
    for p in P:
        if p['tag'] != 'liner': continue
        n0 = np.linalg.norm(np.cross(*(p['pos'][p['tris']][:, i] - p['pos'][p['tris']][:, 0] for i in (1, 2))), axis=1).sum() / 2; side = np.sign(p['pos'][:, 0].mean()); T = skin[(skin[:, :, 0].mean(1) * side) > .3]; (a, an), _ = refine(p['pos'][p['tris']], p['nrm'][p['tris']], lambda q: beyond(q, c, T) | (np.abs(q[:, 0]) > .89) & (np.abs(q[:, 1] - 1.2) > .24) & (q[:, 2] < -.12), .02); n1 = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1).sum() / 2; p.update(pos=a.reshape(-1, 3), nrm=an.reshape(-1, 3), tris=np.arange(3 * len(a)).reshape(-1, 3)); print('   liner: %.2f of %.2f m2 stay, %d triangles' % (n1, n0, len(a)))
def main():
    D, C = (pickle.load(open(f, 'rb')) for f in sys.argv[1:3]); A, B = (pickle.load(open(f, 'rb')) for f in sys.argv[3:5]); pics = {os.path.splitext(f)[0].lower(): os.path.join(sys.argv[5], f) for f in os.listdir(sys.argv[5])}; nm = [b['name'] for b in Zft(sys.argv[6], 415568).bones]; ix = nm.index; P = D['parts']; n0 = sum(len(p['tris']) for p in P), sum(len(p['tris']) for p in C['parts'])
    # the exact way from BeamNG's places to ours, from shapes that are the same triangle for triangle
    x, y = [], []
    for t in ('r8_hood', 'r8_rear_chassis', 'r8_engine', 'r8_airbox', 'r8_front_shield_R'):
        a = np.concatenate([p['pos'].reshape(-1, 3) for p in A if p['mesh'] == t]); b = np.concatenate([p['pos'][np.unique(p['tris'])] for p in P if p['tag'] == t]); x += [a.min(0), a.max(0)]; y += [np.r_[b.max(0)[:2], b.min(0)[2]], np.r_[b.min(0)[:2], b.max(0)[2]]]
    x, y = np.array(x), np.array(y); f = [np.linalg.lstsq(np.c_[x[:, c], np.ones(len(x))], y[:, c], rcond=None)[0] for c in range(3)]; s, t = np.array([a[0] for a in f]), np.array([a[1] for a in f]); print('BeamNG to ours: scale', s.round(4), 'shift', t.round(4), 'off by at most %.2f mm' % (1e3 * np.abs(x * s + t - y).max()))
    def place(p):
        v = p['pos'].reshape(-1, 3, 3) * s + t; n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); m = p['nrm'].reshape(-1, 3, 3) / s; m = m / (np.linalg.norm(m, axis=2)[..., None] + 1e-12); u = p['uv']
        if (n * m.sum(1)).sum() < 0: v, m = v[:, ::-1], m[:, ::-1]; u = None if u is None else u[:, ::-1]
        return v, m, u
    # the steering wheel was turned onto the Comet's column: the same turn for its signs
    a = np.concatenate([place(p)[0].reshape(-1, 3) for p in A if p['mesh'] == 'r8_steering_wheel' and p['mat'] == 'r8_plastic']); b = next(p for p in P if p['tag'] == 'steering_wheel' and len(p['tris']) == len(a) // 3); b = b['pos'][b['tris']].reshape(-1, 3)
    if np.linalg.norm(a[0] - a[2]) and abs(np.linalg.norm(a[0] - a[1]) - np.linalg.norm(b[0] - b[1])) > 1e-5: a = a.reshape(-1, 3, 3)[:, ::-1].reshape(-1, 3)
    ca, cb = a.mean(0), b.mean(0); U, _, V = np.linalg.svd((a - ca).T @ (b - cb)); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V; print('steering wheel turned back, off by at most %.2f mm' % (1e3 * np.abs((a - ca) @ R + cb - b).max()))
    smooth = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
    def lower(v): f = smooth((.68 - abs(v[:, 0])) / .10) * smooth((v[:, 1] - 1.20) / .12) * smooth((2.02 - v[:, 1]) / .08) * smooth((v[:, 2] + .08) / .15) * (v[:, 2] < .40); return v - np.c_[f * 0, f * 0, f * .03]          # as frunk() in r8_roof.py
    def put(L, kind, surf, bone, v, m, tag): L.append(dict(kind=kind, surf=surf, bone=bone, pos=v.reshape(-1, 3), nrm=m.reshape(-1, 3), tris=np.arange(3 * len(v)).reshape(-1, 3), tag=tag, w=None))
    M = 0; seen = set(); arch = {}
    for p in A:
        m = p['mesh']
        if not any(h in m for h in MACHINE) or 'link' in m or (m, len(p['pos']), round(float(p['pos'].sum()), 3)) in seen: continue
        seen.add((m, len(p['pos']), round(float(p['pos'].sum()), 3))); v, n, _ = place(p); bone = 'engine_mesh' if any(h in m for h in ENGINE) else 'chassis'; put(P, 'detail', '09' if 'scintilla_main' in p['mat'] else '08', ix(bone), v, n, m); M += len(v)
    cz = Zft(sys.argv[9], 415568)
    for g in cz.lod[0]:
        q = Mesh.of(cz, g); d = decode(cz, g)
        for sd in 'lr':
            k = (q.bone[q.tris] == ix('archliner_%sf' % sd)).all(1)
            if k.any(): put(P, 'detail', '09', ix('archliner_%sf' % sd), d['pos'][d['tris'][k]], d['nrm'][d['tris'][k]], 'liner'); M += int(k.sum())
    keep = sys.argv[7] + '.cut'; done = pickle.load(open(keep, 'rb')) if os.path.exists(keep) else {}          # cutting takes half a minute; delete this file after changing it
    print('machinery:', M, 'triangles in', len(seen), 'shapes'); count = {}
    for own, L in ((False, A), (True, B)):
        for p in L:
            m, mat = p['mesh'], p['mat']; name = mat.replace('-material', '')
            cabin = m in ('r8_int', 'r8_int.001', 'r8_int_spyderUV')          # the Spyder's cabin has lost its picture coordinates, the coupe's is the same and has them
            if p['uv'] is None or cabin and not own or own and not cabin and m not in ('r8_enginebay', 'r8_introof'): continue
            own_ = own and not cabin
            flat = name in ('r8_5', 'vehicle_generic_smallspecmap', 'lightglass') or name == 'r8_glass' and m.startswith('r8_door')
            if not flat and name not in PICTURE or 'r8_mirror' in m: continue
            v, n, uv = place(p); front = v[..., 1].mean() > 0
            if m == 'r8_steering_wheel': v = (v - ca) @ R + cb; n = n @ R
            elif cabin: v = lower(v.reshape(-1, 3)).reshape(-1, 3, 3)
            bone = 'steeringwheel' if m == 'r8_steering_wheel' else 'bumper_f' if 'front_bumper' in m else 'bumper_r' if 'rear_bumper' in m else ('doorcard_dside_f' if v[..., 0].mean() < 0 else 'doorcard_pside_f') if m.startswith('r8_door') else 'chassis' if own_ else 'interior'; out = C['parts'] if own_ else P
            if flat: r = dict(red=(v, n)) if name == 'lightglass' else {}; r.update({} if name in ('lightglass', 'r8_glass') else dict(dark=(v, n)))
            elif name == 'r8_stitching': r = stitches(v, uv, n)
            elif (key := (m, name, own, round(float(v.sum()), 3))) in done: r = done[key]
            else: r = done[key] = cut_out(v, uv, n, np.asarray(Image.open(pics[PICTURE[name]]).convert('RGBA')), name, .00025 if 'screw' in name else .0001)
            if name in PLATE: put(out, 'trim' if own_ else 'detail', '09', ix(bone), v + n * .0002, n, 'cut')
            for c, (q, qn) in r.items():
                if not len(q): continue
                kind, surf = SURF[c]
                if own_: kind, surf = 'trim', '1f' if c in ('light', 'red', 'amber') else '09'          # the coupe part has no lamp glass
                put(out, kind, surf, ix(bone), q + qn * (.0004 if name in PLATE else .0002), qn, 'cut'); count[name] = count.get(name, 0) + len(q)
    pickle.dump(done, open(keep, 'wb'))
    # the braces of the rear frames run through the place where the top folds: they end at the wheelhouse
    for p in P:
        if 'rear_subframe' not in p['tag']: continue
        (a, an), _ = refine(p['pos'][p['tris']], p['nrm'][p['tris']], lambda q: (np.abs(q[:, 0]) < .78) & (q[:, 2] > .27) | (np.abs(q[:, 0]) < .80) & (q[:, 1] > -1.24) & (q[:, 2] > .08), .008); p.update(pos=a.reshape(-1, 3), nrm=an.reshape(-1, 3), tris=np.arange(3 * len(a)).reshape(-1, 3))
    room(P); trim_liner(P); behind(P, ('radhose', 'front_subframe', 'radiator')); print('cut out of pictures:', count, sum(count.values())); print('triangles: car %d -> %d, coupe part %d -> %d' % (n0[0], sum(len(p['tris']) for p in P), n0[1], sum(len(p['tris']) for p in C['parts']))); pickle.dump(D, open(sys.argv[7], 'wb')); pickle.dump(C, open(sys.argv[8], 'wb'))
if __name__ == '__main__': main()
