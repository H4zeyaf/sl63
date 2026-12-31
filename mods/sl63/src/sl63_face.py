"""The SL63's two screens out of the BeamNG mod's own pictures, traced into coloured shapes, with the game's live needle, speed, gear and bars set into them.

  python mods/sl63/src/sl63_face.py <out .npz> [--png <prefix>]          (from the project folder; not -I with an own site-packages, it needs contourpy)

An add-on car can't bring a picture (see mods/amg-gt63/src/amg_face.py). So every shape's corners sit on one spot of a picture the car has, here the Zion's second screen sheet e1bde819a33b697b (material 13), with the
right colour; the blue glow slides along that sheet's own way from black to blue, so it has no steps.
Pictures (textures/main/interior): gauges/SL63_gauges_screen1.jpg on the gauges, gps/SL63_GPS_overlay.jpg in the middle, both where the mod's own places on the picture put them. BeamNG draws its map in the empty middle of
that one; there the mod's second gauge picture stands instead (SL63_gauges_screen2.png, the round AMG dial), under the page's name "Engine".
Live: film vit_schutzen (make_addon.py --gauges), cut in pieces as on the GT63. The straight rev scale: the film's round one, unrolled, so that its needle runs along the line.
Places in points of the picture, y down; the mod's u, v = x / W, 1 - y / H.
"""
import sys, numpy as np; from PIL import Image; from contourpy import contour_generator, FillType, LineType; from scipy.spatial import cKDTree; from scipy.ndimage import maximum_filter, minimum_filter, gaussian_filter, binary_dilation, label
T_ = 'mods/sl63/source/mod/vehicles/SL63/textures/main/interior/'; SHEET = 'mods/sl63/work/screens/e1bde819a33b697b.png'
pic = np.asarray(Image.open(SHEET).convert('RGB')).astype(float); PH, PW = pic.shape[:2]
even = lambda n: (maximum_filter(pic, (n, n, 1)) - minimum_filter(pic, (n, n, 1))).max(-1); tint = np.ptp(pic, -1)
flat = (even(5) <= 10) | (even(3) <= 20) & ((tint > 150) & (pic[..., 0] > 200) | (pic.min(-1) > 235)); yx = np.argwhere(flat); far = {}          # red, orange and pure white are small there
apart = lambda c: np.c_[c.max(-1), 2.2 * (c - c.max(-1, keepdims=True))]; tree = cKDTree(apart(pic[flat]))          # the tone counts more than the brightness, or white turns lilac
def spot(c, what=''):
    c = np.minimum(np.asarray(c, float), 250); m = c.max(); c = np.full(3, m) if np.ptp(c) < .28 * m else c; d, i = tree.query(apart(c[None])[0]); far[what] = max(far.get(what, 0), float(d)); return (yx[i][::-1] + .5) / (PW, PH)
RX, R0, R1 = 10, 461, 511; ramp = np.maximum.accumulate(gaussian_filter(pic[R0:R1 + 1, RX - 3:RX + 4, 2].mean(1), 1.))
def blue(v):
    """0 to 255 of the picture's blue -> the place on the ramp"""
    b = np.clip(np.asarray(v, float) * .80, 0, ramp[-1]); y = np.interp(b, ramp, np.arange(R0, R1 + 1)); return np.stack([np.full(np.shape(b), (RX + .5) / PW), (y + .5) / PH], -1)
FINE = dict(least=16, tol=9., thin=1., small=1.)          # from near. COARSE: the middle model, some metres away
COARSE = dict(least=48, tol=22., thin=3., small=7.); Q = dict(FINE)
class Sheet:
    def __init__(s): s.v, s.u, s.l, s.t, s.n = [], [], [], [], 0
    def put(s, p, t, u, layer): p = np.asarray(p, float); s.v.append(p); s.u.append(np.broadcast_to(u, (len(p), 2)).copy()); s.l.append(np.full(len(p), layer)); s.t.append(np.asarray(t) + s.n); s.n += len(p)
    def done(s): return tuple(np.concatenate(x) for x in (s.v, s.u, s.l, s.t))
def thin(p, tol):
    """a closed outline with fewer points (Douglas and Peucker)"""
    p = p[:-1] if np.allclose(p[0], p[-1]) else p
    if len(p) < 5: return p
    a = 0; b = int(np.argmax(((p - p[0]) ** 2).sum(1))); keep = {a, b}; todo = [(a, b), (b, len(p))]; q = np.r_[p, p[:1]]
    while todo:
        i, j = todo.pop()
        if j - i < 2: continue
        d = q[j] - q[i]; l = np.hypot(*d) + 1e-12; h = np.abs((q[i + 1:j, 0] - q[i, 0]) * d[1] - (q[i + 1:j, 1] - q[i, 1]) * d[0]) / l; k = int(h.argmax())
        if h[k] > tol: k += i + 1; keep.add(k); todo += [(i, k), (k, j)]
    return p[sorted(keep)]
cross = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
area = lambda p: .5 * float((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum())
def ears(rings):
    """outline and holes -> points, triangles (ear clipping; each hole is tied in by a cut to the nearest visible corner)"""
    out = rings[0] if area(rings[0]) > 0 else rings[0][::-1]; P = [tuple(x) for x in out]
    for h in sorted(rings[1:], key=lambda r: -r[:, 0].max()):
        h = h if area(h) < 0 else h[::-1]; i = int(h[:, 0].argmax()); m = h[i]; Q = np.array(P); order = np.argsort(((Q - m) ** 2).sum(1)); A, B = Q, np.roll(Q, -1, 0)
        for j in order[:200]:
            q = Q[j]; d1 = (B[:, 0] - A[:, 0]) * (m[1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (m[0] - A[:, 0]); d2 = (B[:, 0] - A[:, 0]) * (q[1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (q[0] - A[:, 0]); d3 = (q[0] - m[0]) * (A[:, 1] - m[1]) - (q[1] - m[1]) * (A[:, 0] - m[0]); d4 = (q[0] - m[0]) * (B[:, 1] - m[1]) - (q[1] - m[1]) * (B[:, 0] - m[0])
            if not ((d1 * d2 < -1e-9) & (d3 * d4 < -1e-9)).any(): break
        P = P[:j + 1] + [tuple(x) for x in np.r_[h[i:], h[:i + 1]]] + P[j:]
    p = np.array(P); idx = list(range(len(p))); T = []; stuck = 0; k = 0
    while len(idx) > 3 and stuck < len(idx):
        a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]; s = cross(p[a], p[b], p[c]); ok = s > 1e-9
        if ok:
            o = p[[i for i in idx if i not in (a, b, c)]]; same = (np.abs(o - p[a]).sum(1) < 1e-9) | (np.abs(o - p[b]).sum(1) < 1e-9) | (np.abs(o - p[c]).sum(1) < 1e-9); f = lambda x, y: (y[0] - x[0]) * (o[:, 1] - x[1]) - (y[1] - x[1]) * (o[:, 0] - x[0]); ok = not ((f(p[a], p[b]) >= 0) & (f(p[b], p[c]) >= 0) & (f(p[c], p[a]) >= 0) & ~same).any()
        if ok or abs(s) <= 1e-9:
            if ok: T.append((a, b, c))
            idx.pop(k); stuck = 0; k = k % len(idx)
        else: k = (k + 1) % len(idx); stuck += 1
    if len(idx) == 3: T.append(tuple(idx))
    return p, np.array(T, int).reshape(-1, 3)
def shapes(S, field, level, colour, layer, tol=.45, least=10., what=''):
    """every area of the field above the level, in its own mean colour"""
    tol *= Q['thin']; least *= Q['small']; f = np.pad(field, 1); P, O = contour_generator(z=f, fill_type=FillType.OuterOffset).filled(level, 1e9); n = 0
    for p, o in zip(P, O):
        r = [thin(p[a:b] - 1, tol) for a, b in zip(o, o[1:])]; r = [x for x in r if len(x) > 2]
        if not r or abs(area(r[0])) < least: continue
        r = r[:1] + [x for x in r[1:] if abs(area(x)) > 3]; x0, y0 = np.floor(r[0].min(0)).astype(int).clip(0); x1, y1 = np.ceil(r[0].max(0)).astype(int) + 1; w = np.clip(field[y0:y1, x0:x1] - level, 0, None); c = (colour[y0:y1, x0:x1] * w[..., None]).sum((0, 1)) / max(w.sum(), 1e-9); q, t = ears(r)
        if len(t): S.put(q, t, spot(c, what), layer); n += len(t)
    return n
def glow(S, v, box, layer=1, root=64, least=8, tol=7.):
    """the soft light: squares, smaller where it changes, each corner with its own brightness"""
    x0, y0, x1, y1 = box; H, W = v.shape; at = lambda x, y: v[np.clip(np.asarray(y).astype(int), 0, H - 1), np.clip(np.asarray(x).astype(int), 0, W - 1)]; Q = []; todo = [(x, y, root) for y in range(y0, y1, root) for x in range(x0, x1, root)]
    while todo:
        x, y, s = todo.pop(); X, Y = min(x + s, x1), min(y + s, y1); c = v[y:Y, x:X]
        if not c.size or c.max() < 13: continue
        g = np.linspace(0, 1, 5); a, b = np.meshgrid(g, g); k = at(np.array([x, X, X, x]), np.array([y, y, Y, Y])); flat_ = k[0] * (1 - a) * (1 - b) + k[1] * a * (1 - b) + k[2] * a * b + k[3] * (1 - a) * b
        if s > least and (np.abs(flat_ - at(x + a * (X - x - 1), y + b * (Y - y - 1))).max() > tol or abs(c.mean() - k.mean()) > tol * 1.5): h = s // 2; todo += [(i, j, h) for i in (x, x + h) for j in (y, y + h) if i < x1 and j < y1]
        else: Q.append((x, y, X, Y, *k))
    for x, y, X, Y, a, b, c, d in Q: S.put([(x, y), (X, y), (X, Y), (x, Y)], [(0, 1, 2), (0, 2, 3)], blue([a, b, c, d]), layer)
    return 2 * len(Q)
def trace(S, im, box, base=0, dark=38., tol=.45, move=None, least=8, deep=True):
    """im: the picture (float), box: the part that is drawn. move: (scale, shift) to put it elsewhere on the pane"""
    x0, y0, x1, y1 = box; first = len(S.v); a = im.copy(); out = np.ones(a.shape[:2], bool); out[y0:y1, x0:x1] = False; a[out] = 0; white, red = a.min(2), a[..., 0] - a[..., 1:].max(2); n = {}
    sharp = (white > 60) | (red > 45); n['white'] = shapes(S, white, 105., a, base + 4, tol, what='white'); n['red'] = shapes(S, np.where(white > 105, 0, red), 62., a * ((1, .3, .5) if deep else (1, 1, 1)), base + 3, tol, what='red')
    near = binary_dilation(white > 90, iterations=5); L, k = label(white > dark); big = np.unique(L[near]); dim = np.where(np.isin(L, big) | near, 0, white); n['dim'] = shapes(S, dim, dark, a * 1.15, base + 4, tol * 1.4, 14., what='dim')
    b = a[..., 2] * 1.; hole = binary_dilation(sharp | (dim > dark), iterations=3); w = (~hole).astype(float); s = gaussian_filter(b * w, 6) / np.maximum(gaussian_filter(w, 6), 1e-3); b = np.where(hole, s, b); b = np.where(b - np.maximum(a[..., 0], 0) * .5 > 5, b, 0); n['glow'] = glow(S, gaussian_filter(b, 1.2), box, base + 1, least=max(least, Q['least']), tol=Q['tol'])
    if move: k, d = move; S.v[first:] = [p * k + d for p in S.v[first:]]
    return n
def box(x, y, w, h, fx, fy, fw, fh, n=1): u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1)); return np.stack([x + u * w, y + v * h], -1), np.stack([fx + u * fw, fy + v * fh], -1)
def around(x, y, size, fx, fy, fs=32): return box(x - size / 2, y - size / 2, size, size, fx, fy, fs, fs)
def arc(x0, x1, y, half, fx, fy, n=40):
    """the film's arc (fuel, temperature: 16 steps), straightened; where it runs is measured on its picture, as on the GT63"""
    a = np.asarray(Image.open('mods/sl63/work/screens/vit_schutzen_i27.png').convert('RGBA'))[..., 3].astype(float); sx, sy = 165 / a.shape[1], 91 / a.shape[0]; k = np.flatnonzero(a.max(0) > 100); xs = np.linspace(k[0] + 1, k[-1] - 1, n + 1); mid = np.array([(a[:, i] * (np.arange(len(a)) + .5)).sum() / a[:, i].sum() for i in k]); p = np.polyfit(k, mid, 2); m = np.polyval(p, xs); slope = np.polyval(np.polyder(p), xs) * sy / sx
    c = np.stack([(xs + .5) * sx + fx, m * sy + fy], -1); nrm = np.stack([-slope, np.ones(n + 1)], -1); nrm /= np.linalg.norm(nrm, axis=1)[:, None]; X = np.linspace(x0, x1, n + 1); return np.stack([np.stack([X, np.full(n + 1, y - half)], -1), np.stack([X, np.full(n + 1, y + half)], -1)]), np.stack([c - nrm * 2.3, c + nrm * 2.3])
def needle(C, r0, r1, deg, n=120, rings=6):
    """the film's needle on a round scale: deg(thousands) -> degrees of ours"""
    k = np.linspace(-.2, 8.4, n + 1); f = np.radians(-120 + k * 240 / 9); d = np.radians(deg(k)); t = np.linspace(0, 1, rings + 1)[:, None]; rf = 98 + 70 * t; rd = r0 + (r1 - r0) * t; return np.stack([C[0] + np.sin(d) * rd, C[1] - np.cos(d) * rd], -1), np.stack([805.9 + np.sin(f) * rf, 188.5 - np.cos(f) * rf], -1)
def unrolled(K, X, Y, tall, n=120, rings=4):
    """the film's rev scale laid along a line: thousands K are at X, Y"""
    k = np.linspace(-.15, 8.15, n + 1); f = np.radians(-120 + k * 240 / 9); ex = np.interp(k, K, X) + np.where(k < 0, k, np.where(k > 8, k - 8, 0)) * (X[-1] - X[0]) / 8; ey = np.interp(k, K, Y); t = np.linspace(0, 1, rings + 1)[:, None]; r = 168 - 70 * t; return np.stack([np.broadcast_to(ex, (rings + 1, n + 1)), ey + (t - .5) * tall], -1), np.stack([805.9 + np.sin(f) * r, 188.5 - np.cos(f) * r], -1)
def live(pieces):
    v, u, t, n = [], [], [], 0
    for p, f in pieces:
        h, w = p.shape[:2]; i = (np.arange(h - 1)[:, None] * w + np.arange(w - 1)).ravel(); t.append(n + np.r_[np.c_[i, i + 1, i + w + 1], np.c_[i, i + w + 1, i + w]]); v.append(p.reshape(-1, 2)); u.append(f.reshape(-1, 2) / 1024); n += h * w
    return np.concatenate(v), np.concatenate(u), np.concatenate(t)
def words(S, t, at, tall, c, layer, slope=.2):
    from matplotlib.textpath import TextPath; from matplotlib.font_manager import FontProperties
    f = FontProperties(family='DejaVu Sans', weight='bold'); cap = np.ptp(TextPath((0, 0), 'H', 100, prop=f).vertices[:-1, 1]); p = [q[:-1] for q in TextPath((0, 0), t, 100 * tall / cap, prop=f).to_polygons(closed_only=True)]; p = [np.c_[q[:, 0] + slope * q[:, 1], -q[:, 1]] for q in p]; a = np.concatenate(p); mid = np.array([(a[:, 0].min() + a[:, 0].max()) / 2, -tall / 2]); p = [thin(q - mid + at, .4) for q in p]
    big = [q for q in p if area(q) * area(p[0]) > 0]; hole = [q for q in p if area(q) * area(p[0]) < 0]
    for q in big: h = [x for x in hole if q[:, 0].min() < x[:, 0].mean() < q[:, 0].max()]; S.put(*ears([q] + h), spot(c, 'words'), layer)
def gauges():
    W, H = 2696, 1326; im = np.asarray(Image.open(T_ + 'gauges/SL63_gauges_screen1.jpg').convert('RGB').resize((W, H), 1)).astype(float); view = (int(.0794 * W) + 1, int((1 - .9041) * H) + 1, int(.9536 * W), int((1 - .0911) * H)); S = Sheet()
    for x0, y0, x1, y1 in ((1345, 470, 1455, 520), (600, 1062, 1000, 1088), (1850, 1058, 2215, 1086)): im[y0:y1, x0:x1] = im[[y0 - 6]][:, x0:x1] * .35          # 'km/h' (the film shows what the game is set to) and the two bars, which are live now
    S.put([(view[0], view[1]), (view[2], view[1]), (view[2], view[3]), (view[0], view[3])], [(0, 1, 2), (0, 2, 3)], spot((0, 0, 0)), 0); n = trace(S, im, view)
    for a, b, y in ((612, 984, 1075), (1857, 2199, 1071)):          # the bars' frames: four fields, slanted as they were
        for i in range(4):
            l, r = a + (b - a) * i / 4 + 3, a + (b - a) * (i + 1) / 4 - 3; q = np.array([(l + 8, y - 10), (r + 8, y - 10), (r - 4, y + 10), (l - 4, y + 10)]); m = q.mean(0); inn = m + (q - m) * [1 - 3.4 / (r - l), .80]; S.put(np.r_[q, inn], [(j, (j + 1) % 4, 4 + (j + 1) % 4) for j in range(4)] + [(j, 4 + (j + 1) % 4, 4 + j) for j in range(4)], spot((95, 150, 190)), 3)
    K = (0, 1, 2, 3, 4, 5, 6, 7, 8); left = unrolled(K, (1125, 1030, 952, 890, 822, 745, 685, 623, 560), (772, 776, 781, 785, 790, 796, 800, 803, 807), 34); right = unrolled(K, (1700, 1790, 1860, 1918, 1982, 2053, 2110, 2163, 2226), (780, 787, 792, 797, 802, 808, 812, 816, 820), 34)
    L = live([left, right, box(1400 - 121, 372, 242, 120, 426, 133, 169.5, 84, 4), box(1400 - 41, 590, 82, 110, 477.2, 261.3, 70, 94, 2), arc(614, 984, 1075, 7.5, 721, 246), arc(1859, 2199, 1071, 7.5, 134.5, 246), around(766, 285, 80, 63.15, 312.65), around(1992, 285, 80, 932, 312.65), around(440, 940, 66, 638.65, 340.35), around(490, 1130, 66, 354.05, 340.35), around(1130, 1140, 66, 952, 17.35)])
    return S.done(), L, (W, H), n
def middle():
    k = 2; im = Image.open(T_ + 'gps/SL63_GPS_overlay.jpg').convert('RGB'); W, H = im.width * k, im.height * k; im = np.asarray(im.resize((W, H), 3)).astype(float); view = (int(.1415 * W) + 1, int((1 - .8628) * H) + 1, int(.8832 * W), int((1 - .0330) * H)); S = Sheet(); S.put([(view[0], view[1]), (view[2], view[1]), (view[2], view[3]), (view[0], view[3])], [(0, 1, 2), (0, 2, 3)], spot((0, 0, 0)), 0)
    im[590:1700, :] *= (im[590:1700, :].max(2, keepdims=True) > 60)          # the empty page: no noise
    n = trace(S, im, view, dark=60., deep=False); g = np.asarray(Image.open(T_ + 'gauges/SL63_gauges_screen2.png').convert('RGB')).astype(float); b = (165, 225, 1430, 690); f = np.asarray(Image.fromarray(g.astype('u1')).resize((g.shape[1] * 2, g.shape[0] * 2), 3)).astype(float); b = tuple(2 * x for x in b)
    c = f.copy(); teal = (c[..., 2] > c[..., 0] * 1.3) & (c[..., 1] > c[..., 0] * 1.2); c[..., 2] = np.where(teal, np.minimum(c.max(2) * 1.35, 255), c[..., 2]); c[..., :2] = np.where(teal[..., None], c[..., :2] * .55, c[..., :2]); c[2 * 362:2 * 384, 2 * 765:2 * 820] = c[2 * 360, 2 * 765:2 * 820] * .5 + c[2 * 386, 2 * 765:2 * 820] * .5          # its teal in the screens' blue; 'km/h' again
    for x0, x1, y0, y1 in ((180, 486, 372, 402), (1096, 1402, 370, 398), (236, 426, 442, 524), (440, 492, 440, 524), (178, 232, 440, 524), (1180, 1402, 425, 470)): c[2 * y0:2 * y1, 2 * x0:2 * x1] = 0          # bars that are live now, and readings that never change: oil, gearbox, lap time
    s = (view[2] - view[0]) * .93 / (b[2] - b[0]); d = np.array([(view[0] + view[2]) / 2 - s * (b[0] + b[2]) / 2, 1130 - s * (b[1] + b[3]) / 2]); n2 = trace(S, c, b, 5, tol=.7, move=(s, d), least=16); P = lambda x, y: np.array([2 * x, 2 * y]) * s + d
    # live, in the places of the GT63's face, which is the same picture: 965, 388 there is the dial's middle here
    q = 2 * s / 1.5; at = lambda x, y: P(150 + x / 1.5, 210 + y / 1.5 - .0); C = at(965., 388.); Bx = lambda x, y, w, h, *f: box(*at(x, y), w * q, h * q, *f); bars = []
    for x0, y in ((52, 267.5), (1426, 267.5)):
        a, e = at(x0, y), at(x0 + 442, y); bars.append((a[0], e[0], a[1]))
        for i in range(9): x = a[0] + (e[0] - a[0]) * i / 8; S.put([(x - 1, a[1] - 9 * q * 1.5), (x + 1, a[1] - 9 * q * 1.5), (x + 1, a[1] + 9 * q * 1.5), (x - 1, a[1] + 9 * q * 1.5)], [(0, 1, 2), (0, 2, 3)], spot((110, 118, 118)), 8)
    L = live([needle(C, 229 * q, 324 * q, lambda k: -115 + 28.75 * k), Bx(965 - 127, 270, 254, 126, 426, 133, 169.5, 84, 4), Bx(965 - 37, 420, 74, 99, 477.2, 261.3, 70, 94, 2), arc(*bars[0], 9 * q, 721, 246), arc(*bars[1], 9 * q, 134.5, 246)])
    return S.done(), L, (W, H), {**n, 'dial': n2}
def draw(P, L, size, out, box_):
    x0, y0, x1, y1 = box_; from PIL import ImageDraw; v, u, l, t = P; I = Image.new('RGB', (x1 - x0, y1 - y0)); d = ImageDraw.Draw(I)
    for k in np.argsort(l[t[:, 0]], kind='stable'): a = t[k]; c = u[a].mean(0); col = pic[min(PH - 1, int(c[1] * PH)), min(PW - 1, int(c[0] * PW))]; d.polygon([tuple(q - (x0, y0)) for q in v[a]], fill=tuple(int(x) for x in col))
    for a in L[2]: d.line([tuple(q - (x0, y0)) for q in L[0][a][[0, 1, 2, 0]]], fill=(255, 220, 0))
    I.save(out)
def main():
    o = {}
    for name, f, crop, how in (('gauges', gauges, (214, 127, 2571, 1206), FINE), ('middle', middle, (345, 348, 2151, 2450), FINE), ('gauges_far', gauges, (214, 127, 2571, 1206), COARSE), ('middle_far', middle, (345, 348, 2151, 2450), COARSE)):
        Q.update(how); P, L, size, n = f(); o.update({f'{name}_{k}': x for k, x in zip(('pos', 'uv', 'layer', 'tris', 'live_pos', 'live_uv', 'live_tris', 'size'), (*P, *L, np.array(size)))}); print(name, len(P[3]), 'triangles', n, '| live', len(L[2])); assert P[1].min() > 0 and P[1].max() < 1 and L[1].min() >= 0 and L[1].max() <= 1
        if '--png' in sys.argv: draw(P, L, size, sys.argv[sys.argv.index('--png') + 1] + name + '.png', crop)
    np.savez_compressed(sys.argv[1], **o); print('furthest colours', {k: round(x) for k, x in far.items() if k})
if __name__ == '__main__': main()
