"""The AMG gauge face of the BeamNG mod (amggt_gauges_screen2), drawn as shapes, and the moving parts of a film of the game set into it.

  python mods/amg-gt63/src/amg_face.py <out prefix> [--png]          writes <prefix>.npz (for gt63_parts.py), with --png a picture of it          (from the project folder)

An add-on car can't bring a picture of its own (no car of the game has one in its model, not tried). But the screens' shader shows any spot of a picture the car has: so every shape here is a triangle whose three corners
sit on one spot of the Drafter's screen picture (198ae605b7a6ac2d) with the right colour. Sharp at any distance, no new kind of file.
What moves comes from the film vit_schutzen (the car's record names it: make_addon.py --gauges). Its program: rev needle 0 to 9000 from -120 to 120 degrees, speed in three figures, gear P R N D, fuel and temperature as an arc
that fills from left to right in 16 steps. The live sheet is cut in pieces, each with its place on the film (px of 1024) and its place on the face. The needle's piece is bent to the face's scale: 0 to 8 from -115 to 115 degrees.
Units: the crop of the mod's picture, 1965 x 720, y down.
"""
import sys, numpy as np; from PIL import Image; from scipy.spatial import cKDTree; from scipy.ndimage import maximum_filter, minimum_filter
G = 'mods/amg-gt63/work/gauges/'; W, H = 1965, 720; C = np.array([965., 388.])
own = np.asarray(Image.open(G + 'amggt_gauges_screen2.png').convert('RGB').crop((150, 210, 1460, 690)).resize((W, H), 3)).astype(float)
pic = np.asarray(Image.open(G + '198ae605b7a6ac2d.png').convert('RGB')).astype(float)
flat = (maximum_filter(pic, (3, 3, 1)) - minimum_filter(pic, (3, 3, 1))).max(-1) <= 6; yx = np.argwhere(flat); tree = cKDTree(pic[flat]); worst = {}
def spot(c, what=''):
    """the place on the picture whose colour is nearest"""
    d, i = tree.query(np.minimum(c, 251)); worst[what] = max(worst.get(what, 0), d); return (yx[i][::-1] + .5) / 1024
def ramp(n=64):
    """one row of colours from black to the brightest teal the picture has, each a little brighter than the one before: floor and dome take only these, or single cells come out green or grey"""
    c = pic[flat]; m = c.max(1); tone = np.abs(c / np.maximum(m, 1)[:, None] - (.30, .78, 1)); ok = (tone[:, 0] < .16) & (tone[:, 1] < .10) & (m > 24); out = [np.zeros(3)]; at = [yx[np.argmin(m)]]; top = np.percentile(m[ok], 99.9)
    for v in np.linspace(24, top, n):
        d = np.where(ok, np.abs(m - v) + 40 * tone.sum(1), 1e9); i = np.argmin(d); out.append(c[i]); at.append(yx[i])
    return np.array(out), (np.array(at)[:, ::-1] + .5) / 1024
RAMP, RAMP_AT = ramp()
def teal(v): return RAMP_AT[np.argmin(np.abs(RAMP.max(1) - v * RAMP.max()))]          # v: 0 to 1
V, U, L, T = [], [], [], []; count = 0          # points, places on the picture, layer, triangles
def put(p, c, layer, what=''):
    """a convex shape, points in order"""
    global count; p = np.asarray(p, float); n = len(p); V.append(p); U.append(np.tile(spot(c, what) if len(c) == 3 else c, (n, 1))); L.append(np.full(n, layer)); T.append(count + np.array([[0, i, i + 1] for i in range(1, n - 1)])); count += n
def quads(a, b, c, layer, what=''):
    """a band between two rows of points"""
    for i in range(len(a) - 1): put([a[i], a[i + 1], b[i + 1], b[i]], c, layer, what)
def fill(rings, c, layer, what=''):
    """any outline: cut into flat strips at the height of every point"""
    e = [(p, q) if p[1] < q[1] else (q, p) for r in rings for p, q in zip(r, np.roll(r, -1, 0)) if p[1] != q[1]]; way = [1 if p[1] < q[1] else -1 for r in rings for p, q in zip(r, np.roll(r, -1, 0)) if p[1] != q[1]]
    a = np.array([x[0] for x in e]); b = np.array([x[1] for x in e]); way = np.array(way); y = np.unique(np.round(np.concatenate([a[:, 1], b[:, 1]]), 3)); u = spot(c, what)
    for y0, y1 in zip(y[:-1], y[1:]):
        if y1 - y0 < .02: continue
        m = (y0 + y1) / 2; k = (a[:, 1] < m) & (b[:, 1] > m); at = lambda h: a[k, 0] + (h - a[k, 1]) / (b[k, 1] - a[k, 1]) * (b[k, 0] - a[k, 0]); o = np.argsort(at(m)); l, h = at(y0)[o], at(y1)[o]; s = np.cumsum(way[k][o]); start = None
        for i in range(len(o)):
            if s[i] and start is None: start = i
            elif not s[i]: put([(l[start], y0), (l[i], y0), (h[i], y1), (h[start], y1)], u, layer); start = None
_fonts = {}
def text(t, at, tall, c, layer=4, weight=700, wide=100, slope=.2, what='white'):
    """at: the middle. tall: the height of a capital"""
    from matplotlib.textpath import TextPath; from matplotlib.font_manager import FontProperties; import os, tempfile
    if (weight, wide) not in _fonts:
        from fontTools.ttLib import TTFont; from fontTools.varLib.instancer import instantiateVariableFont
        f = instantiateVariableFont(TTFont('C:/Windows/Fonts/bahnschrift.ttf'), dict(wght=weight, wdth=wide)); n = os.path.join(tempfile.mkdtemp(), 'f.ttf'); f.save(n); _fonts[weight, wide] = FontProperties(fname=n)
    f = _fonts[weight, wide]; cap = np.ptp(TextPath((0, 0), 'H', 100, prop=f).vertices[:-1, 1]); p = [q[:-1] for q in TextPath((0, 0), t, 100 * tall / cap, prop=f).to_polygons(closed_only=True)]
    p = [np.c_[q[:, 0] + slope * q[:, 1], -q[:, 1]] for q in p]; a = np.concatenate(p); mid = np.array([(a[:, 0].min() + a[:, 0].max()) / 2, -tall / 2]); fill([q - mid + at for q in p], c, layer, what)
def ray(deg, r): a = np.radians(deg); return C + np.stack([np.sin(a) * r, -np.cos(a) * r], -1)
def arc(a0, a1, r0, r1, c, layer, what='', step=2.): d = np.linspace(a0, a1, max(2, int(abs(a1 - a0) / step) + 1)); quads(ray(d, np.full(len(d), r0)), ray(d, np.full(len(d), r1)), c, layer, what)
def line(p, wide, c, layer, what='lines'):
    p = np.array(p, float)
    for a, b in zip(p[:-1], p[1:]): n = np.array([a[1] - b[1], b[0] - a[0]]); n = n / np.linalg.norm(n) * wide / 2; put([a - n, b - n, b + n, a + n], c, layer, what)
rev = lambda k: -115 + 28.75 * k          # thousands -> degrees on this face
WHITE, RED, TEAL, GREY, BLACK = (226, 226, 235), (206, 0, 0), (66, 125, 130), (110, 118, 118), (0, 0, 0)
def face():
    put([(0, 0), (W, 0), (W, H), (0, H)], BLACK, 0)
    floor()
    d = np.linspace(-58, 58, 60); bottom = 668; rim = ray(np.linspace(-148.1, 148.1, 120), np.full(120, 330.)); fill([np.r_[rim, [[rim[-1][0], bottom], [rim[0][0], bottom]]]], BLACK, 2)          # the dial stands before the floor
    for s in (-1, 1): arc(s * 100, s * 148, 327, 331, (24, 52, 84), 3, 'rim')
    line([(rim[-1][0], bottom), (rim[0][0], bottom)], 4, (24, 52, 84), 3)
    dome()
    r = 221; e = 129; round_ = ray(np.linspace(-e, e, 110), np.full(110, r)); ring = np.r_[round_, [[1104, 551], [1090, 562], [1072, 567], [858, 567], [840, 562], [826, 551]]]; inner = C + (ring - C) * (1 - 5.5 / r); quads(np.r_[ring, ring[:1]], np.r_[inner, inner[:1]], RED, 4, 'red')
    for k in np.arange(0, 8.01, .5): a = rev(k); w = .55 if k % 1 == 0 else .4; put([*ray(np.array([a - w, a + w]), np.array([334, 334])), *ray(np.array([a + w * .8, a - w * .8]), np.array([316, 316]))], WHITE, 4, 'white')
    for k in range(9): text(str(k), ray(rev(k), np.array(279.)), 37, RED if k == 8 else WHITE, weight=600, wide=100, what='red' if k == 8 else 'white')
    arc(rev(7), rev(8), 304, 312, RED, 3, 'red')
    for i, x in enumerate((90, 60, 34, 16)): arc(rev(7), rev(8), 304 - 4 * i, 300 - 4 * i, (x, 0, 0), 3, 'red glow')
    for a in np.arange(-112.5, 113, 2.5): big = abs(a % 15) < .1; w = .5 if big else .32; put([*ray(np.array([a - w, a + w]), np.array([199, 199])), *ray(np.array([a + w, a - w]), np.array([182, 182] if big else [190, 190]))], TEAL, 4, 'teal')
    text('mph', (965, 240), 21, WHITE, wide=75); text('gear', (965, 547), 21, WHITE, wide=75); logo()
    for s, name, x0 in ((0, 'FUEL', 52), (1, 'WATER', 1426)):
        text(name, (x0 + 222, 227), 28, WHITE, wide=75); text('min', (x0 + 24, 236), 18, (200, 200, 205), weight=400, wide=87); text('max', (x0 + 416, 236), 18, (200, 200, 205), weight=400, wide=87)
        line([(x0, 253), (x0 + 442, 253)], 2.6, GREY, 3); line([(x0, 282), (x0 + 442, 282)], 2.6, (60, 66, 66), 3)
        for i in range(9): x = x0 + 442 * i / 8; line([(x, 253), (x, 282 if i in (0, 8) else 261)], 2.6, GREY, 3)
    m = lambda p: [(2 * 965 - x, y) for x, y in p]
    for p in ([(215, 91), (580, 91), (648, 138)], [(185, 592), (575, 590), (650, 552)]): line(p, 2.6, (62, 80, 80), 3); line(m(p), 2.6, (62, 80, 80), 3)
def floor(cx=11, cy=8):
    """the lit floor on both sides, as it is in the picture, in cells"""
    for y in np.arange(484, 676, cy):
        for x in np.arange(150, 1784, cx):
            q = np.array([[x, y], [x + cx, y], [x + cx, y + cy], [x, y + cy]]); c = own[int(y):int(y + cy), int(x):int(x + cx)].mean((0, 1))
            if c.max() < 9 or np.linalg.norm(q - C, axis=1).max() < 329: continue
            put(q, teal(min(1, c.max() / 175)), 1)
def dome(n=42, m=30):
    r = 217
    for i in range(m):
        for j in range(n):
            low = lambda u: 391 + 9 * (1 - u * u); q = []
            for a, b in ((j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1)): u = 2 * a / n - 1; u = np.sin(u * np.pi / 2) * .995; top = C[1] - r * np.sqrt(1 - u * u); q.append((C[0] + r * u, top + (low(u) - top) * b / m))
            p = np.mean(q, 0); d = (p - (965, 335)) / (190, 150); put(q, teal(.10 + .90 * np.exp(-1.3 * (d @ d))), 3)
def logo():
    """AMG, out of the mod's picture: runs of light points, line by line"""
    a = np.asarray(Image.open(G + 'amggt_gauges_screen2.png').convert('L')).astype(float)[615:640, 720:872]; k = 6; a = np.asarray(Image.fromarray(a.astype('u1')).resize((a.shape[1] * k, a.shape[0] * k), 3)).astype(float); on = a > 120; s = 1.5 / k; u = spot(WHITE); ys = np.flatnonzero(on.any(1)); step = 2
    x0, y0 = np.array([720 - 150, 615 - 210]) * 1.5
    for y in range(ys[0], ys[-1] + 1, step):
        d = np.diff(np.r_[0, on[y].astype(int), 0]); 
        for l, r in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            if r - l > 3: put([(x0 + l * s, y0 + y * s), (x0 + r * s, y0 + y * s), (x0 + r * s, y0 + (y + step) * s), (x0 + l * s, y0 + (y + step) * s)], u, 4)
# ---- the pieces of the film: (place on the face, place on the film), each a grid of points
def box(x, y, w, h, fx, fy, fw, fh, n=1): u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1)); return np.stack([x + u * w, y + v * h], -1), np.stack([fx + u * fw, fy + v * fh], -1)
def around(x, y, size, fx, fy, fs=32): return box(x - size / 2, y - size / 2, size, size, fx, fy, fs, fs)
def needle(n=120, rings=6):
    f = np.radians(np.linspace(-126, 123, n + 1)); d = np.radians(-115 + (np.degrees(f) + 120) * 28.75 / (240 / 9)); t = np.linspace(0, 1, rings + 1)[:, None]; rf = 98 + (168 - 98) * t; rd = 229 + (324 - 229) * t
    return np.stack([C[0] + np.sin(d) * rd, C[1] - np.cos(d) * rd], -1), np.stack([805.9 + np.sin(f) * rf, 188.5 - np.cos(f) * rf], -1)
def bar(x0, fx, fy, n=40):
    """the film's arc, straightened: where it runs is measured on its picture"""
    a = np.asarray(Image.open(G + 'vit_schutzen_i27.png').convert('RGBA'))[..., 3].astype(float); sx, sy = 165 / a.shape[1], 91 / a.shape[0]; k = np.flatnonzero(a.max(0) > 100); xs = np.linspace(k[0] + 1, k[-1] - 1, n + 1); mid = np.array([(a[:, i] * (np.arange(len(a)) + .5)).sum() / a[:, i].sum() for i in k]); p = np.polyfit(k, mid, 2); y = np.polyval(p, xs); slope = np.polyval(np.polyder(p), xs) * sy / sx
    c = np.stack([(xs + .5) * sx + fx, y * sy + fy], -1); nrm = np.stack([-slope, np.ones(n + 1)], -1); nrm /= np.linalg.norm(nrm, axis=1)[:, None]; half = 2.3; X = np.linspace(x0 + 4, x0 + 438, n + 1); return np.stack([np.stack([X, np.full(n + 1, v)], -1) for v in (256.5, 279)]), np.stack([c - nrm * half, c + nrm * half])
def pieces():
    return dict(needle=needle(), speed=box(965 - 148, 266, 254, 126, 426, 133, 169.5, 84, 4), gear=box(965 - 37, 420, 74, 99, 477.2, 261.3, 70, 94, 2), fuel=bar(52, 721, 246), water=bar(1426, 134.5, 246), left=around(612, 190, 54, 63.15, 312.65), right=around(1318, 190, 54, 932, 312.65),
                dipped=around(170, 368, 58, 354.05, 340.35), full=around(262, 368, 58, 638.65, 340.35), brake=around(1756, 368, 58, 952, 17.35))
def main():
    face(); v = np.concatenate(V); u = np.concatenate(U); l = np.concatenate(L); t = np.concatenate(T); lv, lu, lt = [], [], []; n = 0
    for name, (p, f) in pieces().items():
        h, w = p.shape[:2]; i = (np.arange(h - 1)[:, None] * w + np.arange(w - 1)).ravel(); lt.append(n + np.r_[np.c_[i, i + 1, i + w + 1], np.c_[i, i + w + 1, i + w]]); lv.append(p.reshape(-1, 2)); lu.append(f.reshape(-1, 2) / 1024); n += h * w
    live = [np.concatenate(x) for x in (lv, lu, lt)]; assert live[1].min() >= 0 and live[1].max() <= 1 and u.min() > 0 and u.max() < 1
    np.savez_compressed(sys.argv[1] + '.npz', pos=v, uv=u, layer=l, tris=t, live_pos=live[0], live_uv=live[1], live_tris=live[2]); print('face: %d points, %d triangles; live: %d points, %d triangles; brightest teal %s, furthest colours:' % (len(v), len(t), len(live[0]), len(live[2]), RAMP[-1].astype(int).tolist()), {k: round(float(x)) for k, x in worst.items() if k})
if __name__ == '__main__': main()
