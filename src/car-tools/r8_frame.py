"""New crash structure behind both bumpers of the R8: beams, radiators, panels, silencer. Run after r8_details.py and before r8_inside.py.

  python -I r8_frame.py <parts.pkl> <r8 _hi.zft> <out parts>

The mod's own frame is a box beam and flat black sheets. Here the parts are modelled anew, in the surfaces the game's cars use, and
their faces lie on the detail sheet the game's cars share (normal picture fd20991ad6795c9f): fins, pressed panels, bolts, ribs.
Parts of kind 'frame' carry their own 'uv' (set 28), measured on that sheet from its upper left corner.
Left and right are the same: everything is built for x > 0 and mirrored.
"""
import os, pickle, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from zft_write import Zft; from r8_details import refine
# places on the sheet: left, top, right, bottom
PLAIN = (.003, .996, .003, .996)
FINS, POCKET, SLOTS, BOLTS, MESH = (.754, .357, .827, .423), (.878, .542, .998, .742), (.334, .144, .441, .206), (.512, .5145, .744, .5255), (.757, .649, .843, .742)
HOSE, RIBS, PLATE4, CAP4, HORN, FLANGE4 = (.52, .530, .74, .5355), (.300, .3625, .378, .384), (.3735, .5425, .4285, .6055), (.2085, .944, .2455, .982), (.597, .6885, .6515, .7475), (.9385, .4535, .998, .4985)
RIVETS, GROOVES, LINES = (.757, .533, .845, .642), (.367, .612, .497, .684), (.283, .024, .495, .039)
VENT = (.7715, .6675, .8285, .7235)          # MESH without its bolts
METAL, SHINY, STEEL, CAST, BLACK, RUBBER, CABLE = '18', '17', '5b', '98', '0a', '1e', '15'
out = []
def add(v, n, uv, surf, tag, bone='chassis', both=True):
    v, n = np.asarray(v, float).reshape(-1, 3, 3), np.asarray(n, float).reshape(-1, 3, 3); uv = np.asarray(uv, float).reshape(-1, 3, 2); a = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1); k = a > 1e-9; v, n, uv = v[k], n[k], uv[k]; f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); w = (f * n.sum(1)).sum(1) < 0
    v[w], n[w], uv[w] = v[w][:, ::-1], n[w][:, ::-1], uv[w][:, ::-1]
    for s in ((1, -1) if both else (1,)): q, m, t = (v, n, uv) if s > 0 else ((v * [-1, 1, 1])[:, ::-1], (n * [-1, 1, 1])[:, ::-1], uv[:, ::-1]); out.append(dict(kind='frame', surf=surf, bone=bone, pos=q.reshape(-1, 3), nrm=m.reshape(-1, 3), uv=t.reshape(-1, 2), tris=np.arange(3 * len(q)).reshape(-1, 3), tag='r8_new_' + tag, w=None))
def on(region, a, b, turn=0):
    """0..1 across and down a face -> place on the sheet. turn: quarter turns"""
    for _ in range(turn % 4): a, b = b, 1 - a
    l, t, r, d = region; return np.stack([l + (r - l) * a, t + (d - t) * b], -1)
def grid(P, N, region, surf, tag, turn=0, **k):
    """a face of points P (rows x columns x 3), with its normals; rows run down, columns across"""
    h, w = P.shape[:2]; b, a = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing='ij'); U = on(region, a, b, turn); i = np.arange(h * w).reshape(h, w); q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4); t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); add(P.reshape(-1, 3)[t], N.reshape(-1, 3)[t], U.reshape(-1, 2)[t], surf, tag, **k)
def box(c, size, surf, tag, bevel=.005, axes=None, face=None, seg=2, **k):
    """a box with rounded edges. face: {'+y': (region, turn), ...} puts a place of the sheet on a side"""
    A = np.eye(3) if axes is None else np.asarray(axes, float); c, h = np.asarray(c, float), np.asarray(size, float) / 2; bevel = min(bevel, h.min() * .95); i = h - bevel; face = face or {}
    put = lambda v, n, uv: add(v @ A + c, n @ A, uv, surf, tag, **k)
    for ax in range(3):
        for s in (1, -1):
            u, w = [x for x in range(3) if x != ax]; q = np.zeros((4, 3)); q[:, ax] = s * h[ax]; q[:, u] = np.array([-1, 1, 1, -1]) * i[u]; q[:, w] = np.array([1, 1, -1, -1]) * i[w]; n = np.zeros((4, 3)); n[:, ax] = s; r, turn = face.get('+-'[s < 0] + 'xyz'[ax], (PLAIN, 0)); uv = on(r, np.array([0, 1, 1, 0.]), np.array([0, 0, 1, 1.]), turn); t = [0, 1, 2, 0, 2, 3]; put(q[t], n[t], uv[t])
    t = np.linspace(0, np.pi / 2, seg + 1); z = np.zeros(6 * seg * 2).reshape(-1, 2)
    for ax in range(3):          # edges along ax
        u, w = [x for x in range(3) if x != ax]
        for su in (1, -1):
            for sw in (1, -1):
                n = np.zeros((2, seg + 1, 3)); n[..., u] = su * np.cos(t); n[..., w] = sw * np.sin(t); q = n * bevel; q[..., u] += su * i[u]; q[..., w] += sw * i[w]; q[0, :, ax], q[1, :, ax] = -i[ax], i[ax]; j = np.array([(x, x + 1, x + seg + 1, x + 1, x + seg + 2, x + seg + 1) for x in range(seg)]).ravel(); put(q.reshape(-1, 3)[j], n.reshape(-1, 3)[j], np.tile(PLAIN[:2], (len(j), 1)))
    for s in np.array([(a, b, d) for a in (1, -1) for b in (1, -1) for d in (1, -1)]): n = np.eye(3) * s; put(n * bevel + s * i, n, np.tile(PLAIN[:2], (3, 1)))
def line(P, n=6):
    """a smooth way through the points"""
    P = np.asarray(P, float); Q = np.r_[[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]; o = []
    for a, b, c, d in zip(Q, Q[1:], Q[2:], Q[3:]):
        for t in np.arange(n) / n: o.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(o + [P[-1]])
def frames(P):
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; r = np.array([0, 0, 1.]) if abs(T[0, 2]) < .9 else np.array([0, 1., 0]); U = []
    for t in T: r = r - t * (r @ t); r /= np.linalg.norm(r); U.append(r.copy())
    U = np.array(U); return T, U, np.cross(T, U)
def tube(P, r, surf, tag, sides=16, region=PLAIN, ends=True, **k):
    """a round pipe along P, r: one radius, or one per point"""
    P = np.asarray(P, float); T, U, V = frames(P); r = np.broadcast_to(np.asarray(r, float), len(P)); a = np.linspace(0, 2 * np.pi, sides + 1); N = U[:, None] * np.cos(a)[None, :, None] + V[:, None] * np.sin(a)[None, :, None]; Q = P[:, None] + N * r[:, None, None]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; dr = np.gradient(r, s + np.arange(len(s)) * 1e-9); M = N - T[:, None] * dr[:, None, None]; M /= np.linalg.norm(M, axis=2)[..., None]; grid(np.swapaxes(Q, 0, 1), np.swapaxes(M, 0, 1), region, surf, tag, **k)
    if ends:
        for e, sg in ((0, -1), (-1, 1)):
            for j in range(sides): add([P[e], Q[e, j], Q[e, j + 1]], [T[e] * sg] * 3, [PLAIN[:2]] * 3, surf, tag, **k)
def lathe(c, axis, prof, surf, tag, sides=20, cap=None, **k):
    """a turned part: prof = (radius, height) pairs from the edge to the middle. cap: a place of the sheet for its flat front"""
    ax = np.asarray(axis, float) / np.linalg.norm(axis); u = np.cross(ax, [0, 0, 1.] if abs(ax[2]) < .9 else [1., 0, 0]); u /= np.linalg.norm(u); v = np.cross(ax, u); a = np.linspace(0, 2 * np.pi, sides + 1); d = u * np.cos(a)[:, None] + v * np.sin(a)[:, None]; c = np.asarray(c, float)
    for (r0, h0), (r1, h1) in zip(prof, prof[1:]):
        q = np.stack([c + d * r0 + ax * h0, c + d * r1 + ax * h1]); n = d * (h1 - h0) + ax * (r0 - r1); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
        if sides == 6: n = np.repeat((n[:-1] + n[1:]) / 2, 2, 0).reshape(-1, 2, 3); [add([q[0, j], q[0, j + 1], q[1, j + 1], q[0, j], q[1, j + 1], q[1, j]], [n[j, 0]] * 6, [PLAIN[:2]] * 6, surf, tag, **k) for j in range(6)]
        else: grid(q, np.stack([n, n]), PLAIN, surf, tag, **k)
    r, h = prof[-1]
    if r > 1e-6: x = np.stack([.5 + .5 * np.cos(a), .5 - .5 * np.sin(a)], 1); uv = on(cap or PLAIN, x[:, 0], x[:, 1]); m = on(cap or PLAIN, np.array(.5), np.array(.5)); [add([c + ax * h, c + ax * h + d[j] * r, c + ax * h + d[j + 1] * r], [ax] * 3, [m, uv[j], uv[j + 1]], surf, tag, **k) for j in range(sides)]
def bolt(c, axis, s=.008, surf=SHINY, tag='bolts', **k): lathe(c, axis, [(s * 1.45, 0), (s * 1.45, s * .22)], surf, tag, 12, **k); lathe(np.asarray(c) + np.asarray(axis, float) * s * .22, axis, [(s, 0), (s, s * .75), (s * .85, s * .95)], surf, tag, 6, **k)
def loft(S, N, surf, tag, region=PLAIN, turn=0, **k): grid(S, N, region, surf, tag, turn, **k)
def rounded(w, h, r, n=5):
    """outline of a rounded rectangle, with normals"""
    o, m = [], []
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for t in np.linspace(0, np.pi / 2, n) + i * np.pi / 2: d = np.array([np.cos(t), np.sin(t)]); o.append(np.array([sx * (w / 2 - r), sy * (h / 2 - r)]) + d * r); m.append(d)
    return np.array(o + o[:1]), np.array(m + m[:1])
def beam(way, side, z0, z1, depth, surf, tag):
    """a pressed aluminium profile with two chambers, open at its ends. way(x) = its front, side = +1 front of the car, -1 rear"""
    h = z1 - z0; r = .009; g = .010; m = h / 2; prof = []          # (how far behind the front, height), once around: two bulges with a groove between them
    arc = lambda c, a0, a1, n=5: [(c[0] - r * np.cos(t), c[1] + r * np.sin(t)) for t in np.linspace(a0, a1, n)]
    face = arc((r, r), -np.pi / 2, 0) + arc((r, m - .010 - r), 0, np.pi / 2 * .75) + [(g, m - .005), (g, m + .005)] + arc((r, m + .010 + r), -np.pi / 2 * .75, 0) + arc((r, h - r), 0, np.pi / 2); prof = np.array(face + [(depth, h), (depth, 0), (face[0][0], 0)]); e = np.diff(prof, axis=0); en = np.stack([-e[:, 1], e[:, 0]], 1); en /= np.linalg.norm(en, axis=1)[:, None] + 1e-12          # outward
    x = np.linspace(-1, 1, 29) * way[1]; f = way[0](x); X = lambda p: np.stack([x, side * (f - p[0]), np.full(len(x), z0 + p[1])], 1); n = len(e); soft = lambda i, j: en[i % n] @ en[j % n] > .55
    for i in range(n):
        a, b = X(prof[i]), X(prof[i + 1]); na = en[i] + (en[i - 1] if soft(i, i - 1) else 0); nb = en[i] + (en[(i + 1) % n] if soft(i, i + 1) else 0); na, nb = na / np.linalg.norm(na), nb / np.linalg.norm(nb); w = lambda q: np.tile([0, -side * q[0], q[1]], (len(x), 1)); grid(np.stack([a, b]), np.stack([w(na), w(nb)]), PLAIN, surf, tag, both=False)
    t = .0035          # the ends: walls and a web around two dark chambers
    for s in (-1, 1):
        ex = s * way[1]; ey = way[0](ex); q = lambda d, z: [ex, side * (ey - d), z0 + z]
        def rect(d0, d1, a, b, sf, at=0): v = [q(d0, a), q(d1, a), q(d1, b), q(d0, b)]; v = [[p[0] - s * at, p[1], p[2]] for p in v]; add([v[0], v[1], v[2], v[0], v[2], v[3]], [[s, 0, 0]] * 6, [PLAIN[:2]] * 6, sf, tag, both=False)
        for a, b in ((0, m), (m, h)):
            rect(.001, t, a + t, b - t, surf); rect(depth - t, depth, a, b, surf); rect(t, depth - t, a + (.001 if a == 0 else -t / 2), a + t, surf); rect(t, depth - t, b - t, b - (.001 if b == h else -t / 2), surf); rect(t, depth - t, a + t, b - t, BLACK, .012)
def plates(L):
    for c, size, region, turn, surf, tag in L: side = '+y' if c[1] > 0 else '-y'; box(c, size, surf, tag, .006, face={side: (region, turn)}, both=abs(c[0]) > 1e-6)
def front():
    way = (lambda x: 2.058 - .25 * np.asarray(x) ** 2, .47)
    beam(way, 1, -.105, -.020, .046, METAL, 'beam')
    for x in (.33,):          # crash cans, bolted at both ends
        y1 = float(way[0](x)) - .046; y0 = 1.944; box((x, (y0 + y1) / 2, -.0625), (.074, y1 - y0, .066), METAL, 'cans', .010); box((x, y0 + .001, -.0625), (.125, .010, .125), METAL, 'cans', .003, face={'+y': (PLAIN, 0)}); box((x, y0 + .4 * (y1 - y0), -.0625), (.084, .010, .076), METAL, 'cans', .0045)
        for a in (-1, 1):
            for b in (-1, 1): bolt((x + a * .049, y0 + .006, -.0625 + b * .049), (0, 1, 0), .0075)
    for x in (.27, .39): bolt((x, float(way[0](x)) - .010, -.0625), (0, 1, 0), .006)
    # tow eye socket, right side only
    lathe((.19, float(way[0](.19)) - .011, -.0625), (0, 1, 0), [(.019, 0), (.019, .011), (.012, .013), (.011, .002)], SHINY, 'eye', both=False); lathe((.19, float(way[0](.19)) - .0095, -.0625), (0, 1, 0), [(.0112, 0)], BLACK, 'eye', both=False)
    # closing panel in front of the luggage tub, and the lower walls beside it
    plates([((.2125, 1.930, -.095), (.425, .020, .275), POCKET, 1, METAL, 'panel'), ((.652, 1.682, -.095), (.395, .014, .275), SLOTS, 0, METAL, 'panel')]); box((.436, 1.808, -.095), (.012, .262, .275), METAL, 'panel', .004, face={'+x': (RIVETS, 1)})
    box((0, 1.947, -.224), (.86, .040, .016), METAL, 'panel', .004, face={'+y': (BOLTS, 0), '+z': (BOLTS, 0)}, both=False)
    # lock carrier: black plastic with ribs, and the lock
    box((0, 1.976, .063), (.76, .078, .032), BLACK, 'carrier', .006, face={'+y': (RIBS, 0), '+z': (RIBS, 0)}, both=False); box((0, 2.018, .064), (.105, .012, .044), SHINY, 'lock', .003, face={'+y': (PLAIN, 0)}, both=False); box((0, 2.026, .064), (.030, .010, .030), BLACK, 'lock', .004, both=False)
    for x in (.040,): bolt((x, 2.024, .064), (0, 1, 0), .0055)
    for x in (.14, .24, .34): bolt((x, 2.015, .063), (0, 1, 0), .005)
    # radiators, turned with the bumper
    th = np.arctan2(.17, .38); d, n = np.array([np.cos(th), -np.sin(th), 0]), np.array([np.sin(th), np.cos(th), 0]); A = np.array([d, n, [0, 0, 1.]]); c = np.array([.648, 1.772, -.088]); at = lambda a, b, z: c + d * a + n * b + [0, 0, z]
    box(at(0, 0, 0), (.262, .030, .205), METAL, 'radiator', .002, A, {'+y': (FINS, 1)})
    for a in (-1, 1):
        box(at(a * .148, 0, 0), (.036, .042, .222), BLACK, 'radiator', .010, A, {'+y': (RIBS, 1)})
        for b in (-1, 1): box(at(0, .002, b * .108), (.270, .036, .014), SHINY, 'radiator', .003, A); bolt(at(a * .148, .021, b * .098), n, .005)
    for b in (-1, 1): box(at(0, .023, b * .121), (.345, .030, .008), BLACK, 'shroud', .003, A)
    for a in (-1, 1): box(at(a * .172, .023, 0), (.008, .030, .246), BLACK, 'shroud', .003, A)
    # hoses to the middle, with clips
    for z, xe in ((-.176, .245), (-.010, .425)):
        s = at(-.148, .014, z + .088); e = np.array([xe, 1.938, z]); P = line([s, s + n * .034, (s + e) / 2 + [0, .055, 0], e + [.028, .034, 0], e], 7) if xe < .4 else line([s, s + n * .030, e + [.012, .020, 0], e + [-.02, -.012, 0]], 6); tube(P, .0175, RUBBER, 'hose', 14); lathe(P[0], n, [(.024, 0), (.024, .010), (.018, .011)], SHINY, 'clips')
        if xe < .4: lathe(e, (0, 1, 0), [(.030, 0), (.030, .006), (.024, .012), (.018, .013)], RUBBER, 'hose')
    # horns
    for x, z in ((.125, -.158),): lathe((x, 1.952, z), (0, 1, 0), [(.034, 0), (.043, .004), (.043, .014), (.040, .018)], BLACK, 'horns', 24, HORN); box((x, 1.946, z + .046), (.022, .012, .040), SHINY, 'horns', .002); bolt((x, 1.971, z), (0, 1, 0), .006)
    # cable loom along the panel
    P = line([(-.40, 1.948, .030), (-.20, 1.950, .022), (0, 1.950, .026), (.20, 1.950, .022), (.40, 1.948, .030)], 8); tube(P, .0075, CABLE, 'loom', 10, both=False)
    for x in (.10, .30): lathe((x - .006, 1.950, .0235), (1, 0, 0), [(.0105, 0), (.0105, .012)], BLACK, 'loom', 10)
    # guide the bumper hangs on under the lamp, and the lower lip
    for z, h, pts in ((.030, .022, [(.455, 1.962), (.55, 1.905), (.64, 1.835), (.73, 1.768), (.805, 1.705)]), (-.216, .020, [(.44, 1.985), (.55, 1.925), (.64, 1.850), (.73, 1.785), (.805, 1.715)])):
        P = line([(a, b, z) for a, b in pts], 4); T, U, V = frames(P); O, M = rounded(.026, h, .004, 3); S = P[:, None] + V[:, None] * O[None, :, :1] + U[:, None] * O[None, :, 1:]; N = V[:, None] * M[None, :, :1] + U[:, None] * M[None, :, 1:]; loft(np.swapaxes(S, 0, 1), np.swapaxes(N, 0, 1), BLACK, 'guide')
        for i in range(2, len(P) - 1, 4): nn = np.array([-T[i, 1], T[i, 0], 0]); nn *= np.sign(nn[1]); bolt(P[i] + nn * .013, nn, .0055)
def rear(pipe):
    way = (lambda x: 2.100 - .12 * np.asarray(x) ** 2, .50); beam(way, -1, -.040, .045, .046, METAL, 'beam')
    # the cans are black: bright ones glint through the lower edge of the grille
    x = .385; y1 = float(way[0](x)) - .046; y0 = 1.884; box((x, -(y0 + y1) / 2, .0025), (.074, y1 - y0, .066), BLACK, 'cans', .010)
    for f in (.25, .5, .75): box((x, -(y0 + f * (y1 - y0)), .0025), (.084, .012, .076), BLACK, 'cans', .0055)
    for y, s in ((y0 + .002, .125), (y1 - .005, .100)): box((x, -y, .0025), (s, .010, s if s < .11 else .110), BLACK, 'cans', .003)
    for a in (-1, 1):
        for b in (-1, 1): bolt((x + a * .049, -y0 - .007, .0025 + b * .043), (0, -1, 0), .0075)
    for q in (.335, .435): bolt((q, -float(way[0](q)) + .010, .0025), (0, -1, 0), .006)
    lathe((.21, -float(way[0](.21)) + .011, .0025), (0, -1, 0), [(.019, 0), (.019, .011), (.012, .013), (.011, .002)], SHINY, 'eye', both=False); lathe((.21, -float(way[0](.21)) + .0095, .0025), (0, -1, 0), [(.0112, 0)], BLACK, 'eye', both=False)
    # heat shields: over the gearbox, and beside it
    plates([((.184, -1.869, .205), (.364, .016, .265), POCKET, 1, METAL, 'shield'), ((.378, -1.873, .080), (.186, .016, .330), GROOVES, 0, METAL, 'shield'), ((.343, -1.866, -.150), (.256, .014, .126), VENT, 0, BLACK, 'shield'), ((.640, -1.858, -.020), (.300, .014, .385), POCKET, 0, BLACK, 'shield')]); box((0, -1.884, .3345), (.72, .024, .014), METAL, 'shield', .004, face={'-y': (BOLTS, 0)}, both=False)
    box((.375, -1.872, .358), (.180, .012, .050), BLACK, 'shield', .003)          # closes the gap beside the lamps
    for q, z in ((.505, .150), (.775, .150), (.505, -.195), (.775, -.195)): bolt((q, -1.865, z), (0, -1, 0), .006)
    for q, z in ((.30, .228), (.455, .228), (.30, -.068), (.455, -.068)): bolt((q, -1.8805, z), (0, -1, 0), .006)
    # silencer: one wide box over the gearbox, a pipe in from each side and one out to the tips
    c = np.array([0, -1.966, .166]); e = np.linspace(-1, 1, 25); X = np.sign(e) * (1 - (1 - np.abs(e)) ** 1.6) * .335; k = np.clip((.335 - np.abs(X)) / .030, 0, 1); sc = .62 + .38 * np.sqrt(1 - (1 - k) ** 2); O, M = rounded(.128, .112, .048, 7); S = np.stack([np.stack([np.full(len(O), x), c[1] + O[:, 0] * s, c[2] + O[:, 1] * s], 1) for x, s in zip(X, sc)]); ds = np.gradient(sc, X) * .055; N = np.stack([np.stack([np.full(len(O), -g), M[:, 0], M[:, 1]], 1) for g in ds]); N /= np.linalg.norm(N, axis=2)[..., None]; grid(S, N, PLAIN, STEEL, 'silencer', both=False)
    for s in (-1, 1): q = S[0 if s < 0 else -1]; [add([[s * .335, c[1], c[2]], q[j], q[j + 1]], [[s, 0, 0]] * 3, [PLAIN[:2]] * 3, STEEL, 'silencer', both=False) for j in range(len(q) - 1)]
    def band(x, w, t, surf):
        o, m = rounded(.128 + 2 * t, .112 + 2 * t, .048 + t, 7); s = np.stack([np.stack([np.full(len(o), x + a), c[1] + o[:, 0], c[2] + o[:, 1]], 1) for a in (-w / 2, w / 2)]); n = np.stack([np.stack([np.zeros(len(o)), m[:, 0], m[:, 1]], 1)] * 2); grid(s, n, PLAIN, surf, 'straps'); i, _ = rounded(.128, .112, .048, 7)
        for a in (-1, 1): r = np.stack([np.stack([np.full(len(o), x + a * w / 2), c[1] + z[:, 0], c[2] + z[:, 1]], 1) for z in (o, i)]); grid(r, np.tile([a, 0, 0.], (2, len(o), 1)), PLAIN, surf, 'straps')
    band(.300, .006, .003, STEEL); band(.175, .026, .0025, METAL); box((.175, -1.915, .232), (.026, .070, .008), METAL, 'straps', .002); bolt((.175, -1.935, .2355), (0, 0, 1), .006)
    p = np.asarray(pipe); P = line([p, [p[0], -1.900, p[2]], [.262, -1.948, p[2] + .035], [.255, -1.962, .070], [.255, -1.966, .125]], 7); tube(P, .031, STEEL, 'pipes', 20); lathe((p[0], -1.880, p[2]), (0, -1, 0), [(.050, 0), (.050, .007), (.034, .008)], METAL, 'pipes', 24)
    for a in (0, 2.1, 4.2): bolt((p[0] + .041 * np.cos(a), -1.887, p[2] + .041 * np.sin(a)), (0, -1, 0), .005)
    lathe((.437, -1.881, .160), (0, -1, 0), [(.047, 0), (.047, .006), (.033, .007)], METAL, 'pipes', 24); P = line([(.315, -1.966, .166), (.365, -1.955, .166), (.415, -1.915, .163), (.437, -1.868, .160)], 7); tube(P, .031, STEEL, 'pipes', 20)
def flat(p, axis, region, step):
    """a sheet of the mod's own: its faces towards axis get a place of the detail sheet again and again, step metres wide, by turns mirrored"""
    v, n = p['pos'][p['tris']], p['nrm'][p['tris']]; f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); f /= np.linalg.norm(f, axis=1)[:, None] + 1e-12; uv = np.tile(PLAIN[:2], (len(v), 3, 1)).astype(float); return v, n, uv, np.abs(f[:, axis]) > .8
def main():
    D = pickle.load(open(sys.argv[1], 'rb')); P = D['parts']; nm = [b['name'] for b in Zft(sys.argv[2], 415568).bones]; n0 = sum(len(p['tris']) for p in P); lost = {}
    def cut(p, test):
        (a, an), (b, _) = refine(p['pos'][p['tris']], p['nrm'][p['tris']], test, .02); lost[p['tag']] = lost.get(p['tag'], 0) + len(b); p.update(pos=a.reshape(-1, 3), nrm=an.reshape(-1, 3), tris=np.arange(3 * len(a)).reshape(-1, 3))
    pipe = np.concatenate([p['pos'][p['tris']].reshape(-1, 3) for p in P if p['tag'] == 'r8_exhaust_turbo']); q = pipe[(pipe[:, 0] > .15) & (np.abs(pipe[:, 1] + 1.75) < .06)]; print('the exhaust near y -1.75: x', q[:, 0].min().round(3), q[:, 0].max().round(3), 'z', q[:, 2].min().round(3), q[:, 2].max().round(3))
    for p in P:
        t = p['tag']
        if t == 'r8_body' and p['kind'] == 'bay': cut(p, lambda q: q[:, 1] > 1.60)
        if t == 'r8_rear_chassis': cut(p, lambda q: q[:, 1] < -1.79)
        if t == 'r8_exhaust_turbo': cut(p, lambda q: q[:, 1] < -1.80)
        if t in ('r8_radhose_F', 'r8_radiator_L', 'r8_radiator_R'): lost[t] = len(p['tris']); p['tris'] = p['tris'][:0]
        if t == 'r8_front_subframe_A': cut(p, lambda q: q[:, 1] > 1.60)
        # materials: cast and bare metal, steel, matte black
        if t in ('r8_transaxle', 'r8_transfercase') or 'coolantlines' in t: p['surf'] = METAL
        if 'radhose' in t: p['surf'] = RUBBER
        if 'driveshaft' in t: p['surf'] = STEEL
        if 'fuel_' in t and p['kind'] == 'detail': p['surf'] = BLACK
        if t in ('r8_header_na', 'r8_exhaust_turbo'): p['surf'] = STEEL
        if t in ('r8_taillightframing', 'r8_rear_wheelwell', 'r8_front_shield_L', 'r8_front_shield_R', 'r8_central_shield', 'liner') or 'rear_wheelhouse' in t: p['surf'] = BLACK
    P[:] = [p for p in P if len(p['tris'])]; front(); rear((.285, -1.86, -.045)); by = {}
    for p in out: p['bone'] = nm.index(p['bone']); by[p['tag'][7:]] = by.get(p['tag'][7:], 0) + len(p['tris'])
    P += out; print('taken away:', lost); print('new:', by, sum(by.values())); print('triangles', n0, '->', sum(len(p['tris']) for p in P)); pickle.dump(D, open(sys.argv[3], 'wb'))
if __name__ == '__main__': main()
