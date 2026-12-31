"""The side linkage of the SL63's soft top: padded rails, arms, hinge plates and the cylinder that drives it (the BeamNG car has none of it). Used by sl63_parts.py.

Up to build 14 two bare pipes hung from the front panel, stood in front of the cloth and ended in the air (the author: "horrid"). Now a closed chain of stiff pieces, see LINK in sl63_frame.py and linkage() in
sl63_roof.py: body - arm - upper arm - front panel, and arm - link - rail - front panel. Looks: the two videos of the real car. The rails follow the side edge of the closed top, just inside it.
All drawn closed, in BeamNG's frame (y back, z up), left and right.
"""
import os, sys; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', ROOT + '/mods/sl63/src']
import numpy as np
import r8_frame as F
from r8_frame import frames, line, lathe, tube, grid, PLAIN, add
from sl63_frame import LINK, FLAP_ARM, parked
PAD, RUBBER, ARM, GLOSS, PIN, STEEL, ROD = '2d', '1e', '09', '97', '17', '99', '5b'
EDGE_Y, EDGE_X, EDGE_Z = (.15, .25, .35, .45, .55, .65, .75, .85, .95), (.577, .562, .559, .559, .566, .575, .597, .623, .660), (1.206, 1.206, 1.206, 1.197, 1.187, 1.162, 1.123, 1.074, 1.015)          # the closed top's side edge, measured
def edge(y, inn=.024, up=.021): return np.stack([np.interp(y, EDGE_Y, EDGE_X) - inn, y, np.interp(y, EDGE_Y, EDGE_Z) + up], -1)
def loop(pts, n=4, r=.3):
    """a closed outline with soft corners"""
    P = np.asarray(pts, float); o = []
    for a, b, c in zip(np.roll(P, 1, 0), P, np.roll(P, -1, 0)):
        for t in np.linspace(0, 1, n): p, q = b + (a - b) * r, b + (c - b) * r; o.append((1 - t) ** 2 * p + 2 * t * (1 - t) * b + t * t * q)
    return np.array(o + o[:1])
def sweep(P, prof, surf, bone, scale=None):
    """an outline (outward, upward) drawn along a way; ends closed. scale: per point"""
    P = np.asarray(P, float); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; X = np.tile([1., 0, 0], (len(P), 1)); X -= T * (X * T).sum(1)[:, None]; X /= np.linalg.norm(X, axis=1)[:, None]; Z = np.cross(X, T); Z *= np.sign(Z[:, 2:].sum()) or 1
    s = np.ones((len(P), 2)) if scale is None else np.broadcast_to(np.asarray(scale, float).T if np.ndim(scale) == 2 else np.asarray(scale, float)[:, None], (len(P), 2)); q = np.asarray(prof); S = P[:, None] + X[:, None] * (q[None, :, :1] * s[:, None, :1]) + Z[:, None] * (q[None, :, 1:] * s[:, None, 1:])
    e = np.roll(q[:-1], -1, 0) - np.roll(q[:-1], 1, 0); m = np.stack([e[:, 1], -e[:, 0]], 1); m /= np.linalg.norm(m, axis=1)[:, None] + 1e-12; m *= np.sign((m * (q[:-1] - q[:-1].mean(0))).sum()); m = np.r_[m, m[:1]]; N = X[:, None] * m[None, :, :1] + Z[:, None] * m[None, :, 1:]
    grid(np.swapaxes(S, 0, 1), np.swapaxes(N, 0, 1), PLAIN, surf, 'x', bone=bone)
    for i, sg in ((0, -1), (-1, 1)):
        c = S[i, :-1].mean(0); [add([c, S[i, j], S[i, j + 1]], [T[i] * sg] * 3, [PLAIN[:2]] * 3, surf, 'x', bone=bone) for j in range(len(q) - 1)]
def ends(n, at=.12, low=.72): t = np.linspace(0, 1, n); return low + (1 - low) * np.sqrt(np.clip(1 - (1 - np.clip(np.minimum(t, 1 - t) / at, 0, 1)) ** 2, 0, 1))
def plate(p, rp, q, rq, x, thick, surf, bone, bevel=.0018):
    """a flat link: the outline round two circles in the side view, bevelled"""
    p, q = np.asarray(p, float), np.asarray(q, float); d = q - p; l = np.linalg.norm(d); a0 = np.arctan2(d[1], d[0]); k = np.arccos(np.clip((rp - rq) / max(l, 1e-6), -1, 1))
    A = np.r_[a0 + np.linspace(k, 2 * np.pi - k, 6), a0 + np.linspace(-k, k, 6)]; c = np.r_[np.tile(p, (6, 1)), np.tile(q, (6, 1))]; r = np.r_[np.full(6, rp), np.full(6, rq)]; D = np.stack([np.cos(A), np.sin(A)], 1); O = lambda b: c + D * (r - b)[:, None]; at = lambda o, h: np.c_[np.full(len(o), h), o]
    for sg in (1, -1):
        h = x + sg * thick / 2; o, i = at(O(0), h - sg * bevel), at(O(bevel), h); o, i = np.r_[o, o[:1]], np.r_[i, i[:1]]; n = np.r_[D, D[:1]]; n = np.c_[np.full(len(n), sg), n] / np.sqrt(2); grid(np.stack([o, i]), np.stack([n, n]), PLAIN, surf, 'x', bone=bone)
        m = np.r_[h, (p + q) / 2]; [add([m, i[j], i[j + 1]], [[sg, 0, 0]] * 3, [PLAIN[:2]] * 3, surf, 'x', bone=bone) for j in range(len(i) - 1)]
    a, b = at(O(0), x + thick / 2 - bevel), at(O(0), x - thick / 2 + bevel); a, b = np.r_[a, a[:1]], np.r_[b, b[:1]]; n = np.r_[D, D[:1]]; n = np.c_[np.zeros(len(n)), n]; grid(np.stack([a, b]), np.stack([n, n]), PLAIN, surf, 'x', bone=bone)
def pin(p, x0, x1, bone, r=.0075, surf=None):
    """a pivot pin through x0..x1, a shiny head on both sides"""
    for h, sg in ((x1, 1), (x0, -1)): lathe((h, *p), (sg, 0, 0), [(r * 1.55, -.001), (r * 1.5, .0030), (r * .45, .0026)], surf or PIN, 'x', 8, bone=bone)
    m = (x0 + x1) / 2; tube([(x0, *p), (m, *p), (x1, *p)], r, surf or STEEL, 'x', 6, ends=False, bone=bone)
def box_beam(P, x, wide, thick, surf, bone):
    """an arm: an I section, bent in the side view, thinner to its ends"""
    P = np.asarray(P, float); P = np.c_[np.full(len(P), x), P]; n = len(P); f = np.sin(np.linspace(0, np.pi, n)) ** .7; w = (wide * (.72 + .28 * f)) / 2; t = thick / 2; g = thick * .20
    o = np.array([(-t, -1), (t, -1), (t, -.66), (t - g, -.52), (t - g, .52), (t, .66), (t, 1), (-t, 1), (-t, .66), (-t + g, .52), (-t + g, -.52), (-t, -.66)]); sweep(P, np.r_[o, o[:1]], surf, bone, np.stack([np.ones(n), w]))
def build():
    """-> [dict(surf, role, v, n)], role: the name in JOINT, or 'body' for what stands still"""
    F.out.clear(); L = LINK; B, G, H, K, P0, Q, C = (np.array(L[k]) for k in ('base', 'panel_arm', 'panel_rail', 'knee', 'elbow', 'lever', 'cylinder')); far = lambda a, b, t: a + (b - a) * t
    # the padded rails: flat, a seam along the outside, a rubber lip below and one above
    pad = loop([(-.011, -.020), (.006, -.023), (.0135, -.014), (.0145, -.002), (.0115, .001), (.0150, .004), (.0130, .017), (.004, .023), (-.011, .020)], 2, .42)
    for role, y0, y1 in (('rail', H[0] + .012, K[0] - .016), ('link', K[0] + .016, P0[0] - .022)):
        W = edge(np.linspace(y0, y1, 10)); sweep(W, pad, PAD, role, ends(10)); T, _, _ = frames(W)
        for dx, dz, r in ((.010, -.0235, .0056), (.006, .0225, .0038)): tube(edge(np.linspace(y0 + .006, y1 - .006, 8)) + [dx, 0, dz], r * ends(8, .06, .5), RUBBER, 'x', 5, bone=role)
        inner = edge(np.linspace(y0 + .02, y1 - .02, 4)) + [-.0145, 0, 0]; o = np.array([(-.004, -.012), (.004, -.012), (.004, .012), (-.004, .012), (-.004, -.012)]); sweep(inner, o, ARM, role)          # the steel it sits on
    xk, xp = edge(K[0])[0] - .017, edge(P0[0])[0] - .030
    # hinge plates: at the panel, at the knee (one on each piece, side by side), at the elbow the big glossy one of the videos
    xh = edge(H[0])[0] - .017; plate(H, .015, H + [.065, -.013], .010, xh, .006, GLOSS, 'rail'); plate(H, .016, H + [-.040, .022], .010, xh - .008, .006, ARM, 'front'); plate(H + [-.040, .022], .010, H + [.030, .026], .009, xh - .008, .005, ARM, 'front'); pin(H, xh - .013, xh + .006, 'front', .006, ARM)
    plate(K, .0165, K + [-.062, .012], .010, xk, .006, GLOSS, 'rail'); plate(K, .0165, K + [.060, -.018], .010, xk - .007, .006, GLOSS, 'link'); pin(K, xk - .012, xk + .005, 'link', .0065, ARM)
    plate(P0, .027, P0 + [-.075, .034], .012, xp + .008, .007, GLOSS, 'link'); pin(P0, xp - .013, xp + .014, 'arm', .0105); lathe((xp + .0118, *P0), (1, 0, 0), [(.022, 0), (.022, .0015), (.0165, .0022), (.0165, .0008)], STEEL, 'x', 14, bone='link')
    # the arms: dark steel, bent so that they clear the rails
    xa = xp - .004; d = P0 - B; n_ = np.array([-d[1], d[0]]) / np.linalg.norm(d); way = line([B, far(B, P0, .35) + n_ * -.016, far(B, P0, .72) + n_ * -.012, P0], 8)[:, :2] if False else np.array([far(B, P0, t) - n_ * .020 * np.sin(np.pi * t) for t in np.linspace(0, 1, 7)]); box_beam(way, xa, .040, .013, ARM, 'arm'); plate(B, .027, far(B, P0, .16), .018, xa, .017, ARM, 'arm'); plate(P0, .021, far(P0, B, .16), .016, xa, .015, ARM, 'arm')
    plate(B, .020, Q, .012, xa + .0125, .007, STEEL, 'arm'); pin(Q, xa + .006, xa + .030, 'arm', .006)          # the lever the cylinder pushes
    xu = xa - .0165; d = G - P0; n_ = np.array([-d[1], d[0]]) / np.linalg.norm(d); n_ *= np.sign(n_[1]); up = np.array([far(P0, G, t) + n_ * .030 * np.sin(np.pi * t) for t in np.linspace(0, 1, 9)]); box_beam(up, xu, .030, .011, ARM, 'upper'); plate(P0, .021, far(P0, G, .07) + n_ * .006, .015, xu, .013, ARM, 'upper'); plate(G, .016, far(G, P0, .07) + n_ * .006, .012, xu, .012, ARM, 'upper')
    plate(G, .017, G + [-.030, .048], .011, xu + .0095, .006, ARM, 'front'); plate(G + [-.030, .048], .011, G + [.012, .056], .009, xu + .0095, .005, ARM, 'front'); pin(G, xu - .008, xu + .015, 'front', .0065, ARM)
    # a thin brace on the upper arm, as the crossed rods in the videos
    a, b = up[1], up[7]; q = np.array([far(a, b, t) - n_ * .022 * np.sin(np.pi * t) for t in np.linspace(0, 1, 6)]); tube(np.c_[np.full(6, xu - .009), q], .0042, ARM, 'x', 5, bone='upper'); [pin(e, xu - .012, xu + .0066, 'upper', .0042, ARM) for e in (a, b)]
    # where it stands: a bracket on the body, and the cylinder with its hose
    xb = xa - .0135; plate(B, .030, B + [.105, -.040], .022, xb, .006, ARM, 'body'); plate(B, .026, C + [.0, -.012], .020, xb, .006, ARM, 'body'); pin(B, xb - .004, xa + .0175, 'body', .011); xc = xa + .024; plate(C, .014, C + [.0, -.030], .016, xc - .012, .006, ARM, 'body'); plate(C, .014, C + [.0, -.030], .016, xc + .012, .006, ARM, 'body'); pin(C, xc - .015, xc + .015, 'body', .006)
    u = Q - C; l = np.linalg.norm(u); u /= l; at = lambda s: (xc, *(C + u * s)); ax = (0, *u); body = L['cylinder_length']
    lathe(at(-.004), ax, [(.0001, 0), (.0115, 0), (.0135, .003), (.0135, body - .018), (.0150, body - .016), (.0150, body - .004), (.0128, body - .001), (.0060, body)], ARM, 'x', 12, bone='cyl'); [lathe(at(s), ax, [(.0141, 0), (.0147, .0012), (.0141, .0024)], PIN, 'x', 12, bone='cyl') for s in (.016, body - .030)]
    tube([at(l - L['rod_length']), at(l - L['rod_length'] / 2), at(l - .008)], .0056, ROD, 'x', 10, bone='rod'); plate(Q, .0115, Q - u * .012, .008, xc, .008, STEEL, 'rod')
    # the flap's arm: a bright blade out of the well, bolted under the flap's front corner (seen in the second video)
    p = parked(FLAP_ARM['pin']); w = np.array(FLAP_ARM['foot']); u = p - w; u /= np.linalg.norm(u); far_ = lambda s: p - u * s; way = np.array([far_(s) for s in np.linspace(.006, FLAP_ARM['length'], 5)])
    sweep(way, loop([(-.015, -.0055), (.015, -.0055), (.015, .0055), (-.015, .0055)], 2, .3), STEEL, 'farm'); [tube([far_(.02) + e, far_(.2) + e, far_(FLAP_ARM['length']) + e], .0038, ROD, 'x', 8, bone='farm') for e in (np.array([.0, .010, .002]),)]
    lathe(far_(.030), u, [(.0165, 0), (.0190, .004), (.0190, .020), (.0150, .025), (.0001, .025)], ARM, 'x', 12, bone='farm'); p = np.array(FLAP_ARM['pin']); lathe(p - [0, 0, .010], (0, 0, 1), [(.026, 0), (.026, .004), (.012, .007), (.012, .013)], STEEL, 'x', 12, bone='flap'); [lathe(p + [a, b, -.0085], (0, 0, -1), [(.0055, 0), (.0055, .004)], PIN, 'x', 6, bone='flap') for a, b in ((.018, .0), (-.009, .016), (-.009, -.016))]
    G = {}
    for q in F.out:          # r8_frame draws the other side along with it: that one is made in sl63_parts.py, on joints of its own
        if q['pos'][:, 0].mean() > 0: G.setdefault((q['surf'], q['bone']), []).append((q['pos'].reshape(-1, 3, 3), q['nrm'].reshape(-1, 3, 3)))
    small = lambda k, r: k in (PIN, RUBBER) or (k, r) in ((ROD, 'farm'), (ARM, 'x'))
    F.out.clear(); return [dict(small=small(k, r), surf=k, role=r, v=np.concatenate([a for a, _ in L]), n=np.concatenate([b for _, b in L])) for (k, r), L in G.items()]
