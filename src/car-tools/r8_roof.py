"""The R8's own roof movement, after two videos of the real car (see the guide).

  python -I r8_roof.py parts <parts.pkl> <new parts.pkl>        closes the corners behind the door windows, gives the side fins a bone, cuts the lid, takes out the second luggage tub
  python -I r8_roof.py film <r8 _hi.zft> <va_comet7.zcd> <name> <out.zcd> [<parts.pkl> <picture prefix>]

The top is a chain: the rear section with the pillars (S3), the middle (S2) hinged to it, the front (S1) hinged to that, so nothing drifts apart.
The fins turn on the rear section. The lid is cut at the groove the model has there: only the part in front of it moves, as on the real car. That part hangs on two pairs of arms: bars of fixed length on pins, which decide how it can move. Angles in degrees, + lifts the front end. Times in seconds of the clip.
"""
import os, pickle, sys; sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np; from scipy.interpolate import PchipInterpolator; from zft_write import *; from roof_anim import Clip, write_all, read_all, rename, joaat
P23, P12, FOOT, FIN = (-.351, .800), (.099, .833), (-.62, .50), (-.60, .60)       # hinges in Y, Z: rear/middle, middle/front, where S3 turns, where a fin turns
BONE = dict(S1='SoftTop_01', S2='SoftTop_02', S3='SoftTop_03', fin='frame_base_mesh', lid='roof_cover_ctrl', arm1='top_frame_mid_mesh', arm2='top_frame_front_mesh', glass='tension_frame_front_mesh')
LIDP = (-.55, .59)                                                                # the lid's front edge
ARMS = (((-1.144, .329), (-.824, .455)), ((-1.255, .390), (-.962, .460)))        # per arm: pin on the body, pin on the lid while it is shut (Y, Z)
LID_OPEN = -.36, .20, -3.                                                         # where the front edge goes, and the tilt, with the arms all the way up
SEAM = ((0, .42, .47, .52, .58, .64, .69, .80), (-1.404, -1.404, -1.409, -1.4155, -1.4245, -1.4345, -1.4425, -1.460))       # the bottom of the groove: |X|, Y
GLASS_DOWN = -.225                                                                # the rear window slides down behind the seats before the top comes
KEYS = dict(
    glass=[(0, 0), (.15, 0), (1.55, 1), (6.47, 1)],
    # the game counts 0 to 1.86 s as the lid opening, 1.90 to 4.67 as the top moving, 4.67 to 6.37 as the lid closing
    arm=[(0, 0), (.3, .04), (1.0, .50), (1.55, .93), (1.86, 1), (4.67, 1), (5.0, .93), (5.55, .48), (6.15, .04), (6.45, 0), (6.47, 0)],      # 0: lid shut, 1: open
    fin=[(0, 0), (0.1, -5), (0.6, -72), (0.9, -84), (1.9, -84), (2.2, -84), (2.4, -83.386), (2.6, -81.971), (2.8, -80.4), (3, -75.598), (3.2, -67.208), (3.4, -53.76), (3.6, -40.042), (3.8, -32.038), (4, -27.5), (4.4, -22), (6.47, -22)],
    s3_a=[(0, 0), (1.9, 0), (2.4, 7), (2.9, 9), (3.4, 0), (3.8, -4), (6.47, -4)],
    s3_y=[(0, 0), (0.1, 0), (0.6, 0), (0.9, 0), (1.9, 0), (2.2, -0.019), (2.4, -0.044), (2.6, -0.081), (2.8, -0.131), (3, -0.187), (3.2, -0.252), (3.4, -0.301), (3.6, -0.319), (3.8, -0.326), (4, -0.327), (6.47, -0.327)],
    s3_z=[(0, 0), (0.1, 0), (0.6, 0), (0.9, 0), (1.9, 0), (2.2, -0.008), (2.4, -0.019), (2.6, -0.061), (2.8, -0.132), (3, -0.204), (3.2, -0.28), (3.4, -0.324), (3.6, -0.340), (3.8, -0.345), (4, -0.345), (6.47, -0.345)],          # rests 4 cm higher than at first, above the V10
    s2_a=[(0, 0), (1.9, 0), (2.4, 18), (2.9, 58), (3.35, 100), (3.75, 142), (4.15, 172), (4.5, 182.5), (6.47, 182.5)],
    s1_a=[(0, 0), (1.9, 0), (2.2, 7), (2.7, 12), (3.4, 11), (4.0, 9), (4.5, 7.7), (6.47, 7.7)])
def linkage(n=241):
    """the lid's place and turn, and both arms' turn, for arm positions 0 to 1"""
    turn = lambda v, a: np.array([v[0] * np.cos(a) - v[1] * np.sin(a), v[0] * np.sin(a) + v[1] * np.cos(a)]); F = np.array(LIDP); (A1, B1), (A2, B2) = [(np.array(a), np.array(b)) for a, b in ARMS]; d, a = np.array(LID_OPEN[:2]), np.radians(LID_OPEN[2]); L1, L2, C = (np.hypot(*v) for v in (B1 - A1, B2 - A2, B2 - B1)); ang = lambda v: np.arctan2(v[1], v[0]); wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    f0 = ang(B1 - A1); f1 = wrap(ang(turn(B1 - F, a) + F + d - A1) - f0); b2, out = B2, []
    for t in np.linspace(0, 1, n):
        b1 = A1 + L1 * np.array([np.cos(f0 + f1 * t), np.sin(f0 + f1 * t)]); v = A2 - b1; D = np.hypot(*v); x = (C * C - L2 * L2 + D * D) / (2 * D); h = np.sqrt(C * C - x * x); u = v / D; b2 = min((b1 + u * x + np.array([-u[1], u[0]]) * h * s for s in (1, -1)), key=lambda q: np.hypot(*(q - b2))); g = wrap(ang(b2 - b1) - ang(B2 - B1)); out.append((*(b1 - turn(B1 - F, g) - F), g, f1 * t, wrap(ang(b2 - A2) - ang(B2 - A2))))
    out = np.array(out); assert np.hypot(*(out[-1, :2] - d)) < .01, out[-1]; return out
smooth = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
def curve(k, T):
    t, v = map(np.array, zip(*KEYS[k])); x = PchipInterpolator(t, v)(np.clip(T, 0, t[-1])); w = np.exp(-.5 * (np.arange(-6, 7) / 2.) ** 2); w /= w.sum(); y = np.convolve(np.r_[[x[0]] * 6, x, [x[-1]] * 6], w, 'valid'); return y
class Move:
    """turn by a (radians) about a point, then shift: all in the Y, Z plane, one per frame"""
    def __init__(s, a, p, d): s.a, s.p, s.d = a, np.asarray(p, float), d
    def __call__(s, q):                      # q: (..., 2) -> frames x ... x 2
        q = np.asarray(q, float) - s.p; c, n = np.cos(s.a), np.sin(s.a); f = (slice(None),) + (None,) * (q.ndim - 1); y = q[..., 0][None] * c[f] - q[..., 1][None] * n[f]; z = q[..., 0][None] * n[f] + q[..., 1][None] * c[f]; return np.stack([y, z], -1) + s.p + s.d[f + (slice(None),)]
def moves(T):
    C = {k: curve(k, T) for k in KEYS}; r = np.radians; L = linkage(); g = np.clip(C['arm'], 0, 1); y = [np.interp(g, np.linspace(0, 1, len(L)), L[:, i]) for i in range(5)]; none = np.zeros((len(T), 2)); M = dict(lid=Move(y[2], LIDP, np.stack(y[:2], 1)), arm1=Move(y[3], ARMS[0][0], none), arm2=Move(y[4], ARMS[1][0], none), glass=Move(np.zeros(len(T)), (0, 0), np.stack([C['glass'] * 0, C['glass'] * GLASS_DOWN], 1)), S3=Move(r(C['s3_a']), FOOT, np.stack([C['s3_y'], C['s3_z']], 1)))
    M['S2'] = Move(r(C['s2_a']), P23, M['S3'](P23) - np.array(P23)); M['S1'] = Move(r(C['s1_a']), P12, M['S2'](P12) - np.array(P12)); M['fin'] = Move(r(C['s3_a'] + C['fin']), FIN, M['S3'](FIN) - np.array(FIN)); return M
def split_lid(D, lid, body, inner=.012):
    """cut the lid at the groove; what is behind it goes to the body. Both halves get an underside and closed edges"""
    new = []
    def shell(P, N, F):
        u, i = np.unique(np.round(P * 1e4).astype(int), axis=0, return_inverse=True); i = i.reshape(-1); E = {}
        for f in F:
            for k in range(3):
                a, b = f[k], f[(k + 1) % 3]; E.setdefault((min(i[a], i[b]), max(i[a], i[b])), []).append((a, b))
        e = np.array([v[0] for k, v in E.items() if len(v) == 1 and k[0] != k[1]]); m = P[e].mean(1); e = e[(m[:, 1] > -.80) | (abs(m[:, 0]) > .55) | (abs(m[:, 1] - np.interp(abs(m[:, 0]), *SEAM)) < .02) | (m[:, 1] < -2.)]; dn = P - [0, 0, inner]; o = P[e[:, 1]] - P[e[:, 0]]; o = np.stack([o[:, 1], -o[:, 0], o[:, 0] * 0], 1); o /= np.linalg.norm(o, axis=1)[:, None] + 1e-9; k = len(e); q = np.arange(k); s = np.concatenate([q, q + k, q + 2 * k]).reshape(3, k)
        rim = np.zeros(len(P), bool); rim[e.reshape(-1)] = True; g = np.where(rim[:, None], np.round(P * 1e4) + 10 ** 7, np.floor(P / [.035, .035, .05])).astype(int); _, first, j = np.unique(g, axis=0, return_index=True, return_inverse=True); U = j.reshape(-1)[F]; U = U[(U[:, 0] != U[:, 1]) & (U[:, 1] != U[:, 2]) & (U[:, 0] != U[:, 2])]; dn0, n0 = dn[first], -N[first]      # the underside is made coarser: points inside it are joined, the rim stays exact
        return np.concatenate([dn0, P[e[:, 0]], dn[e[:, 0]], dn[e[:, 1]], P[e[:, 1]]]), np.concatenate([n0, o, o, o, o]), np.concatenate([U[:, ::-1], np.stack([s[0], s[1], s[2]], 1) + len(dn0), np.stack([s[0], s[2], q + 3 * k], 1) + len(dn0)])
    for p in [p for p in D if not isinstance(p['bone'], np.ndarray) and p['bone'] == lid]:
        D.remove(p); d = p['pos'][:, 1] - np.interp(abs(p['pos'][:, 0]), *SEAM)
        for sg, bone in ((1, lid), (-1, body)):
            V, N, F = list(p['pos']), list(p['nrm']), []; s = sg * d; memo = {}
            def cut(a, b):
                k = (min(a, b), max(a, b))
                if k not in memo: f = s[k[0]] / (s[k[0]] - s[k[1]]); memo[k] = len(V); V.append(p['pos'][k[0]] * (1 - f) + p['pos'][k[1]] * f); n = p['nrm'][k[0]] * (1 - f) + p['nrm'][k[1]] * f; N.append(n / (np.linalg.norm(n) + 1e-9))
                return memo[k]
            for f in p['tris']:
                q = []
                for k in range(3):
                    a, b = f[k], f[(k + 1) % 3]
                    if s[a] >= 0: q.append(a)
                    if (s[a] >= 0) != (s[b] >= 0): q.append(cut(a, b))
                F += [(q[0], q[k], q[k + 1]) for k in range(1, len(q) - 1)]
            if not F: continue
            F = np.array(F); use, inv = np.unique(F, return_inverse=True); V, N, F = np.array(V)[use], np.array(N)[use], inv.reshape(-1, 3); new.append({**p, 'bone': bone, 'pos': V, 'nrm': N, 'tris': F}); v, n, f = shell(V, N, F); new.append(dict(kind='trim', surf='09', bone=bone, pos=v, nrm=n, tris=f, tag='lid_inner', w=None))
    D.extend(new); area = lambda q: np.linalg.norm(np.cross(q['pos'][q['tris'][:, 1]] - q['pos'][q['tris'][:, 0]], q['pos'][q['tris'][:, 2]] - q['pos'][q['tris'][:, 0]]), axis=1).sum() / 2
    print('lid cut: %.3f m2 moves, %.3f m2 stays' % tuple(sum(area(q) for q in new if q['bone'] == b and q['tag'] != 'lid_inner') for b in (lid, body)), '| triangles', sum(len(q['tris']) for q in new))
def frunk(D, down=.03):
    """the BeamNG car has a luggage tub of its own: take out the older one lying in it, and lower the middle a little so that a dented hood has room"""
    n = len(D); D[:] = [p for p in D if p['tag'] != 'front_boot']; k = 0
    for p in D:
        if p['tag'] != 'r8_int.001' or isinstance(p['bone'], np.ndarray): continue
        v = p['pos']; f = smooth((.68 - abs(v[:, 0])) / .10) * smooth((v[:, 1] - 1.20) / .12) * smooth((2.02 - v[:, 1]) / .08) * smooth((v[:, 2] + .08) / .15) * (v[:, 2] < .40); p['pos'] = v - np.c_[f * 0, f * 0, f * down]; k += int((f > .5).sum())
    print('older luggage tub taken out:', n - len(D), 'parts |', k, 'points of the other lowered')
def parts(src, dst):
    from collections import Counter
    D = pickle.load(open(src, 'rb')); cz = Zft(os.path.join(os.path.dirname(src), 'models', 'r8spyd_hi.zft'), 415568) if os.path.exists(os.path.join(os.path.dirname(src), 'models')) else None; ix = {b['name']: b['i'] for b in cz.bones}
    for p in D['parts']:
        if p['tag'] != 'soft_top': continue
        v = p['pos']; edge = np.interp(v[:, 1], [-1.12, -.6, -.35], [.536, .504, .482]); f = smooth((v[:, 1] + .74) / .26) * (1 - smooth((v[:, 2] - edge) / .30)) * smooth((abs(v[:, 0]) - .42) / .12); w = v.copy(); w[:, 2] -= .052 * f; w[:, 0] += np.sign(v[:, 0]) * .012 * f
        t = p['tris']; A, O = np.zeros_like(w), np.zeros_like(w); fn, of = (np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]) for q in (w, v)); [np.add.at(A, t[:, k], fn) for k in range(3)]; [np.add.at(O, t[:, k], of) for k in range(3)]; u = lambda q: q / (np.linalg.norm(q, axis=1)[:, None] + 1e-12); n = u(p['nrm'] + u(A) - u(O)); p['nrm'] = np.where((f > 1e-4)[:, None], n, p['nrm']); p['pos'] = w
        g = smooth((-.60 - v[:, 1]) / .10) * smooth((abs(v[:, 0]) - .40) / .06); assert p['w'].shape[1] == 4 and p['w'][:, 3].max() == 0; p['w'] = np.c_[p['w'][:, :2], p['w'][:, 2] * (1 - g), p['w'][:, 2] * g]; p['bone'] = p['bone'].copy(); p['bone'][:, 3] = ix[BONE['fin']]; print(p['surf'], 'corner points moved', int((f > 1e-4).sum()), '| points on the fins', int((g > .5).sum()), 'of', len(g))
    frunk(D['parts']); split_lid(D['parts'], ix['roof_cover'], ix['bodyshell'])
    # the lid's arms, both sides: two bars, their pins, a plate on the body and one under the lid
    from scipy.spatial import ConvexHull
    def slab(poly, x0, x1, surf, bone):
        q = np.array(poly, float); q = q[ConvexHull(q).vertices]; n = len(q)
        for sg in (-1, 1):
            P, N, F = [], [], []; a, b = sorted((sg * x0, sg * x1))
            def face(v, nr): k = len(P); P.extend(v); N.extend([nr] * len(v)); F.extend([(k, k + i, k + i + 1) if np.cross(np.subtract(v[1], v[0]), np.subtract(v[2], v[0])) @ nr > 0 else (k, k + i + 1, k + i) for i in range(1, len(v) - 1)])
            for x, nr in ((a, (-1, 0, 0)), (b, (1, 0, 0))): face([(x, *v) for v in q], np.array(nr, float))
            for i in range(n): u, v = q[i], q[(i + 1) % n]; e = v - u; nr = np.array([0, e[1], -e[0]]) / np.hypot(*e); nr = nr if nr[1:] @ ((u + v) / 2 - q.mean(0)) > 0 else -nr; face([(a, *u), (b, *u), (b, *v), (a, *v)], nr)
            D['parts'].append(dict(kind='trim', surf=surf, bone=ix[bone], pos=np.array(P, float), nrm=np.array(N, float), tris=np.array(F), tag='lid_arms', w=None))
    ring = lambda c, r, k=14: [(c[0] + r * np.cos(i * 2 * np.pi / k), c[1] + r * np.sin(i * 2 * np.pi / k)) for i in range(k)]; X = (.690, .672)
    for (A, B), x, b in zip(ARMS, X, (BONE['arm1'], BONE['arm2'])):
        slab(ring(A, .024) + ring(B, .019), x - .008, x + .008, '09', b); [slab(ring(c, .011), x - .014, x + .014, '1f', b) for c in (A, B)]
    A1, B1, A2, B2 = ARMS[0][0], ARMS[0][1], ARMS[1][0], ARMS[1][1]
    slab(ring(A1, .030) + ring(A2, .030) + [(A2[0] - .05, .20), (A1[0] + .05, .16)], .678, .684, '09', 'chassis'); slab(ring(B1, .020) + ring(B2, .020) + [(B2[0] - .05, .488), (B1[0] + .05, .496)], .678, .684, '09', 'roof_cover'); print('arms added:', sum(len(p['tris']) for p in D['parts'] if p['tag'] == 'lid_arms'), 'triangles')
    pickle.dump(D, open(dst, 'wb'))
def film(zft, src, name, out):
    s = Clip(open(src, 'rb').read()); T = np.arange(s.frames) / 30.; M = moves(T); z = Zft(zft, 415568); inv = [np.frombuffer(z.d, '<f4', 16, z.p(z.u64(z.skel + 0x30)) + 64 * i).reshape(4, 4).astype(float) for i in range(z.nb)]; at = lambda i: -inv[i][3, :3] @ np.linalg.inv(inv[i][:3, :3]); ix = {b['name']: b['i'] for b in z.bones}; tr = {(t[0], t[2]): i for i, t in enumerate(s.tracks)}; rot, pos = {}, {}
    for k, b in BONE.items():
        i = ix[b]; par = z.bones[i]['parent']; assert np.abs(inv[i][:3, :3] - np.eye(3)).max() < 1e-4 and np.abs(inv[par][:3, :3] - np.eye(3)).max() < 1e-4, b; w0, wp = at(i), at(par); w = M[k](w0[1:]); a = M[k].a; rot[tr[joaat(b), 0]] = np.stack([np.sin(a / 2), a * 0, a * 0, np.cos(a / 2)], 1); pos[tr[joaat(b), 2]] = np.c_[np.zeros(len(a)), w] - np.r_[0, wp[1:]]
    for (h, f), i in tr.items():         # all other bones of the roof stay where they are at rest
        if f == 0 and i not in rot: rot[i] = np.tile([0, 0, 0, 1.], (s.frames, 1))
        if f == 2 and i not in pos: b = next(b['i'] for b in z.bones if joaat(b['name']) == h); assert np.abs(inv[b][:3, :3] - np.eye(3)).max() < 1e-4; pos[i] = np.tile(at(b) - at(z.bones[b]['parent']), (s.frames, 1))
    old = s.d[0x38:0x38 + (s.d[0x47] & 0x7f)].decode(); r = write_all(s, rot, pos); rename(r, old, name); r = Clip(r.d); R = read_all(r); e = max(np.abs(R[i] - v).max() for i, v in pos.items()); q = max(np.degrees(2 * np.arccos(np.clip(np.abs((R[i] * v).sum(1)), 0, 1))).max() for i, v in rot.items()); print('written and read back: places within %.3f mm, turns within %.3f degrees, %d bytes' % (1000 * e, q, len(r.d))); open(out, 'wb').write(r.d); return M, T
if __name__ == '__main__':
    if sys.argv[1] == 'parts': parts(*sys.argv[2:4])
    else: film(*sys.argv[2:6])
