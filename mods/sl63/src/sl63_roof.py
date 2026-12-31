"""The SL63's own soft top movement, after the video of the real car (youtube.com/shorts/5fYKal2uWoU; from behind: youtu.be/EOXj7xrIcaQ, down from 0:54), second version.

  python -I mods/sl63/src/sl63_roof.py preview <parts.pkl> <out prefix> <times in s>      posed cars as .pkl for view_pkl.py
  python -I mods/sl63/src/sl63_roof.py film <va_zion2.zcd> <name> <out.zcd>              the game's clip

As on the real car (first version: the whole top tipped up as one arch, then folded): the front panel lets go, stays level and slides back all the
time. The cloth behind it tucks in under it from the start, the rear with the window is only pulled up as far as the panel needs, folds in below it,
and the panel comes down where the lid is. The lid itself waits underneath and arrives with it. The two flaps beside the rear seats stand up while it
lands and close last. The cloth bends: each point follows up to four joints (skin()), by where it lies on the closed car.
All in the BeamNG car's side view (y to the back, z up); angles in degrees, negative lifts the front end.
"""
import collections, os, pickle, struct, sys; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); ROOT = os.path.abspath(HERE + '/../../..').replace('\\', '/')
sys.path[:0] = [ROOT + '/src/car-tools', HERE]
import numpy as np; from scipy.interpolate import PchipInterpolator
from zft import Zft
from make_addon import joaat
from sl63_frame import S, TURN, MOVE, DONOR, VIRT, COVER_DROP, JOINT, FOLD, LINK, FLAP_WAY, FLAP_ARM, turned, parked, gz

FRAMES, FPS = 202, 30.
# the closed top's middle line: front edge, folds front panel / its rear part / tucked piece / above the window / window, foot
FRONT, F1, F2, F3, F4, FOOT = (.06, 1.30), (.43, 1.337), (.80, 1.319), (1.00, 1.289), (1.26, 1.215), (1.62, 1.00)
VIDEO = 1.6          # seconds of the clip for one of the video's (the game plays the clip faster than it says)
def v(*k): return [((t - 4.42) * VIDEO, x) for t, x in k]          # keys at the video's own times
KEYS = dict(          # video_solve.py: the camera worked out for every frame, and with it where these parts are
    # the front panel, stiff, as long as the lid it becomes: its front edge back and up, how far it leans back
    # from 6.40 on found by work/land_search.py: rear edge down first, through the opening clear of the paint, then back under the boot lid's edge (the author: it cut through the boot; clip_check.py)
    back=v((4.60, 0), (4.70, .003), (4.95, .035), (5.25, .13), (5.40, .20), (5.55, .285), (5.85, .465), (6.10, .615), (6.40, .810), (6.70, .964), (6.90, 1.046), (7.10, 1.079), (7.30, 1.094), (7.50, 1.125), (7.75, 1.154), (8.05, 1.173)),
    rise=v((4.60, 0), (4.70, .02), (4.95, .13), (5.25, .26), (5.40, .315), (5.55, .355), (5.85, .385), (6.10, .365), (6.40, .306), (6.70, .199), (6.90, .085), (7.10, -.016), (7.30, -.129), (7.50, -.236), (7.75, -.275), (8.05, -.285)),
    nose=v((4.60, 0), (4.95, 4), (5.25, 5), (5.85, 5), (6.40, 5.3), (6.70, 5.33), (6.90, 5.53), (7.10, 6.875), (7.30, 14.84), (7.50, 14.86), (7.75, 14.97), (8.05, 17.8)),
    # the part with the glass, by the upper end of its front edge (EDGE): it stands up and goes down into the car at once, falls over to the back and lies in the well
    glass_y=v((4.55, .65), (4.70, .665), (4.95, .79), (5.25, .945), (5.40, .985), (5.55, 1.01), (5.85, 1.09), (6.10, 1.165), (6.40, 1.285), (6.70, 1.36), (7.00, 1.43), (7.30, 1.49), (7.70, 1.52)),
    glass_z=v((4.55, 1.19), (4.70, 1.20), (4.95, 1.275), (5.25, 1.34), (5.40, 1.345), (5.55, 1.34), (5.85, 1.325), (6.10, 1.295), (6.40, 1.255), (6.70, 1.175), (7.00, 1.05), (7.30, .91), (7.70, .80)),
    glass_a=v((4.55, 0), (4.70, -3), (4.95, -16), (5.25, -32), (5.40, -37), (5.55, -43), (5.85, -56), (6.10, -65), (6.40, -81), (6.70, -98), (7.00, -114), (7.30, -121), (7.70, -124)),
    well=v((4.55, 0), (5.60, 0), (6.60, 1), (7.70, 1)),          # out of sight the window itself stays upright behind the bulkhead (WELL), only its frame falls over: in one piece it would swing under the seats
    belly=v((4.55, 0), (5.15, .015), (5.55, .05), (5.85, .08), (6.15, .10), (6.45, .10), (6.70, .07), (7.00, 0), (7.70, 0)),          # the cloth blows out to the back between panel and body (second video)
    under=v((4.55, 0), (7.00, 0), (7.30, 39.7), (7.70, 24.2)),          # how far the cloth behind the fold is laid in under the panel
    inward=v((4.55, 0), (5.40, .04), (6.10, .07), (7.70, .10)),
    frame=v((4.55, 0), (5.45, -1), (7.70, -1)),          # the hinges' rods go down with the glass
    lid=v((4.55, 0), (6.95, 0), (7.70, 1)),
    flap=v((4.55, 1.85), (7.36, 1.85), (8.50, 3), (8.60, 3)))          # along FLAP_WAY

WELL = (1.495, .735), -66          # the window's upper edge, and how far it is turned
EDGE = (.65, 1.19)          # upper end of the seal at the back of the side window, on the glass part
TOP = (.06, .43, .8, 1., 1.26, 1.6), (1.32, 1.337, 1.319, 1.289, 1.215, 1.03)          # the closed top's middle line: y, z
def curve(k, T):
    t, x = map(np.array, zip(*KEYS[k])); w = np.exp(-.5 * (np.arange(-8, 9) / 3.6) ** 2); w /= w.sum(); return np.convolve(PchipInterpolator(t, x)(np.clip(np.r_[T[0] - np.arange(8, 0, -1) / FPS, T, T[-1] + np.arange(1, 9) / FPS], t[0], t[-1])), w, 'valid')
def turn(a):
    """a turn in the (y, z) plane as 3x3, one per angle"""
    a = np.radians(a); c, n, o, i = np.cos(a), np.sin(a), a * 0, a * 0 + 1; return np.stack([np.stack([i, o, o], -1), np.stack([o, c, -n], -1), np.stack([o, n, c], -1)], -2)
def pose(rest, now, a, x=0.):
    """(R, t) per frame: turned by a, the point at rest goes to now"""
    R = turn(a); return R, np.c_[np.zeros(len(a)) + x, now] - R @ np.array([0, *rest])
def at(M, p): return (M[0] @ np.array([0, *p]) + M[1])[:, 1:]
def angle(q): return np.degrees(np.unwrap(np.arctan2(q[:, 1], q[:, 0])))
def ring(a, b, rest, a0, b0):
    """per time, the pin that keeps its distance to a and to b; rest, a0, b0: the three on the closed car"""
    rest, a0, b0 = (np.asarray(x, float) for x in (rest, a0, b0)); ra, rb = np.linalg.norm(rest - a0), np.linalg.norm(rest - b0); side = np.sign((b0 - a0)[0] * (rest - a0)[1] - (b0 - a0)[1] * (rest - a0)[0])
    d = b - a; l = np.linalg.norm(d, axis=1); u = d / l[:, None]; x = (l * l + ra * ra - rb * rb) / (2 * l); h = ra * ra - x * x; assert h.min() > 0, 'the linkage would have to stretch'
    return a + u * x[:, None] + side * np.c_[-u[:, 1], u[:, 0]] * np.sqrt(h)[:, None]
def toward(a, b):
    """the smallest turn that brings the direction a to b, per time"""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b, axis=1)[:, None]; v_ = np.cross(a, b); c = (b @ a)[:, None, None]; K = np.zeros((len(b), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v_[:, 2], v_[:, 1], -v_[:, 0]; K = K - K.transpose(0, 2, 1); return np.eye(3) + K + K @ K / (1 + c)
def linkage(M):
    """the stiff pieces at both sides, worked out from where the front panel is: arm (on the body), upper arm (to the panel), rail (hung up at the panel), link (from the arm's end to the rail), cylinder and its rod"""
    L = {k: np.array(x) for k, x in LINK.items()}; B, P0, K0, G, H, Q, C = (L[k] for k in ('base', 'elbow', 'knee', 'panel_arm', 'panel_rail', 'lever', 'cylinder')); n = len(M['front'][1]); o = np.ones((n, 1))
    g, h = at(M['front'], G), at(M['front'], H); P = ring(o * B, g, P0, B, G); K = ring(h, P, K0, H, P0)
    piece = lambda a, b, a0, b0: pose(a0, a, (lambda t: t[1:] - t[0])(angle(np.r_[[b0 - a0], b - a])))
    M['arm'] = piece(o * B, P, B, P0); M['upper'] = piece(P, g, P0, G); M['rail'] = piece(h, K, H, K0); M['link'] = piece(P, K, P0, K0); q = at(M['arm'], Q); M['cyl'] = piece(o * C, q, C, Q); M['rod'] = piece(q, o * C, Q, C)
def cloth_line(Q, P, belly, F1, under=0.):
    """the cloth between the end of its curve (Q, F1 on the closed car) and the window's upper edge P: {piece: (its pose, how far it is turned)}"""
    q = P - Q; L = np.subtract(F4, F1); l = np.linalg.norm(L); d = np.linalg.norm(q, axis=1); t = angle(np.r_[[L], q]); t = np.radians(t[1:] - t[0]); c, n_ = np.cos(t), np.sin(t); N = []
    for x in (F2, F3): r = np.subtract(x, F1); f = r @ L / l ** 2; o_ = r - f * L; N.append(Q + f * q + np.c_[c * o_[0] - n_ * o_[1], n_ * o_[0] + c * o_[1]] * np.clip(d / l, 0, 1)[:, None])
    side = np.c_[-q[:, 1], q[:, 0]] / d[:, None]; side = side * np.where(side[:, :1] < 0, -1, 1) * belly[:, None]; N = [N[0] + side * .75, N[1] + side]
    turned = [angle(np.r_[[np.subtract(y0, x0)], y - x]) for x, y, x0, y0 in ((Q, N[0], F1, F2), (N[0], N[1], F2, F3), (N[1], P, F3, F4))]          # as if it stayed tight: a clip can't hold more than half a turn
    k = np.clip((l - d) / (.35 * l), 0, 1)[:, None]; b0 = np.subtract(F2, F1); g = np.arctan2(b0[1], b0[0]) - np.radians(82 + under * np.ones(len(d))); h = Q + np.linalg.norm(b0) * np.c_[np.cos(g), np.sin(g)]; N = [N[0] * (1 - k) + h * k, N[1] * (1 - k) + ((h + P) / 2 + [-.02, -.10]) * k]          # slack: it hangs straight down from the panel
    loose = k[:, 0]; out = {}
    for (k, x, y, x0, y0), w in zip((('rear of it', Q, N[0], F1, F2), ('tucked', N[0], N[1], F2, F3), ('above it', N[1], P, F3, F4)), turned): a = (w[1:] - w[0]) * (1 - loose) - (82 + (under if k == 'rear of it' else 0)) * loose; out[k] = pose(np.add(x0, y0) / 2, (x + y) / 2, a), a
    return out
def moves(T):
    """{who: (R, t)} per time"""
    C = {k: curve(k, T) for k in KEYS}; n = len(T); o = np.ones(n); M = {}; up = lambda p, q: np.outer(o, p) + q
    M['front'] = pose(FRONT, up(FRONT, np.c_[C['back'], C['rise']]), -C['nose'])
    M['pillar'] = pose(EDGE, np.c_[C['glass_y'], C['glass_z']], C['glass_a']); w = C['well'][:, None]; P = at(M['pillar'], F4) * (1 - w) + np.array(WELL[0]) * w; A = C['glass_a'] * (1 - w[:, 0]) + WELL[1] * w[:, 0]
    Q = at(M['front'], F1); q = Q - P; d = np.linalg.norm(q, axis=1); P = P + q * (np.clip(d - 1.12 * np.linalg.norm(np.subtract(F4, F1)), 0, None) / d)[:, None]; M['window'] = pose(F4, P, A)          # the cloth gives 12 %, no more: then it holds the window back
    # the cloth hangs between the panel's rear edge and the window's upper edge: three pieces on one line, a little bulged as on the closed car
    # behind the panel it bends over in a round curve as long as the cloth there (FOLD), so nothing is pulled long or turned inside out: from the curve's end E on it hangs
    F = M['front'][0]; af = -C['nose']; zn = 1.31; s0 = np.array([FOLD[0], zn]); long = FOLD[1] - FOLD[0]; E0 = np.array([FOLD[1], np.interp(FOLD[1], *TOP)]); bend = np.zeros(n)
    def curve_(b, share):
        """how a point of the curve lies: turned by share of the bend, and where its middle line is"""
        t = np.radians(b); t = np.where(np.abs(t) < 1e-4, 1e-4, t); r = long / t; c = s0 + np.c_[r * np.sin(share * t), -r * (1 - np.cos(share * t))]; return pose((FOLD[0] + share * long, zn), np.einsum('fij,fj->fi', F, np.c_[0 * t, c])[:, 1:] + M['front'][1][:, 1:], af - b * share)
    for _ in range(12):
        Q = at(curve_(bend, 1), E0); hang = cloth_line(Q, P, C['belly'], E0, C['under']); bend = bend * .4 + .6 * np.clip(af - hang['rear of it'][1], 0, 165)
    M['fold'] = curve_(bend, .5); M['rear of it'] = curve_(bend, 1)
    for k in ('tucked', 'above it'): M[k] = hang[k][0]
    for k, x in (('corner_l', -1), ('corner_r', 1)): R, sh = M['pillar']; M[k] = R, sh + np.outer(C['inward'] * x, [1, 0, 0])
    M['frame'] = pose((1.15, .93), up((1.15, .93), np.c_[.12 * np.abs(C['frame']), np.where(C['frame'] > 0, .14, .24) * C['frame']]), 0 * o)
    M['lid'] = turn(0 * o), np.outer(C['lid'] * COVER_DROP / S, [0, 0, 1.])
    linkage(M)
    from scipy.spatial.transform import Rotation as Ro          # the flaps: one swing on their arms, as in the second video
    F = PchipInterpolator(FLAP_WAY[:, 0], FLAP_WAY[:, 1:])(C['flap']); R = Ro.from_rotvec(F[:, :3]).as_matrix(); R = R @ turned(FLAP_WAY[0, 1:4]).T; t = F[:, 3:] - R @ FLAP_WAY[0, 4:]; pin, sw = parked(FLAP_ARM['pin']), np.array(FLAP_ARM['foot'])
    p = R @ pin + t; Ra = toward(pin - sw, p - sw); ta = p - Ra @ pin; D = np.diag([-1., 1, 1]); M['flap_l'], M['farm_l'] = (R, t), (Ra, ta); M['flap_r'], M['farm_r'] = (D @ R @ D, t @ D), (D @ Ra @ D, ta @ D)
    return M

def ease(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
ORDER = ('front', 'rear of it', 'tucked', 'above it', 'window', 'corner_l', 'corner_r', 'fold')
def chain(p):
    """how much the front panel, its rear part, the two pieces behind it and the glass part take a point along, by how far back it lies"""
    x, y, z = p.T; W = np.zeros((len(p), 6)); y0 = y + .25 * np.clip(np.interp(y, *TOP) - z - .08, 0, 1)          # the pillar leans: its lower part belongs further back
    m = sum(FOLD) / 2; e0, e1, e2, e3, e4 = np.clip((y - FOLD[0]) / (m - FOLD[0]), 0, 1), np.clip((y - m) / (FOLD[1] - m), 0, 1), ease((y - .72) / .16), ease((y - .92) / .16), ease((y - 1.18) / .16)
    W[:, 0] = 1 - e0; W[:, 5] = e0 * (1 - e1); W[:, 1] = e1 * (1 - e2); W[:, 2] = e2 * (1 - e3); W[:, 3] = e3 * (1 - e4); W[:, 4] = e3 * e4; return W
def skin(p):
    """points of the closed top's cloth (BeamNG frame) -> how much each of ORDER takes them along, n x 8, four at most"""
    x, y, z = p.T; W = chain(p); W = np.c_[W[:, :5], np.zeros((len(p), 2)), W[:, 5]]; top = np.interp(y, *TOP); side = ease((np.abs(x) - .44) / .11); h = (z - .965) / np.maximum(top - .965, .05)
    low = side * ease((1.02 - h) / .45) * ease((y - .50) / .34); W *= (1 - low)[:, None]; back = ease((y - 1.12) / .38); W[:, 5] = low * (1 - back) * (x > 0); W[:, 6] = low * (1 - back) * (x <= 0); W[:, 4] += low * back
    k = np.argsort(-W, 1)[:, 4:]; np.put_along_axis(W, k, 0, 1); return W / W.sum(1, keepdims=True)
def posed(M, p, W=None, who=None):
    """points at every time: frames x n x 3"""
    if who: R, t = M[who]; return np.einsum('fij,nj->fni', R, p) + t[:, None]
    return sum(W[:, i][None, :, None] * (np.einsum('fij,nj->fni', M[k][0], p) + M[k][1][:, None]) for i, k in enumerate(ORDER) if W[:, i].any())
def who_of(p):
    """how a part moves: None: not at all, 'cloth', or one of moves()"""
    if p['tag'] == 'softcloth': return 'cloth'
    return next((k for k, j in JOINT.items() if j == p['bone'] or k == 'lid' and p['bone'] == 'roof_cover'), 'window' if p['bone'] == 'windscreen_r' else None)

def beam(q): return (q - MOVE) / S * TURN          # from the game's frame back into BeamNG's
def pose_all(D, T):
    """[(part, points per time)] of what moves, BeamNG frame"""
    M = moves(T); o = []
    for p in D:
        w = who_of(p)
        if w: q = beam(p['pos']); o.append((p, posed(M, q, skin(q)) if w == 'cloth' else posed(M, q, who=w)))
    return o
def preview(parts, out, times):
    D = pickle.load(open(parts, 'rb'))['parts']; T = np.arange(FRAMES) / FPS; f = [int(round(t * FPS)) for t in times]; A = {id(p): q[f] for p, q in pose_all(D, T)}
    name = lambda p: 'glass' if p['kind'] in ('glass', 'lamp_glass') else {'d5': 'roof_fabric', '00': 'paint', '2c': 'leather', '2e': 'leather', 'b4': 'leather', 'b5': 'leather', '1f': 'silver', '09': 'plastic', '17': 'silver', '31': 'main'}.get(p['surf'], 'other') if isinstance(p['surf'], str) else 'silver'
    for i, t in enumerate(times):
        o = []
        for p in D:
            q = A[id(p)][i] if id(p) in A else beam(p['pos']); v_ = q[p['tris']]
            if id(p) in A: n = np.cross(v_[:, 1] - v_[:, 0], v_[:, 2] - v_[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; r = (p['nrm'] * TURN)[p['tris']]; n = np.repeat(n[:, None], 3, 1); c = beam(p['pos'])[p['tris']]; c = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]); n *= np.sign((c[:, None] * r).sum(-1).sum(1))[:, None, None] + 1e-9
            else: n = (p['nrm'] * TURN)[p['tris']]
            o.append(dict(mesh=p['bone'], part=p['tag'], mat=name(p), pos=v_, nrm=n))
        pickle.dump(o, open(f'{out}_{int(round(t * 10)):02d}.pkl', 'wb'))

# ---- the game's clip
def world(z, parts=None):
    """the movement in the game's frame: {joint: (turns, shifts)} per frame, a point at rest p goes to turn @ p + shift"""
    M = moves(np.arange(FRAMES) / FPS); G = np.diag(TURN); out = {}
    for k, j in [*JOINT.items(), ('window', 'windscreen_r')]: R, t = M[k]; Rg = G @ R @ G; out[j] = Rg, MOVE + S * t @ G - Rg @ MOVE
    return out
def cloth(pos):
    """for the writer: points in the game's frame -> (n x 4 joint names' places in JOINTS, n x 4 weights)"""
    W = skin(beam(pos)); k = np.argsort(-W, 1, kind='stable')[:, :4]; return k, np.take_along_axis(W, k, 1)
JOINTS = [JOINT[k] for k in ORDER]
def film(src, name, out):
    from scipy.spatial.transform import Rotation
    from roof_anim import Clip, write_all, read_all, rename
    s = Clip(open(src, 'rb').read(), 0x3b80); assert s.frames == FRAMES; z = Zft(DONOR + '/zion2_hi.zft', VIRT[1])
    inv = [np.frombuffer(z.d, '<f4', 16, z.p(z.u64(z.skel + 0x30)) + 64 * i).reshape(4, 4).astype(float) for i in range(z.nb)]
    W = lambda i: (inv[i][:3, :3], -inv[i][3, :3] @ np.linalg.inv(inv[i][:3, :3]))          # a joint at rest: turn (columns) and place
    ix = {b['name']: b['i'] for b in z.bones}; code = {joaat(b['name']): b['i'] for b in z.bones}
    moving = {ix[n]: m for n, m in world(z).items()}
    tracked = collections.Counter(code[h] for h, _, fmt in s.tracks if fmt in (0, 2)); assert all(tracked[i] == 2 for i in moving), ('the clip has no tracks for', [z.bones[i]['name'] for i in moving if tracked[i] != 2])
    now = {}
    def place(i):
        """a joint's turn and place per frame, its parents' movement included"""
        if i not in now:
            Rw, tw = W(i); par = z.bones[i]['parent']
            if i in moving: Rg, tg = moving[i]; now[i] = Rg @ Rw, Rg @ tw + tg
            elif par is None or tracked[i] == 2: now[i] = np.tile(Rw, (FRAMES, 1, 1)), np.tile(tw, (FRAMES, 1))          # held where it is
            else: (Rp, tp), (Rq, tq) = W(par), place(par); now[i] = Rq @ (Rp.T @ Rw), (Rq @ (Rp.T @ (tw - tp))) + tq
        return now[i]
    rot, pos = {}, {}
    for ti, (h, kind, fmt) in enumerate(s.tracks):
        if fmt not in (0, 2): continue
        i = code[h]; (Rn, tn), (Rp, tp) = place(i), place(z.bones[i]['parent'])
        if fmt == 0:
            q = Rotation.from_matrix(Rp.transpose(0, 2, 1) @ Rn).as_quat()
            for f in range(1, FRAMES):
                if q[f] @ q[f - 1] < 0: q[f] = -q[f]
            rot[ti] = q
        else: pos[ti] = np.einsum('fi,fij->fj', tn - tp, Rp)
    old = s.d[0x38:0x38 + (s.d[0x47] & 0x7f)].decode(); r = write_all(s, rot, pos, still=2e-5); rename(r, old, name); r = Clip(r.d, 0x3b80); R = read_all(r)
    e = max(np.abs(R[i] - v).max() for i, v in pos.items()); q = max(np.degrees(2 * np.arccos(np.clip(np.abs((R[i] * v).sum(1)), 0, 1))).max() for i, v in rot.items())
    first = max(np.linalg.norm(R[i][0] - (W(code[s.tracks[i][0]])[1] - W(z.bones[code[s.tracks[i][0]]]['parent'])[1]) @ W(z.bones[code[s.tracks[i][0]]]['parent'])[0]) for i in pos)
    print('written and read back: places within %.3f mm, turns within %.3f degrees, first frame %.3f mm off rest, %d bytes' % (1000 * e, q, 1000 * first, len(r.d))); open(out, 'wb').write(r.d)
PARTS = ROOT + '/mods/sl63/work/pkl/parts.pkl'
if __name__ == '__main__':
    if sys.argv[1] == 'preview': preview(sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4].split(',')])
    else: film(*sys.argv[2:5])
