"""Step 1 of the GT63: every piece of the BeamNG car in the Drafter's place, with its surface and joint.

  python -I mods/amg-gt63/src/gt63_parts.py <car.pkl from beamng.py> <out parts.pkl>
"""
import collections, json, os, pickle, sys; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/')
sys.path.insert(0, ROOT + '/src/car-tools')
import numpy as np
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
from zft import Zft
from crash_joints import places

DONOR = ROOT + '/mods/amg-gt63/work/donors/drafter'
# The mod's shapes are a little under the real car's size (wheelbase 2.59 m for 2.70): scaled up. BeamNG: front at -Y, left at +X
S = 1.045; AXLE_F, AXLE_R, HUB_Z = 1.44, -1.32, -0.172          # the Drafter's axles and hubs
MOVE = np.array([0, (AXLE_F + AXLE_R) / 2, HUB_Z - 0.351 * S]); TURN = np.array([-1., -1., 1.])
def game(v): return np.asarray(v, float) * TURN * S + MOVE
def gy(y): return -y * S + MOVE[1]          # a BeamNG y or z in the game's frame, to write places down
def gz(z): return z * S + MOVE[2]

# never seen, or the donor's own (suspension, wheels), or flat pictures
HIDE = ('wheel', 'tire', 'caliper', 'hub_', 'lowerarm', 'upperarm', 'tierod', 'steeringbox', 'swaybar', 'shock', 'spring', 'strut_', 'halfshaft', 'driveshaft', 'subframe', 'transmission', 'transfercase',
        'fueltank', 'radsupport', 'bumperbar', 'gauges_screen1_needle', 'gauges_screen1_symbols', 'headup', 'windshield_badge', 'windshield_int')
HIDE_ONE = ('diff', 'diff_F')          # by the whole name: 'diffuser_carbon' starts the same
PICTURE = ('intsymbs', 'intsymbs_static', 'extsymbs', 'stitches', 'euro4', 'steer_int_symbs', 'steersymbs')
CABIN = ('interior', 'steeringwheel', 'steeringcolumn', 'doorcard_', 'seat_', 'brake', 'gas', 'mirror_cab_in')

# material -> surface, outside and in the cabin
OUT = dict(paint='00', plastic='09', glossy_rough='09', silver_rough='1f', carbon='09', metal='1f', chrome='0b', ambiente='1f', carpet='31', heatshield='1f', engine_block='08', engine_etk='08', main='09', main2='08',
           darkred='30', etk_common_acc='09', circular_grille_alpha='09', leather_black='2c', glass='09', glass_int='09', blue='0b', darkblue='0b', brake='09', glossy_chmsl_bake='09')
IN = dict(plastic='2c', glossy_rough='2c', silver_rough='1f', carbon='2c', metal='1f', leather_black='2c', perfo_black='2f', alcantara_white='ba', alcantara_black='2c', carpet='31', fabric_belt='ba', int_net='2c',
          speakers_burmester='1f', pattern_dotted_int='2c', darkred='30', steer_knobs='1f', ambiente='1f', hazard='09', GPS='09', GPS_overlay='09', circular_grille_alpha='09', paint='00', glass_red='30')

def cabin_surface(mesh, mat):
    if mesh == 'steeringwheel' and mat in ('leather_black', 'alcantara_black', 'alcantara_white'): return 'b5'
    if mesh.startswith('seat_') and mat in ('leather_black',): return '2e'
    if mesh.startswith('seat_') and mat == 'alcantara_white': return '2f'
    if mesh == 'headliner' and mat.startswith('alcantara'): return '34'
    if mesh == 'dashboard' and mat == 'leather_black': return 'b4'
    return IN.get(mat, '2c')

def rim(q, a):
    """outermost points of a steering wheel and its axis -> middle, axis, up, radius. The lower side may be flat"""
    up = np.array([0, 0, 1.]) - a * a[2]; up /= np.linalg.norm(up); r = np.ptp(q[:, 0]) / 2; x = (q[:, 0].min() + q[:, 0].max()) / 2; h = (q @ up).max() - r; t = q[(q @ up) > h]; d = ((t @ a).min() + (t @ a).max()) / 2; return np.array([x, 0, 0]) + up * h + a * d, a, up, r
def ring(q):
    a = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][2]
    for _ in range(6): c, a, u, r = rim(q, a * np.sign(a[1])); d = q - c; e = np.linalg.norm(d - np.outer(d @ a, a), axis=1); f = q[(e > r * .90) & (np.abs(d @ a) < .035)]; a = np.linalg.svd(f - f.mean(0), full_matrices=False)[2][2]
    return rim(f, a * np.sign(a[1]))
def people(P, z, was):
    """seats, steering wheel and pedals where the Drafter's people sit, hold and step. -> parts, shift of the joint 'interior'"""
    from zft_write import Mesh
    ix = {b['name']: b['i'] for b in z.bones}; T = collections.defaultdict(list); want = ('seat_base_lf', 'seat_back_lf', 'steeringwheel', 'gas', 'brake')
    for g in z.lod[0]:
        try: m = Mesh.of(z, g)
        except Exception: continue
        for b in want:
            k = np.asarray(m.bone).ravel() == ix[b]
            if k.sum() > 8: T[b].append(m.pos[m.tris[k[m.tris].all(1)]])
    T = {k: np.concatenate(v) for k, v in T.items()}; mine = lambda *b: np.concatenate([p['pos'][p['tris']] for p in P if p['bone'] in b])
    def line(t, by, top, at, lim):          # the seat's surface in its middle: the highest or foremost spot at each place
        c = t.mean(1); mid = (c[:, 0].min() + c[:, 0].max()) / 2; c = c[(np.abs(c[:, 0] - mid) < .09) & lim(c)]; o = np.array([c[np.abs(c[:, by] - a) < .03][:, top].max() if (np.abs(c[:, by] - a) < .03).any() else np.nan for a in at]); return mid, o
    c0, a0, u0, r0 = ring(np.concatenate([p['pos'] for p in P if p['bone'] == 'steeringwheel' and p['tag'] == 'steeringwheel'])); c1, a1, u1, r1 = ring(T['steeringwheel'].reshape(-1, 3))
    Y = np.arange(-.05, .22, .03); S = np.array([0, -.18, 0.]); cush = lambda c: c[:, 2] < .05; xd, zd = line(T['seat_base_lf'], 1, 2, Y, cush); xm, zm = line(mine('seat_base_lf'), 1, 2, Y + S[1], cush); S[2] = np.clip(np.nanmedian(zm - zd), c0[2] - c1[2] - .03, c0[2] - c1[2] + .03); S[0] = xm - xd
    print('people: interior moves %s; the wheel goes from %s to %s, radius %.1f -> %.1f cm, turned %.1f degrees' % (S.round(3).tolist(), c0.round(3).tolist(), (c1 + S).round(3).tolist(), r0 * 100, r1 * 100, np.degrees(np.arccos(np.clip(a0 @ a1, -1, 1)))))
    A = np.array([[1., 0, 0], a0, u0]); B = np.array([[1., 0, 0], a1, u1]); A[2], B[2] = np.cross(A[0], A[1]), np.cross(B[0], B[1]); R = A.T @ B; k = r1 / r0; out = []
    # the backrest turns about its foot until it lies along theirs, as one sets a seat; then cushion and rest are bent the last bit
    Zs = np.arange(.12, .66, .06); foot = np.array([mine('seat_back_lf')[..., 1].max() - .10, -.03]); back = lambda c: c[:, 2] > .02; _, yd = line(T['seat_back_lf'], 2, 1, Zs, back); goal = yd + S[1]
    def turned(q, t): d = q - [0, *foot]; o = q.copy(); o[..., 1] = foot[0] + d[..., 1] * np.cos(t) - d[..., 2] * np.sin(t); o[..., 2] = foot[1] + d[..., 1] * np.sin(t) + d[..., 2] * np.cos(t); return o
    M = mine('seat_back_lf'); best = min((np.nanstd(line(turned(M, -t), 2, 1, Zs + S[2], back)[1] - goal), t) for t in np.radians(np.arange(-2, 24, 1.))); t = best[1]; _, y1 = line(turned(M, -t), 2, 1, Zs + S[2], back); off = np.nanmedian(goal - y1); rest = np.nan_to_num(goal - y1 - off).clip(-.03, .03); print('backrest: %.0f degrees more upright, %.1f cm forward, last bend up to %.1f cm' % (np.degrees(t), off * 100, np.abs(rest).max() * 100))
    fwd = np.nanmax(T['seat_base_lf'][..., 1]) + S[1] - mine('seat_base_lf')[..., 1].max(); fwd = float(np.clip(fwd, off - .02, off + .02)); Y2 = np.arange(-.12, .27, .03); _, z2 = line(T['seat_base_lf'], 1, 2, Y2, cush); _, z3 = line(mine('seat_base_lf'), 1, 2, Y2 + S[1] - fwd, cush); up = np.nan_to_num(z2 + S[2] - z3).clip(-.05, .05); print('cushion: %.1f cm forward, raised by %s cm along its length' % (fwd * 100, (up * 100).round(1).tolist()))
    # the straightened rest leaves a slit of 2 cm at its foot: the cushion's end is drawn back under it, as far as the game's own seat goes there
    UNDER = .075; e = mine('seat_base_lf'); e = e[(np.abs(e.mean(1)[:, 0] - xm) < .09) & (e.mean(1)[:, 2] > -.21)]; rear = e[..., 1].min() + fwd; print('cushion: ends at %.3f, drawn back by %.1f cm under the rest' % (rear, 100 * UNDER))
    for p in P:
        b = p['bone']; q, n = p['pos'], p['nrm']
        if b == 'steeringwheel': p = dict(p, pos=(q - c0) @ R * k + c1 + S, nrm=n @ R)
        elif b == 'steeringcolumn': p = dict(p, pos=q + (c1 + S - c0))
        elif b in ('gas', 'brake'): d = (T[b].reshape(-1, 3).min(0) + T[b].reshape(-1, 3).max(0)) / 2 + S - (mine(b).reshape(-1, 3).min(0) + mine(b).reshape(-1, 3).max(0)) / 2; p = dict(p, pos=q + [d[0] * .5, d[1], d[2] * .5])
        elif b.startswith('seat_back_'): o = turned(q, -t); o[:, 1] += off + np.interp(o[:, 2], Zs + S[2], rest); p = dict(p, pos=o, nrm=turned(n + [0, *foot], -t) - [0, *foot])
        elif b.startswith('seat_base_'): o = q + [0, fwd, 0]; o[:, 2] += np.interp(o[:, 1], Y2 + S[1], up) * np.clip((q[:, 2] + .25) / .12, 0, 1); o[:, 1] -= UNDER * np.clip((rear + .09 - o[:, 1]) / .09, 0, 1) ** 1.5 * np.clip((o[:, 2] + .24) / .03, 0, 1); p = dict(p, pos=o)
        out.append(p)
    P = out; print('left over between their seat and ours: cushion %.1f cm, rest %.1f cm' % (100 * np.nanmax(np.abs(line(mine2(P, 'seat_base_lf'), 1, 2, Y2[1:-2] + S[1], cush)[1] - z2[1:-2] - S[2])), 100 * np.nanmax(np.abs(line(mine2(P, 'seat_back_lf'), 2, 1, Zs + S[2], back)[1] - goal)))); return P, S
def mine2(P, b): return np.concatenate([p['pos'][p['tris']] for p in P if p['bone'] == b])
def front_sheet(v, n, c, rear):
    """the outer sheet of lamp glass. The mod's covers are closed shells: seen through two sheets, the game shows fog (build 02)"""
    d = np.c_[c[:, 0] * 1.2, c[:, 1] + 1.2, np.full(len(c), .1)] if rear else np.c_[c[:, 0], c[:, 1] - 1.3, np.full(len(c), .5)]; return (n.mean(1) * d).sum(1) > 0
def largest(v):
    """the piece with the most surface"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    u, i = np.unique(np.round(v.reshape(-1, 3) * 1e4).astype(int), axis=0, return_inverse=True); i = i.reshape(-1, 3); l = connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), shape=(len(u),) * 2), False)[1][i[:, 0]]
    return l == np.argmax(np.bincount(l, np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)))

def specks(v, n, least=9, wide=0):
    """without the pieces of fewer triangles than that: ribs of the red glass that stick out through the housing. wide: or smaller than that, in metres (raised lettering)"""
    _, i = np.unique(np.round(v.reshape(-1, 3) * 2e4).astype(int), axis=0, return_inverse=True); t = i.ravel().reshape(-1, 3); m = t.max() + 1
    l = connected_components(coo_matrix((np.ones(2 * len(t)), (t[:, [0, 1]].T.ravel(), t[:, [1, 2]].T.ravel())), (m, m)), False)[1][t[:, 0]]; k = np.bincount(l)[l] >= least; big = np.array([np.ptp(v[l == c].reshape(-1, 3), axis=0).max() >= wide for c in range(l.max() + 1)]); k &= big[l]; return v[k], n[k]
def slimmer(v, by=.72, ends=.94):
    """the light bars of the tail lamps a little smaller, each about its own middle and along its own curve: a rim of the chrome behind them shows"""
    _, i = np.unique(np.round(v.reshape(-1, 3) * 2e4).astype(int), axis=0, return_inverse=True); t = i.ravel().reshape(-1, 3); m = t.max() + 1; v = v.copy()
    l = connected_components(coo_matrix((np.ones(2 * len(t)), (t[:, [0, 1]].T.ravel(), t[:, [1, 2]].T.ravel())), (m, m)), False)[1][t[:, 0]]; print('light bars made slimmer:', l.max() + 1)
    for c in range(l.max() + 1):
        q = v[l == c].reshape(-1, 3); x0 = (q[:, 0].min() + q[:, 0].max()) / 2; f = lambda x: np.c_[np.ones(len(x)), x, x * x]; x = q[:, 0] - x0; mid = np.linalg.lstsq(f(x), q[:, 2], rcond=None)[0]; h = q[:, 2] - f(x) @ mid
        A = np.c_[f(x), h, h * x]; y = np.linalg.lstsq(A, q[:, 1], rcond=None)[0]; x2, h2 = x * ends, h * by; o = np.c_[x2 + x0, q[:, 1] + (np.c_[f(x2), h2, h2 * x2] - A) @ y, f(x2) @ mid + h2]; v[l == c] = o.reshape(-1, 3, 3)
    return v
def grid(o, right, up, w, h, uv, live, nx=12, ny=6):
    """a piece of a screen: its lower left corner, its two directions, metres, and the part of the picture (left, top, right, bottom)"""
    s, t = (x.ravel() for x in np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1))); n = np.cross(right, up); i = (np.arange(ny)[:, None] * (nx + 1) + np.arange(nx)).ravel(); a = i + nx + 1
    return dict(pos=o + np.outer(s * w, right) + np.outer(t * h, up), nrm=np.tile(n, (len(s), 1)), tris=np.r_[np.c_[i, i + 1, a + 1], np.c_[i, a + 1, a]], uv=np.c_[uv[0] + s * (uv[2] - uv[0]), uv[3] + t * (uv[1] - uv[3])], live=live)
def facing(v, t, n): f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]) @ n; return np.where((f < 0)[:, None], t[:, ::-1], t)
def screens(P):
    """The displays on the GT63's panes. They are two sheets: the printed one and, 1.4 mm before it, the live one, which the game itself draws needles, speed and gear on.
    The gauges: the mod's own AMG face, drawn as shapes in colours of the Drafter's picture, with the moving parts of the film vit_schutzen set into it (amg_face.py). Until build 19 they were the Drafter's dials, whose film
    draws a bright wedge behind each needle. The middle screen: the portrait picture is 384 x 688 points, the GT63's pane is squatter, so the radio's scale and the row of menus are left out"""
    x = np.array([1., 0, 0]); out = []; px = lambda *a: [v / 1024 for v in a]
    def pane(tag, lean):
        v = np.concatenate([p['pos'][p['tris']] for p in P if p['tag'] == tag]); f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); f /= np.linalg.norm(f, axis=1)[:, None] + 1e-12; n = f[np.argmax(np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1))]; n = n * -np.sign(n[1]); n[0] = 0; n /= np.linalg.norm(n)
        q = v[np.abs(f @ n) > .98].reshape(-1, 3); up = np.cross(n, x); d = (q @ n).max(); q = q[q @ n > d - .004]; return n, up, q[:, 0].min(), q[:, 0].max(), (q @ up).min(), (q @ up).max(), d
    n, up, l, r, b, t, d = pane('gauges_screen1', 0); F = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'gauges', 'amg_face.npz')); k = (r - l) * .985 / 1965; mid = np.array([1965 / 2, 720 / 2]); assert 720 * k < t - b
    print('gauges: pane %.1f x %.1f cm, the AMG face %.1f x %.1f' % (100 * (r - l), 100 * (t - b), 196500 * k, 72000 * k)); on = lambda q, gap: x * (l + r) / 2 + up * (b + t) / 2 + np.outer((q[:, 0] - mid[0]) * k, x) - np.outer((q[:, 1] - mid[1]) * k, up) + np.outer(d + gap, n)
    # the face in five layers, .06 mm apart, the live sheet with the game's needle and figures 1.4 mm before it
    for q, tr, uv, gap, live in ((F['pos'], F['tris'], F['uv'], .0010 + .00006 * F['layer'], False), (F['live_pos'], F['live_tris'], F['live_uv'], np.full(len(F['live_pos']), .0024), True)): out.append(dict(pos=on(q, gap), nrm=np.tile(n, (len(q), 1)), tris=facing(on(q, gap), tr, n), uv=uv, live=live))
    n, up, l, r, b, t, d = pane('gps_screen', 0)          # a bar with a button lies across it: the picture ends above, the row of signs goes into the strip below
    v = np.concatenate([p['pos'][p['tris']] for p in P if p['tag'] == 'dashboard']); c = v.mean(1); h = (v @ n).max(1) - d; bar = v[(np.abs(c[:, 0]) < r) & (h > .0005) & (h < .004) & (c @ up > b) & (c @ up < t)] @ up; low, high = bar.min(), bar.max(); assert b < low < high < (b + t) / 2
    rows, last = [(336, 570), (650, 834)], (988, 1016); k = min((r - l - .008) / 384, (t - .004 - high - .001) / sum(q - p for p, q in rows)); w = 384 * k; print('middle screen: pane %.1f x %.1f cm, bar %.1f to %.1f cm up, picture %.1f x %.1f' % (100 * (r - l), 100 * (t - b), 100 * (low - b), 100 * (high - b), 100 * w, 100 * k * sum(q - p for p, q in rows)))
    z = t - .004; place = lambda z, p, q: out.append(grid(x * ((l + r) / 2 - w / 2) + up * z + n * (d + .0010), x, up, w, (q - p) * k, px(640, p, 1024, q), False))
    for p, q in rows: z -= (q - p) * k; place(z, p, q)
    assert (last[1] - last[0]) * k < low - b; place((b + low) / 2 - (last[1] - last[0]) * k / 2, *last)
    return out
def ambient(P):
    """The ambient light as Mercedes has it: what shines is behind the trim, one sees the light and not the strip (the author, 28 December 2026; build 13 had bright bars on the trim). Of the mod's own strips stays what nobody
    in the seats can see: they lie under the edges, like the light guides of the real car. The light itself comes from LIGHTS in gt63_build.py, also that of the vents: glowing walls in their throats (build 14) were white discs"""
    from gt63_shape import near_views
    v = np.concatenate([p['pos'][p['tris']] for p in P]); own = np.repeat(np.arange(len(P)), [len(p['tris']) for p in P]); solid = np.array([p['kind'] not in ('glass', 'lamp_glass') and p['bone'] != 'steeringwheel' for p in P])[own]          # the wheel turns: not in the way
    seen = near_views(v, solid, np.array([[x, y, z] for x in (-.44, -.36, -.28, .37) for y, z in ((-.45, .52), (-.30, .46), (-.15, .52), (-.30, .58))] + [[0, -.2, .55], [0, -.35, .45]]), 2600) > 0; before = after = 0
    for i, p in enumerate(P):
        if p['tag'] != 'ambient' or p['pos'][:, 2].max() < -.1: continue          # the lettering in the door sills is meant to be seen
        t = p['tris']; j = np.unique(np.round(p['pos'] * 2e3).astype(int), axis=0, return_inverse=True)[1].ravel(); bad = seen[own == i]; mark = np.zeros(j.max() + 1, bool); mark[j[t[bad]].ravel()] = True; k = ~mark[j[t]].any(1); before += len(t); after += k.sum(); p['tris'] = t[k]
    P[:] = [p for p in P if len(p['tris'])]; print('light strips: %d triangles, %d of them hidden from the seats and kept' % (before, after))
def backrests(B):
    """(shape, material) -> which triangles of a front seat are the backrest. The mod's seat is two shells that only touch, backrest (its foot reaches down to 18 cm below 0) and cushion (nowhere above -4 cm): whole pieces
    go to the one or the other. Until build 20 everything above -3 cm was the backrest: a saw-tooth cut through its foot, which gaped as soon as rest and cushion were moved to the game's people (seen 28 December 2026)"""
    out = {}
    for mesh in {p['mesh'] for p in B if p['mesh'].replace('amggt_', '').startswith('seat_F')}:
        L = [p for p in B if p['mesh'] == mesh]; assert len({p['mat'] for p in L}) == len(L); v = np.concatenate([game(p['pos']) for p in L]); u, i = np.unique(np.round(v.reshape(-1, 3) * 1e4).astype(int), axis=0, return_inverse=True); i = i.reshape(-1, 3)
        k = connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), shape=(len(u),) * 2), False)[1][i[:, 0]]; top = np.full(k.max() + 1, -9.); np.maximum.at(top, k, v[..., 2].max(1)); a = 0
        assert not ((top > -.038) & (top < -.03)).any(), 'neither cushion nor backrest'; print('seat', mesh, len(set(k)), 'pieces, backrest', int((top[k] > -.034).sum()), 'triangles, cushion', int((top[k] <= -.034).sum()))
        for p in L: out[mesh, p['mat']] = top[k[a:a + len(p['pos'])]] > -.034; a += len(p['pos'])
    return out
def new_screens(old, new):
    """only the screens again, in a finished .pkl:  gt63_parts.py --screens <in.pkl> <out.pkl>"""
    D = pickle.load(open(old, 'rb')); D['screens'] = screens(D['parts']); pickle.dump(D, open(new, 'wb')); print([(len(p['pos']), len(p['tris']), 'live' if p['live'] else 'printed') for p in D['screens']])
def main():
    if sys.argv[1] == '--screens': return new_screens(*sys.argv[2:4])
    src, out = sys.argv[1:3]; B = pickle.load(open(src, 'rb')); P = []; lamps = collections.defaultdict(list); left_out = collections.Counter(); seen = set()
    def put(kind, surf, bone, v, n, tag):
        """v, n: (triangles x 3 x 3) in the game's frame"""
        if not len(v): return
        q = v.reshape(-1, 3); t = np.arange(len(q)).reshape(-1, 3); P.append(dict(kind=kind, surf=surf, bone=bone, pos=q, nrm=n.reshape(-1, 3), tris=t, tag=tag))
    def emit(joint, v, n, tag): put('emit', 'ff', joint, v, n, tag); lamps[joint].append(v.reshape(-1, 3))
    rests = backrests(B)
    for p in B:
        m = p['mesh'].replace('amggt_', ''); mat = p['mat'].replace('amggt_', '')
        if m.startswith(HIDE) or m in HIDE_ONE or mat in PICTURE or m.endswith('_int'): left_out[m] += len(p['pos']); continue
        if m == 'bumper_F' and mat == 'glass': left_out[m] += len(p['pos']); continue          # the clear cover over the star: as black plastic it hid the star
        v = game(p['pos']); f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); l = np.linalg.norm(f, axis=1); ok = l > 1e-10; v, f, l = v[ok], f[ok], l[ok]
        if not len(v): continue
        key = (p['mesh'], p['mat'], len(v), round(float(v.sum()), 2))
        if key in seen: continue
        seen.add(key)
        if p['nrm'] is None: n = np.repeat((f / l[:, None])[:, None], 3, 1)
        else: n = p['nrm'][ok] * TURN; n = n / (np.linalg.norm(n, axis=2)[:, :, None] + 1e-12)
        flip = (f[:, None] * n).sum((1, 2)) < 0; v[flip] = v[flip][:, ::-1]; n[flip] = n[flip][:, ::-1]          # a triangle's front is where its normals point
        c = v.mean(1); sd = 'l' if c[:, 0].mean() < 0 else 'r'; side = 'dside' if sd == 'l' else 'pside'
        def parts(mask): return v[mask], n[mask]
        def by_side(mask_ok=None):
            for s, k in (('l', c[:, 0] < 0), ('r', c[:, 0] >= 0)):
                if mask_ok is not None: k = k & mask_ok
                if k.any(): yield s, v[k], n[k]
        def trim(bone, surf=None):
            s = surf or OUT.get(mat, '09'); put('paint' if s == '00' else 'trim', s, bone, v, n, m)
        def cabin(bone, surf=None):
            s = surf or cabin_surface(m, mat); put('paint' if s == '00' else 'cabin', s, bone, v, n, m)

        # ---- the light strips of the cabin. On the lamps of the door cards and of the rear cabin light, which become the ambient light of the game's own cars (lamps_off.py): with the doors they swing along.
        # Without points of light: the Schutzen's have none, and hundreds would not fit the list
        if mat == 'ambiente' and not m.startswith('door_'):
            for s, a, b in by_side() if m.startswith(('doorpanel', 'armrest')) else [('', v, n)]: put('emit', 'ff', f'doorlight_{s}f' if s else 'int_fixlight1', a, b, 'ambient')
        # ---- glass
        elif m == 'windshield': put('glass', '', 'windscreen', v, n, m)
        elif m.startswith('doorglass_'): put('glass', '', f'window_{sd}f', v, n, m)
        elif m.startswith('sideglass_'): put('glass', '', f'window_{sd}r', v, n, m)
        elif m == 'backlight':
            if mat == 'glass': put('glass', 'windscreen_r', 'boot', v, n, m)          # on the hatch, with the window number of the Drafter's rear window
            else: trim('boot')
        # ---- lamps
        elif m.startswith('headlightglass_'):          # the cover alone; the small lenses inside would be more fog
            k = largest(v) & front_sheet(v, n, c, False); v, n = parts(k); put('lamp_glass', (2, 4), f'headlight_{sd}_glass', v, n, m)
        elif m.startswith('headlight_'):
            case = f'headlightcase_{sd}f'
            if mat in ('lowhigh_F', 'fog_F'): emit(f'headlight_{sd}', v, n, m)
            elif mat == 'high_F': emit(f'headlight_hi_{sd}', v, n, m)
            elif mat.startswith('drl_'): emit(f'drlight_{sd}f', v, n, m)
            else: put('lamp', {'silver_rough': '17', 'lighttexture': '17', 'blue': '0b', 'darkblue': '0b'}.get(mat, '09'), case, v, n, m)
        elif m == 'taillightglass':          # the mod has every tail lamp piece on the body. The Drafter's middle lamp rides on the boot lid, so all of it goes to the two outer joints, which the same jobs light
            red = mat == 'glass_red'
            if red: v, n = specks(v, n); c = v.mean(1)
            k = front_sheet(v, n, c, True); v, n = parts(k); c = c[k]
            for s, a, b in by_side(): put('lamp_glass', (14 if red else 2, 5), f'taillight_{s}_glass', a, b, m)
        elif m == 'taillight':
            if mat.startswith('signal') and mat.endswith('bake'): v, n = specks(v, n, wide=.030); put('lamp', '17', 'bodyshell', v, n, m)          # the trough around the blinker: a picture of light in the mod, not a light. All of it glowed up to build 10
            elif mat.startswith('signal'):
                for s, a, b in by_side(): emit(f'indicator_{s}r', a, b, m)
            elif mat == 'runbrake':
                put('lamp', '0b', 'bodyshell', v - n * .0015, n, m); v = slimmer(v); c = v.mean(1)          # chrome behind the red glass, as in the game's own lamps
                hi = c[:, 2] > np.median(c[:, 2])
                for s, a, b in by_side(hi): emit(f'brakelight_{s}', a, b, m)
                for s, a, b in by_side(~hi): emit(f'taillight_{s}', a, b, m)
            elif mat == 'reverse':          # the Drafter has reversing lamps only on the boot lid: the lens that lights goes there, and a second one 2 mm behind it stays on the body
                for s, a, b in by_side(): emit('reversinglight_m' if s == 'l' else 'reversinglight_m1', a, b, m)
                put('lamp', '17', 'bodyshell', v + [0, .002, 0], n, m)
            elif mat == 'reflector_red': put('lamp', '0b', 'bodyshell', v - n * .0015, n, m)          # its red is the same piece in taillightglass, this is what shines behind it
            else: put('lamp', {'silver_rough': '82', 'reverse_bake': '17'}.get(mat, '07'), 'bodyshell', v, n, m)          # 07: deep black gloss. 09 is a lighter grey and looked like plastic
        # ---- the hatch and what is on it
        elif m.startswith('tailgate') or m.startswith('spoiler'):
            if mat == 'brake':          # the third brake light: its thin bar glows, a red lens before it gives the colour (a lit layer is neutral). Not in `lamps`: the joint's place is the lamp below
                for s, a, b in by_side(): put('emit', 'ff', f'brakelight_{s}', a, b, 'chmsl'); put('lamp_glass', (14, 5), 'bodyshell', a + [0, -.003, .0005], b, 'chmsl')
            elif mat == 'glossy_chmsl_bake': trim('boot', '09')          # its housing. Until build 08 all of it glowed, 1,400 cm2
            elif mat == 'carpet': put('cabin', '31', 'boot', v, n, m)
            else: trim('boot', {'silver_rough': '1f'}.get(mat))
        elif m == 'hood': trim('bonnet_mesh')
        elif m.startswith(('fender_', 'fenderbadge_')): trim(f'wing_{sd}f')
        elif m.startswith(('bumper_F', 'grille_', 'trim_F')): trim('bumper_f')
        elif m.startswith(('bumper_R', 'diffuser', 'trim_R', 'exhausttips')):
            if mat in ('glass_red', 'reflector_red'): put('lamp_glass', (14, 5), 'bumper_r', v, n, m)
            elif mat in ('glass', 'lowhigh_F'): trim('bumper_r', '17')
            else: trim('bumper_r', '0f' if m.startswith('exhausttips') and mat == 'silver_rough' else None)
        elif m.startswith('sideskirts'): trim('sills')
        elif m.startswith('mirror_'):
            if mat.startswith('signal'): emit(f'indicator_{sd}m', v, n, m)
            elif mat == 'mirror': trim(f'mirrorglass_{sd}', '22')
            else: trim(f'mirror_{sd}')
        elif m.startswith('door_'):
            if mat == 'ambiente': cabin(f'doorcard_{side}_f')
            else: trim(f'door_{side}_f')
        elif m.startswith(('doorpanel_', 'armrest_F')):
            sd = 'l' if c[:, 0].mean() < 0 else 'r'; cabin(f'doorcard_{"dside" if sd == "l" else "pside"}_f', '2e' if mat == 'alcantara_white' else None)
        elif m == 'steeringwheel' or m.startswith('steeringwheel_'): cabin('steeringwheel')
        elif m == 'signalstalk': cabin('steeringcolumn')
        elif m == 'brakepedal': cabin('brake', '1f' if mat == 'silver_rough' else '09')
        elif m == 'gaspedal': cabin('gas', '1f' if mat == 'silver_rough' else '09')
        elif m.startswith('seat_F'):
            back = rests[p['mesh'], p['mat']][ok]
            surf = cabin_surface(m, mat)
            if back.any(): put('cabin', surf, f'seat_back_{sd}f', *parts(back), 'seats')
            if (~back).any(): put('cabin', surf, f'seat_base_{sd}f', *parts(~back), 'seats')
        elif m in ('headliner',):
            if mat == 'glass': continue
            if mat == 'mirror': put('trim', 'ab', 'mirror', v, n, m)
            elif mat.startswith('domelight'): emit('interiorlight', v, n, m)
            else: cabin('interior')
        elif m.startswith('gauges_screen'): cabin('interior', '09')          # the instrument screen: a plain black pane
        elif m.startswith(('interior', 'dashboard', 'center_console', 'air_vents', 'gps_screen')): cabin('interior')
        elif m in ('body', 'roof'):
            if mat == 'ambiente': cabin('interior')
            else: trim('bodyshell')
        else: trim('chassis')          # engine, engine bay, intake, exhaust, floor

    at = lambda j: np.concatenate(lamps[j]).mean(0)
    z = Zft(DONOR + '/drafter_hi.zft', json.load(open(DONOR + '/donor.json'))['virt'][1]); W = places(z); ix = {b['name']: b['i'] for b in z.bones}; was = lambda j: W[ix[j]].copy()
    all_of = lambda f: np.concatenate([p['pos'] for p in P if f(p)])
    # ---- where the joints have to go
    # The game writes the places of the 'mover' joints itself as soon as somebody sits there, with the donor's numbers (R8, r8_seats.py): a shift
    # given to them is lost, and the driver sat 30 cm off in build 02. So the joint above them moves, and wheel, seats and pedals of ours go
    # where the Drafter's people expect them
    P, SHIFT = people(P, z, was)
    move = [('sus_dw_modern_car_lf', (0, gy(-1.295) - AXLE_F, 0)), ('sus_dw_modern_car_rf', (0, gy(-1.295) - AXLE_F, 0)), ('sus_spring_std_lr', (0, gy(1.2936) - AXLE_R, 0)), ('sus_spring_std_rr', (0, gy(1.2936) - AXLE_R, 0)),          # the wheels' last places: PLACE in gt63_build.py
            ('interior', SHIFT),
            ('door_droop_dside_f', (0, gy(-0.58) - was('door_dside_f')[1] + .02, 0)), ('door_droop_pside_f', (0, gy(-0.58) - was('door_pside_f')[1] + .02, 0))]
    move += [(f'wiper_{k}_{s}f_parent', (0, -.28, -.05)) for k in ('arm', 'blade') for s in 'lr']
    to = {'boot': np.array([0, gy(0.93), gz(1.25)]), 'bonnet': np.array([0, gy(-0.55), gz(0.88)])}
    for j in ('dials', 'handbrake_mover', 'int_fixlight1', 'interiorlight', 'mirror_mount', 'mod_plaque_attach', 'shifter_head', 'sunvisor_l_mover', 'sunvisor_r_mover'): to[j] = was(j)          # hang on 'interior' too, and stay
    for j in lamps:
        if j in ix and j != 'interiorlight': to[j] = at(j)
    # The light itself sits on the joint. In the middle of the lamp its near surroundings throw no shadow, and a fifth of the beam lit the bumper from inside, seen through the grille. Low beam
    # behind the glass of the outer lens, where the Drafter has it too, high beam behind that of the inner ones
    for s, x in (('l', -1), ('r', 1)): to[f'headlight_{s}'] = np.array([x * .77, 2.085, .12]); to[f'headlight_hi_{s}'] = np.array([x * .70, 2.13, .11])
    for s, x in (('l', -1), ('r', 1)): to[f'mirror_{s}'] = np.array([x * .87, gy(-0.17), gz(0.93)])
    # the number plates: the rear one in the bumper's recess (it hangs on the boot lid in this skeleton), the front one clear of the grille
    to['plate_r'] = np.array([0, -2.263, 0.012]); to['plate_f'] = np.array([0, 2.415, -0.17])
    for j in ('platelight', 'platelight1'): to[j] = was(j) - was('plate_r') + to['plate_r']
    tips = all_of(lambda p: p['tag'].startswith('exhausttips'))
    for j in ('exhaust', 'exhaust_2', 'exhaust_3', 'exhaust_4'):
        x = 1 if was(j)[0] > 0 else -1; q = tips[tips[:, 0] * x > 0]; to[j] = (q.min(0) + q.max(0)) / 2
    # joints for the lights of the cabin, see LIGHTS in gt63_build.py. The last one is that of the middle tail lamp, which the GT63 doesn't have
    for s, x in (('l', -1), ('r', 1)): to[f'doorlight_{s}f'] = np.array([x * .63, -.17, .245])
    to['int_fixlight1'] = np.array([0, .04, .19]); to['taillight_m'] = np.array([0, .275, .262]); ambient(P)
    rear = all_of(lambda p: p['bone'] == 'bumper_r'); front = all_of(lambda p: p['bone'] == 'bumper_f')
    print('rear end y %.3f, front end y %.3f' % (rear[:, 1].min(), front[:, 1].max()))
    pickle.dump(dict(parts=P, screens=screens(P), move=[(a, np.asarray(b, float)) for a, b in move], to=to, lamps={k: np.concatenate(v) for k, v in lamps.items()}), open(out, 'wb'))
    t = collections.Counter(); b = collections.Counter()
    for p in P: t[p['kind']] += len(p['tris']); b[p['bone']] += len(p['tris'])
    print('triangles', dict(t), sum(t.values())); print('joints', dict(b.most_common())); print('left out', sum(left_out.values()))
    print('joints the Drafter lacks:', sorted({p['bone'] for p in P if p['bone'] not in ix}))
    A = np.concatenate([p['pos'] for p in P]); print('box', A.min(0).round(3).tolist(), A.max(0).round(3).tolist())
    print('lamps', {k: at(k).round(2).tolist() for k in lamps})
if __name__ == '__main__': main()
