"""Step 2 of the GT63: write the three models on the Drafter's, and lamps.json for make_addon.py.

  python -I mods/amg-gt63/src/gt63_build.py <parts.pkl> <out folder> [name] [--full]

--full: every triangle of the BeamNG car in the near model and the first level of the middle one, nothing thinned and nothing left out because it can't
be seen (920,000 for 352,000). Only what is far away is lighter. For that the donor's nearly empty meshes are used too, see FULL.

Like the starter kit's build_car.py (meshes picked by what they show), with what r8_build.py adds: moved joints, dent zones, lighter models.
"""
import collections, hashlib, json, os, pickle, struct, sys; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/')
sys.path.insert(0, ROOT + '/src/car-tools')
import numpy as np; from scipy.spatial import cKDTree
import r8_grain, r8_scratch
from zft import Zft, decode
from zft_write import Mesh, Writer, block_list, index_blob, morton, rigid, relief
from crash_joints import families, follow, places, stiff, table
from r8_build import look, thinner, weld, groups, cage_of, strips, move_bones
from joint_names import lost, sort
from hinges import opens, rehang, solid, tough, wheels; from lamps_off import area, forget
import zones
from gt63_shape import round_off, visible

DONOR = ROOT + '/mods/amg-gt63/work/donors/drafter'
BODY, GLASS, LAMP, GLOW = (0x4aa38282, 0x476ac73a), (0xfa9cc069,), (0x389206d1,), (0x29648098,)
MOST_V, MOST_T = 50000, 55000
KEEP = ('sus_', 'hub_', 'spacer_', 'steer_male', 'steer_female', 'camber', 'caliper', 'brakedisc', 'wheel_', 'shock_', 'link_', 'driveshaft', 'drive_shaft', 'spacer', 'deform_skinbone_00', 'CMN_', 'wiper_')
# triangles to keep, for each group of parts. Together about 350,000: the game's largest car has 340,000, and seven meshes of 50,000 points take no more
ENGINE = None          # the number of the joint 'chassis'. Build 02 compared it with the name, so the engine bay shared the 42,000 triangles of the body's trim
BUDGET = dict(steeringwheel=14000, cabin=72000, engine=54000, head=18000, tail=17000, shell=46000, outside=34000, paint=10 ** 6, glass=10 ** 6, frame=10 ** 6)
# the trim one looks at all the time: roof, window frames, skirts, mirrors, wing. Not to be thinned along with grilles and brackets (the roof of build 02 was)
SHELL = ('roof', 'body', 'door_', 'tailgate', 'sideskirts', 'fender', 'mirror_', 'backlight', 'spoiler', 'diffuser', 'exhausttips')
def shell(p): return p['kind'] == 'trim' and p['tag'].startswith(SHELL)
# A model has three sections: 0 lamps, glass and seats, 1 the outside, 2 the inside (cabin, engine, underside). The game leaves section 2 out when
# it holds the inside for hidden. Build 03 had the hatch's paint, the wing and the front bumper's paint spill over into it: gone at some angles.
# And materials are for something: 0 paint, 1 trim and metal, 5 cabin. The rear bumper's paint had landed on 5 and shone wrong.
CLASS = {0: 0, 1: 1, 5: 5, 25: 0, 26: 1, 29: 5}          # material -> what it is for; from 25 on those of the middle model's second level
SAME = {7: 0, 9: 1, 31: 0, 33: 1}          # section 1's nearly empty meshes take the paint's and the trim's material: same shader, same layout, other pictures
# The whole car needs 16 meshes of 60,000 triangles. The Drafter has them: those with the body's shader and some screws in them. {section: {material: the one it takes}}.
# Some of them hold one joint only: engine bay, steering wheel. Points, triangles and the groups' lists of points are counted in 16 bits; 50,000 points and 55,000 triangles are the most seen in the game so far
FULL = '--full' in sys.argv
if FULL: sys.argv.remove('--full')
FILL = {1: {2: 1, 6: 1, 7: 0, 8: 1, 9: 1}, 2: {0: 5, 6: 5, 7: 5, 8: 5, 11: 1, 12: 1}}; FULL_V, FULL_T, FULL_REFS = 57000, 62000, 65000
INSIDE = ('interior', 'steering', 'gas', 'brake', 'chassis', 'doorcard_', 'seat_', 'mirror')
def is_inside(bone): return bone.startswith(INSIDE) and not bone.startswith(('brakelight', 'mirror_', 'mirrorglass_'))
def homes(kind, bone):
    """(section, class) in the order to try"""
    if bone.startswith('seat_'): return [(0, 5), (2, 5)]
    if is_inside(bone): return [(2, 5), (0, 5), (2, 1)] if kind == 'cabin' else [(2, 1), (2, 0), (0, 1)]
    return [(1, 0)] if kind == 'paint' else [(1, 1), (0, 1)]
# Lamp glass comes in two kinds with the same shader: clear for the covers, frosted for the small light guides inside. The clear one is told by its picture.
# Build 02 and 03 took the biggest mesh, the frosted one: fog. The spot on the sheet is that of the Drafter's own covers, front (4) and rear (5)
CLEAR = 0xc8e8c282, 0xdfd1daf8b106d06a
SPOT = {4: {26: (106, 0, 128, 0), 28: (.275, .331), 29: (1.138, .746), 30: (-.923, .824), 31: (0, 1)}, 5: {26: (109, 0, 128, 0), 28: (.274, .328), 29: (1.176, .863), 30: (-.44, .028), 31: (0, 1)}}
def cover(surf): return {24: (63, 255, surf[1], 255), 25: (surf[0], 0, 0, 0), **SPOT[surf[1]]}
def group_of(p):
    if p['kind'] == 'frame': return 'frame'
    if p.get('shell'): return 'shell'
    b, t = p['bone'], p['tag']
    if p['kind'] == 'glass': return 'glass'
    if p['kind'] == 'paint': return 'paint'
    if t.startswith('steeringwheel'): return 'steeringwheel'
    if p['kind'] == 'cabin': return 'cabin'
    if t.startswith('headlight'): return 'head'
    if t.startswith('taillight'): return 'tail'
    if b == ENGINE: return 'engine'
    return 'outside'
def number(bone, c, hard=False):
    """the panel's number for scratches, as on the Drafter (read from its models, 28 December 2026; the Comet's differ). None: no outside panel"""
    x, y, z = c.T; r = x > 0; w = np.where
    if bone == 'bonnet_mesh': return w(r, 1, 0)
    if bone == 'boot': return w(z > .37, w(r, 7, 6), w(r, 9, 8))
    if bone == 'bumper_f': return w(r, 13, 12)
    if bone == 'bumper_r': return w(r, 19, 18)
    if bone in ('door_dside_f', 'door_pside_f'): return np.full(len(c), 24 if bone == 'door_dside_f' else 32)
    if bone == 'sills': return w(r, 60, 58)
    if bone in ('wing_lf', 'wing_rf'): return np.full(len(c), 83 if bone == 'wing_lf' else 87)
    if bone in ('mirror_l', 'mirror_r'): return np.full(len(c), 91 if bone == 'mirror_l' else 92)
    if bone == 'bodyshell': return w((y > .2) & (z > .42), 67, w((z > .52) | (z > .42) & (y > -.9), w(r, 57, 50), w(r, 77, 71)))
PANELS = 'bonnet_mesh', 'boot', 'bumper_f', 'bumper_r', 'door_dside_f', 'door_pside_f', 'sills', 'wing_lf', 'wing_rf', 'mirror_l', 'mirror_r', 'bodyshell'
def scratches(parts, stock):
    """a place of its own for every painted panel on the scratch sheet (slot 30), see r8_scratch.py"""
    r8_scratch.number = number; full = {}
    for p in groups([p for p in parts if p['kind'] == 'paint' and p['bone'] in PANELS]): full.setdefault(p['bone'], []).append(p)
    assert all(len(v) == 1 for v in full.values()); near = [(p['pos'], p['tris']) for p in parts if p['kind'] not in ('glass', 'lamp_glass')]
    o = r8_scratch.Sheet30([(b, False, p['pos'], p['nrm'], p['tris']) for b, (p,) in full.items()], {False: near, True: near}, stock)
    for v in range(6):          # no panel of the Drafter faces that way: a plain spot of the splash sheet
        if not any(k[1] == v for k in o.like): o.like[-1, v] = np.array([[0, 0], [0, 0], [.416, .749]]), np.zeros(3), 0.
    return o
def kept(name, z, b):
    """the Drafter's own shapes that stay: what hangs in the wheel arches, and the wipers"""
    while b is not None:
        n = z.bones[b]['name']
        if n.startswith(('sus_', 'wiper_')) or n == 'suspension_subframe': return True
        b = z.bones[b]['parent']
    return False

class Dents:
    """slot 33 of a new point: the zone of the donor's nearest point on the same panel, and the point's place in it.

    A point with a zone goes where the zone's corners go and nowhere else: a lid opens because its zones are carried by the lid's joint. So a panel
    that moves takes only zones of its own, and points outside them are stored as rigid: those follow the joint itself. Build 02 pressed them to the
    zone's edge (the hatch folded in a V, its front end floating), build 03 and 04 gave lids and mirrors the body's zones (they stayed shut)"""
    MOVES = 'bonnet', 'boot', 'door_dside_f', 'door_pside_f', 'seat_base_', 'seat_recline_', 'steeringwheel'          # joints that move while the car is whole
    PRESS = .02          # how far outside a zone (in zone lengths) a single-zone panel may reach before it is rigid as a whole
    NEAR = .002          # metres a point of a moving panel may lie off its place in the zone
    BREAKS = 'bumper_f', 'bumper_r'          # they come off in a crash: on the body's zones they could not. Front wings and skirts were here from build 08 to 22, see BODYWORK
    LOOSE = .040         # metres a point of such a panel may lie outside its zones and still bend with them; farther ones follow the joint
    def __init__(s, z, hard, far):
        s.cells = cage_of(z); s.hard = hard; s.car = {}
        J, N, Z, nn, nz = table(far); N = np.frombuffer(far.d, '<f4', 3 * nn, N).reshape(-1, 3).astype(float); Z = np.frombuffer(far.d, '<u2', 16 * nz, Z).reshape(-1, 16)[:, :8].astype(int); bits = np.array([[k >> 2 & 1, k >> 1 & 1, k & 1] for k in range(8)], float)
        for q in families(Z)[0]: s.car[q] = np.linalg.lstsq(np.c_[N[Z[q]], np.ones(8)], bits, rcond=None)[0]          # the 30 zones that fill the whole car; the body itself uses them
        s.breaks = {b['i'] for b in z.bones if b['name'] in s.BREAKS}; s.told = {}; s.whole = set(); s.loose = collections.Counter(); s.moves = set()
        for b in z.bones:
            i = b['i']
            while i is not None:
                if z.bones[i]['name'].startswith(s.MOVES): s.moves.add(b['i'])
                i = z.bones[i]['parent']
        s.fam = families(Z); s.stiff = set(); s.N, s.Z = N, Z
        P, Z, B = [], [], []
        for g in z.lod[0]:
            m = Mesh.of(z, g)
            if 33 not in m.raw or len(m.pos) < 9: continue
            P.append(m.pos); Z.append(m.raw[33].copy().view('<u2').reshape(-1, 4)[:, 0]); B.append(m.bone)
        P, Z, B = np.concatenate(P), np.concatenate(Z), np.concatenate(B); soft = (Z < 0x8000) & np.isin(Z, list(s.cells))
        s.all = cKDTree(P[soft]), Z[soft]; s.bone = {}
        for b in np.unique(B):
            k = B == b
            if (k & soft).sum() > 20 and (k & soft).sum() > .5 * k.sum(): s.bone[int(b)] = cKDTree(P[k & soft]), Z[k & soft]
            elif (k & ~soft).sum() > 20: s.bone[int(b)] = None          # the donor keeps this joint's points rigid
    def solve(s, q, ids):
        """(zone, its three coordinates, how far off) for each point, from the zone's real corners: the zones are skewed, a straight fit is up to 7 cm out"""
        bz, bu, bo = np.zeros(len(q), int), np.zeros((len(q), 3)), np.full(len(q), np.inf); bit = np.array([[k >> 2 & 1, k >> 1 & 1, k & 1] for k in range(8)])
        for i in ids:
            c = s.N[s.Z[int(i)]]; u = np.full((len(q), 3), .5); W = lambda u: np.prod(np.where(bit[None], u[:, None], 1 - u[:, None]), 2)
            for _ in range(12):
                J = np.stack([(W(np.where(np.arange(3) == a, 1., u)) - W(np.where(np.arange(3) == a, 0., u))) @ c for a in range(3)], 2); d = np.linalg.solve(J + 1e-9 * np.eye(3), (q - W(u) @ c)[:, :, None])[:, :, 0]; u = np.clip(u + d, -1, 2)
            u = np.clip(u, 0, 1); off = np.linalg.norm(W(u) @ c - q, axis=1); k = off < bo; bz[k], bu[k], bo[k] = int(i), u[k], off[k]
        return bz, bu, bo
    def plan(s, P):
        """one decision for a whole panel, or it would tear. A panel that reaches out of the donor's zones for it (the hatch: two thirds of its points,
        up to 8 zones away) takes those of the whole car. Build 02 pressed such points to the zone's edge: after a knock the lid folded up"""
        A = collections.defaultdict(list); [A[p['bone']].append(p['pos']) for p in P]
        for b, q in A.items():
            q = np.concatenate(q); near = s.bone.get(b, s.all)
            if near is None or s.hard[b]: continue
            h = np.c_[q, np.ones(len(q))]; zone = near[1][near[0].query(q)[1]]; off = np.zeros(len(q))
            for i in np.unique(zone): j = zone == i; off[j] = np.abs(h[j] @ s.cells[int(i)] - .5).max(1) - .5
            if b in s.moves:
                f = s.fam[collections.Counter(zone.tolist()).most_common(1)[0][0]]
                if len(f) == 1 and (s.solve(q[::max(1, len(q) // 2000)], f)[2] > s.NEAR).mean() > .03: s.stiff.add(b)          # mirrors and seats have a single zone: all or nothing
            elif b not in s.breaks and ((off > .25).mean() > .03 or off.max() > .75): s.whole.add(b)
    def __call__(s, pos, bone):
        r = rigid(pos, bone)
        for b in np.unique(bone).tolist():
            k = bone == b; near = s.bone.get(b, s.all)
            if near is None or s.hard[b] or b in s.stiff: continue
            q = pos[k]; h = np.c_[q, np.ones(len(q))]; zone = near[1][near[0].query(q)[1]]; o = r[k].copy(); cell = {int(i): s.cells[int(i)] for i in np.unique(zone)}
            if b in s.whole:
                U = np.stack([np.abs(h @ c - .5).max(1) for c in s.car.values()], 1); ids = np.array(list(s.car)); zone = ids[U.argmin(1)]; cell = {int(i): s.car[int(i)] for i in np.unique(zone)}; s.told[b] = max(s.told.get(b, 0), float(U.min(1).max() - .5))
            if b in s.moves or b in s.breaks:
                z_, u, off = s.solve(q, s.fam[collections.Counter(zone.tolist()).most_common(1)[0][0]]); ok = off <= (s.LOOSE if b in s.breaks else s.NEAR); s.loose[b, 'follows the joint'] += int((~ok).sum()); s.loose[b, 'bends'] += int(ok.sum())
                o[ok] = np.c_[z_[ok], np.round(u[ok] * 65535)].astype('<u2'); r[k] = o; continue
            if set(np.unique(zone).tolist()) <= set(s.car):          # the body's own zones: each point's place from the real corners of the nearest three
                U = np.stack([np.abs(h @ s.car[i] - .5).max(1) for i in s.car], 1); ids = np.array(list(s.car)); first = np.argsort(U, 1)[:, :3]; bz, bu, bo = np.zeros(len(q), int), np.zeros((len(q), 3)), np.full(len(q), np.inf)
                for t in range(3):
                    todo = bo > .001
                    for i in np.unique(first[todo, t]):
                        j = np.flatnonzero(todo & (first[:, t] == i)); _, u, off = s.solve(q[j], [ids[i]]); g = off < bo[j]; bz[j[g]], bu[j[g]], bo[j[g]] = ids[i], u[g], off[g]
                s.told[b] = max(s.told.get(b, 0), float(bo.max())); r[k] = np.c_[bz, np.round(bu * 65535)].astype('<u2'); continue
            for i in np.unique(zone):
                j = np.flatnonzero(zone == i); u = h[j] @ cell[int(i)]
                o[j] = np.c_[np.full(len(j), i), np.round(np.clip(u, 0, 1) * 65535)].astype('<u2')
            r[k] = o
        return r

def swing(z, d):
    """for every joint that turns: where it can take a point (the balls of the triangle groups)"""
    J = places(z, d); ix = {b['name']: b['i'] for b in z.bones}; o = {}
    def fam(n):
        s = {ix[n]}
        for _ in range(12): s |= {b['i'] for b in z.bones if b['parent'] in s}
        return s
    def turn(at, a, b, deg):
        def f(v):
            q = v - at; r = []
            for t in np.radians(deg): p = q.copy(); p[:, a] = q[:, a] * np.cos(t) - q[:, b] * np.sin(t); p[:, b] = q[:, a] * np.sin(t) + q[:, b] * np.cos(t); r.append(p + at)
            return np.concatenate(r)
        return f
    w = J[ix['steeringwheel']]; o[ix['steeringwheel']] = lambda v: w + np.r_[np.eye(3), -np.eye(3)] * np.linalg.norm(v - w, axis=1).max()
    for n, s in (('door_dside_f', -1), ('door_pside_f', 1)): o.update(dict.fromkeys(fam(n), turn(J[ix[n]], 0, 1, [s * t for t in (15, 30, 45, 60, 75)])))
    o.update(dict.fromkeys(fam('boot'), turn(J[ix['boot']], 1, 2, (15, 30, 45, 60, 75, -15, -30, -45, -60, -75)))); o.update(dict.fromkeys(fam('bonnet'), turn(J[ix['bonnet']], 1, 2, (15, 30, 45, 60, -15, -30, -45, -60))))
    return o

def cut(P, marks):
    """the whole car's parts in small pieces, each with its place in the materials' pictures: the same for both models"""
    o = []
    for p in P:
        t = p['tris']; key = morton(p['pos'][t].mean(1)) if len(t) > 3000 else np.zeros(len(t)); t = t[np.argsort(key, kind='stable')]
        for a in range(0, len(t), 3000):
            u, i = np.unique(t[a:a + 3000], return_inverse=True); q = dict(p, pos=p['pos'][u], nrm=p['nrm'][u], uv=None if p.get('uv') is None else p['uv'][u], tris=i.reshape(-1, 3)); q['lay'] = r8_grain.lay(q['pos'], q['nrm'], q['tris']) if p['kind'] in ('trim', 'cabin', 'frame') and r8_grain.has(q) else None; q['worn'] = marks.dress(NAMES[p['bone']], False, q['pos'], q['nrm'], q['tris'], look('paint', p['surf'])) if p['kind'] == 'paint' and NAMES[p['bone']] in PANELS else None; q['points'] = len((q['lay'] or q['worn'] or (u,))[0]); o.append(q)
    return o
def glow(parts, L, step=.010):
    """points of light for make_addon.py, on the shapes that glow: one every 10 mm, as on the game's own cars, where they melt into a line. 12 a lamp (strips() of the R8)
    were 35 mm apart: a string of fairy lights in daylight (build 08). One row along the middle of a bar, two on a ring or a wide lens; bulbs keep their single point"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    o = strips(L); by = collections.defaultdict(list); [by[p['bone']].append(p) for p in parts if p['kind'] == 'emit']
    for b, P in by.items():
        if b.startswith(('headlight', 'interiorlight', 'platelight')) or b in AMBIENT: continue
        if b in ('indicator_lr', 'indicator_rr'): P = [p for p in P if len(p['tris']) < 200] or P          # the smooth bar, not the pattern of small lenses before it
        q = np.concatenate([r8_scratch.points(p['pos'], p['tris'], .003)[0] for p in P]); q = q[np.unique(np.round(q / .002).astype(int), axis=0, return_index=True)[1]]; e = np.array(list(cKDTree(q).query_pairs(.007))); bar = connected_components(coo_matrix((np.ones(len(e)), e.T), shape=(len(q),) * 2), False)[1]; out = []
        for k in np.unique(bar):
            w = q[bar == k]
            if len(w) < 4: continue
            way = np.linalg.svd(w - w.mean(0), full_matrices=False)[2][0]; t = (w - w.mean(0)) @ way; cell = np.floor((t - t.min()) / .005).astype(int); rows = [[], []]
            for c in np.unique(cell):
                m = w[cell == c]; mid = (m[:, 2].min() + m[:, 2].max()) / 2
                if np.ptp(m[:, 2]) > .020: rows[0].append(m[m[:, 2] > mid].mean(0)); rows[1].append(m[m[:, 2] <= mid].mean(0))
                else: rows[0].append(m.mean(0))
            for r in rows:
                if len(r) < 2: out += r; continue
                r = np.array(r); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]; at = np.linspace(0, s_[-1], max(2, int(round(s_[-1] / step)) + 1)); out += list(np.stack([np.interp(at, s_, r[:, i]) for i in range(3)], 1))
        if out: o[b] = np.array(out).round(3).tolist()          # millimetres: the list for all add-on cars of a class has about 41 KB of room, packed (build 09 was 1 KB over with 617 points)
    return o
def pieces(p, most=12000):
    for a in range(0, len(p['tris']), most):
        t = p['tris'][a:a + most]; u, i = np.unique(t, return_inverse=True); yield dict(p, pos=p['pos'][u], nrm=p['nrm'][u], uv=None if p.get('uv') is None else p['uv'][u], tris=i.reshape(-1, 3))
def common(a): return tuple(int(x) for x in collections.Counter(map(tuple, a.tolist())).most_common(1)[0][0])

def shapes(parts, ix, rounded=False):
    P = visible(parts); P = P if rounded else round_off(P, lambda p: p['kind'] in ('paint', 'glass', 'lamp_glass') or shell(p))
    P = [weld(dict(p, bone=ix[p['bone']], w=None, uv=p.get('uv') if p['kind'] == 'frame' else None)) for p in P]; new = groups([p for p in P if p['kind'] == 'frame']); P = [p for p in P if p['kind'] != 'frame']; P = [dict(p, shell=True) for p in groups([p for p in P if shell(p)])] + groups([p for p in P if not shell(p)])
    have = collections.Counter(); [have.update({group_of(p): len(p['tris'])}) for p in P]; ratio = {k: min(1., BUDGET[k] / max(n, 1)) for k, n in have.items()}
    print('thinning', {k: f'{have[k]} -> {int(have[k] * ratio[k])}' for k in have})
    share = lambda p: ratio.get(group_of(p), 1.)
    full, = thinner(P, (1,), share); mid1, = thinner(P + new, (.28,), share); full = full + new; far, = thinner(P, (.09,), share); print('full', sum(len(p['tris']) for p in full), 'mid', sum(len(p['tris']) for p in mid1), 'far', sum(len(p['tris']) for p in far))
    return full, mid1, far

AMBIENT = {'doorlight_lf': 'int_acc4', 'doorlight_rf': 'int_acc1', 'int_fixlight1': 'int_acc2', 'taillight_m': 'int_acc3'}; AMBIENT_AREA = .017          # a quarter as bright as the Schutzen's strip in the dashboard (.00427), where a glimpse of one was white
# The lights of the cabin, a fixture of the car's own (make_addon.py --own-lights): joint, preset, the middle, where the long side goes, where it shines.
# A preset is a GROUP of lights, each with a place, a direction and a tangent of its own (light_presets.json, read from the game): ff2438fc is three lights up to 66 cm away from the joint, 91ccc7e7 four, made for the
# Schutzen's cabin. In build 13 to 18 they stood all over the GT63's. Only presets of one light can be put anywhere: c54c8801 a flat bar of 100 x 11 cm, reach 1.5 m, 10 lm; d659ca27 a small one of 2 cm, 40 cm, 1 lm. (1b7d206d, a spot of 45 lm, makes white discs of the vents.)
# The light has to come out of somewhere (the author on build 15): each bar lies with one edge at a seam of the trim and shines down along the panel. What is above the seam stays dark, the light is strongest just under it and
# fades away from it. The dashboard's is a strip of 1 cm up in the hollow behind the lip (y .353 at z .287): level with the panel's top edge, as in build 19, it only grazes it and leaves it dark.
# In each vent a small panel behind the vanes shines into the bowl: a lit bowl, dark vanes before it.
# A preset has to be on the list of the row's bulb (7bb7b0): 5e8dfe3f9b04f391 has 76 of them, and d659ca27, the vents' in build 15 to 19, isn't among them. Those four lights were never made. lights_check.py looks now.
# So all ten are the bar, and the car's plugin gives each its own strength, reach and size when the game makes it (own_lights.h, car_plugin.c). It also keeps them off smoke and glass: they have no shadows, and with 1.5 m reach they lit
# the engine's smoke outside the car (build 19). Hence also the short reach.
# Every light has a lamp of its own, or it is never on: the game keeps one light for each lamp, the last one it reads. The game's jobs don't know these lamps, so the car gets its own copies of the two that are on in the
# dark (parking lights e6e3b7e7, night e181fe9b) with them added
BAR = 'c54c8801'; J1, J2, L, R = 'int_acc2', 'int_acc3', 'int_acc4', 'int_acc1'          # two joints that stay where they are, and the two on the doors
own = lambda group, long_, wide, lumens, reach: dict(group=group, long=long_, wide=wide, lumens=lumens, reach=reach)
def door(s): return (s * (.7005 - .058), -.10, .2695), (-s * .05, 1, .0905), (0, 0, -1), own('doors', 1., .11, 10, .7)          # the seam under the upper trim of the door card
def dash(s): return (s * .40, .318, .318) if s > 0 else (s * .40, .334, .297), (1, 0, 0), (0, .3, -1), own('dash', .50, .01, 7 if s > 0 else 4.5, .8)          # in the hollow under the lip, from the middle screen to the door. Left the floor of the gauges' housing is over it: 2 cm lower, or it lights the housing
def console(s): return (s * (.125 + .058), .05, .1157), (s * .134, 1, .34), (0, 0, -1), own('console', 1., .11, 10, .8)          # under the rim of the console
def vent(x, y, z): return (x, y, z), (1, 0, 0), (0, 1, 0), own('vents', .03, .03, 2, .15)
LIGHTS = dict(gt63_door_l=(L, BAR, *door(-1)), gt63_door_r=(R, BAR, *door(1)), gt63_dash_l=(J1, BAR, *dash(-1)), gt63_dash_r=(J2, BAR, *dash(1)), gt63_console_l=(J1, BAR, *console(-1)), gt63_console_r=(J2, BAR, *console(1)),
              gt63_vent_1=(J1, BAR, *vent(-.6154, .325, .3546)), gt63_vent_4=(J1, BAR, *vent(.6154, .325, .3546)), gt63_vent_2=(J2, BAR, *vent(-.1612, .319, .3735)), gt63_vent_3=(J2, BAR, *vent(.1612, .319, .3735)))
def own_header(lights, f):
    """what car_plugin.c needs (-DLIGHTS): for every lamp its strength, reach and size. along: the preset's tangent, across: the other way; the bar's long side is across"""
    from make_addon import joaat; G = list(dict.fromkeys(r['own']['group'] for r in lights['rows'])); c = lambda v: ('%g' % v if v % 1 else '%d.0' % v) + 'f'
    open(f, 'w').write('/* written by gt63_build.py from LIGHTS: do not edit */\nstatic const char *const GROUPS[] = {%s};\nstatic const Own OWN[] = {          /* lamp, group, lumens, reach, along, across */\n%s};\n' % (', '.join('"%s"' % g for g in G), ''.join('    {0x%08x, %d, %s},          /* %s */\n' % (joaat(r['lamp']), G.index(r['own']['group']), ', '.join(c(r['own'][k]) for k in ('lumens', 'reach', 'wide', 'long')), r['lamp']) for r in lights['rows'])))
def cabin_lights(z):
    """-> for make_addon.py: offsets from the joints, and turns. The game (14a8e0) turns the preset's own place, direction and tangent by the row's turn, and adds the row's place, in the joint's frame, without turning it"""
    from scipy.spatial.transform import Rotation
    W = places(z); ix = {b['name']: b['i'] for b in z.bones}; R = []; pre = json.load(open(os.path.dirname(os.path.abspath(__file__)) + '/light_presets.json')); unit = lambda v: np.array(v, float) / np.linalg.norm(v)
    for lamp, (joint, preset, at, long_, way, own_) in LIGHTS.items():
        m, = pre[preset]; d, t = unit(m['dir']), np.array(m['tan']); t = unit(t - d * (t @ d)); side = np.cross(d, t); own = side if m['size'][1] >= m['size'][0] else t          # size: along the tangent, and across it
        b = unit(long_); w = np.array(way, float); w = unit(w - b * (w @ b)); M = np.stack([w, b, np.cross(w, b)], 1) @ np.stack([d, own, np.cross(d, own)], 1).T; assert np.allclose(M @ d, w) and np.allclose(M @ own, b) and np.linalg.det(M) > .999
        place = np.array(at) - M @ np.array(m['pos']); R.append(dict(lamp=lamp, joint=joint, preset=preset, own=own_, turn=[round(float(v), 6) for v in Rotation.from_matrix(M).as_quat()], at=[round(float(v), 4) for v in place - W[ix[joint]]], place=[round(float(v), 4) for v in place]))
    return dict(name='gt63/cabin lights', instead='f4d81869', common=ROOT + '/mods/amg-gt63/work/common.sheet', jobs=['e6e3b7e7', 'e181fe9b'], rows=R)
# Part of the body, like the rear wings: they dent with it where they are hit and stay flush with doors, hood and rear wings. As parts of their own (build 08 to 22) every knock tore them off their place, 100 is all the Drafter's
# stand: the wings always hung a hand's width in front of the doors, the skirts under them (the author, 29 December 2026). Their scratches are still those of a wing and a skirt
BODYWORK = 'wing_lf', 'wing_rf', 'sills'
TOUGH = dict.fromkeys(BODYWORK, -1.)          # nothing to see hangs on them any more: their solid shapes stay on the car too
# The real car's: 295/30 ZR21 in front (read off the tyre on a photo), 305/30 ZR21 behind, track 1683 and 1686 mm, body 1984 mm wide (Mercedes' data); ours is .5 % longer and 1 % narrower. Checked on three photos with
# the camera worked out from ten points of the body: the ring of the 21 inch rim is 28 cm from the axle, hence --rim-share .79. The mod's own wheels (build 23) are bigger, 73.2 x 30.5 cm, and stand 2 cm further in at the front
WHEELS = dict(wheel_lf=(.357, .297), wheel_rf=(.357, .297), wheel_lr=(.360, .307), wheel_rr=(.360, .307))
PLACE = dict(sus_dw_modern_car_lf=(-.0205, None), sus_dw_modern_car_rf=(.0205, None), sus_spring_std_lr=(-.023, .0602), sus_spring_std_rr=(.023, .0602))          # sideways and forward from the Drafter's. Sideways: the tyre ends
# 3 mm inside the wing's widest place. Rear axle at y -1.265, 3.2 cm further forward than the mod has it: the photos say -1.25 (all three, 1 cm each), the real wheelbase -1.275; from -1.25 on the tyre touches the arch
HATCH = 55          # degrees. The mod's strut catches the hatch at 54 and ends at 66; with the Drafter's 72 for its short boot lid it stood too steep (the author, 28 December 2026)
LIVE = 0xa800afccf01aa36b          # the sheet the game draws the needles on
GONE = ('foglight_lf', 'foglight_rf')          # lamps of the Drafter the GT63 has no place for. Their lights shone all the same: two inside the front bumper. The middle tail lamp, a red light in the middle of the tail, has another job in AMBIENT
def main():
    src, out = sys.argv[1:3]; name = sys.argv[3] if len(sys.argv) > 3 else 'drafter'; os.makedirs(out, exist_ok=True); D = pickle.load(open(src, 'rb')); assert set(PLACE) <= {n for n, _ in D['move']}; D['move'] = [(n, tuple(b if a is None else a for a, b in zip((*PLACE.get(n, (None, None)), None), v))) for n, v in D['move']]
    virt = json.load(open(DONOR + '/donor.json'))['virt']; V = dict(zip(('', '_hi', '_mid'), virt)); Z = {s: Zft(f'{DONOR}/drafter{s}.zft', v) for s, v in V.items()}
    # number plate, plate lamps and reversing lamps belong to the GT63's body, on the Drafter they ride on the boot lid. The dent zones are learned from the Drafter as it is
    asis = Zft(f'{DONOR}/drafter_hi.zft', V['_hi']); off_lid = [rehang(z, 'boot', 'plate_r') for z in Z.values()][0]; print('on the body now, not on the boot lid:', off_lid)
    pts = lambda *b: np.unique(np.round(np.concatenate([p['pos'] for p in D['parts'] if p['bone'] in b and p['kind'] != 'lamp_glass']) / .004), axis=0) * .004; zones.reshape(Z[''], [
        ((145, 48), lambda C, G: zones.sheet(C, G, pts('boot'), 2, 1, 0), 'the boot lid', pts('boot')), ((129, 32), lambda C, G: zones.sheet(C, G, pts('bonnet_mesh'), 2, 1, 0), 'the hood', pts('bonnet_mesh')),
        ((57,), lambda C, G: zones.block(C, G, pts('bumper_f')), 'the front bumper', pts('bumper_f')), ((62,), lambda C, G: zones.block(C, G, pts('bumper_r')), 'the rear bumper', pts('bumper_r')),
        *(((g, f), lambda C, G, s=s: zones.shifted(C, G, pts('mirror_' + s, 'mirrorglass_' + s, 'indicator_' + s + 'm')), 'mirror ' + s, pts('mirror_' + s, 'mirrorglass_' + s, 'indicator_' + s + 'm'), True) for f, g, s in ((166, 77, 'l'), (179, 90, 'r')))])
    ix = {b['name']: b['i'] for b in Z['_hi'].bones}
    # latches stay where the Drafter's locks on the body are (they went forward with the hinges until build 05); the hood's joint lies inside its crash zones, it may be anywhere on the hood
    at = places(Z['']); D['to'].update({n: at[ix[n]] for n in ('boot_latch', 'boot_breakin', 'mod_spoiler_attach', 'bonnet_latch', 'bonnet_catch_l_pos1_attach', 'bonnet_catch_r_pos1_attach', 'bonnet_mesh')})
    global ENGINE, NAMES; ENGINE = ix['chassis']; NAMES = [b['name'] for b in Z['_hi'].bones]
    # the slow part (a minute and a half) is kept until the parts, the shape script or the budget change
    key = hashlib.sha256(open(src, 'rb').read() + open(os.path.dirname(os.path.abspath(__file__)) + '/gt63_shape.py', 'rb').read() + repr((sorted(BUDGET.items()), SHELL)).encode()).hexdigest()[:16]; kept_in = f'{ROOT}/mods/amg-gt63/work/pkl/shapes-{key}.pkl'
    if os.path.exists(kept_in): full, mid1, far = pickle.load(open(kept_in, 'rb')); print('shapes from', os.path.basename(kept_in))
    else: full, mid1, far = shapes(D['parts'], ix, D.get('rounded')); pickle.dump((full, mid1, far), open(kept_in, 'wb'))
    marks = scratches(D['parts'], Zft(f'{DONOR}/drafter_hi.zft', V['_hi']))
    if FULL:
        name_full = kept_in.replace('shapes-', 'whole-')
        if os.path.exists(name_full): full = pickle.load(open(name_full, 'rb'))
        else:
            P = D['parts'] if D.get('rounded') else round_off(D['parts'], lambda p: p['kind'] in ('paint', 'glass', 'lamp_glass') or shell(p)); full = groups([weld(dict(p, bone=ix[p['bone']], w=None, uv=p.get('uv') if p['kind'] == 'frame' else None)) for p in P]); pickle.dump(full, open(name_full, 'wb'))
        print(f"the whole car: {sum(len(p['tris']) for p in full):,} triangles"); whole = cut(full, marks); weight = collections.Counter(); [weight.update({p['bone']: len(p['tris'])}) for p in whole]
    own = {ix[n]: n for n in BODYWORK}; shell_ = ix['bodyshell']; weight = collections.Counter() if not FULL else weight
    for p in {id(p): p for L in (full, mid1, far, *([whole] if FULL else [])) for p in L}.values():
        if p['bone'] in own: p['was'] = own[p['bone']]; p['bone'] = shell_
    if FULL: weight.clear(); [weight.update({p['bone']: len(p['tris'])}) for p in whole]
    hard = stiff(Z['']); dents = Dents(asis, hard, Z['']); dents.moves -= {ix[n] for n in off_lid}; dents.plan(full); dents.whole |= {ix[n] for n in off_lid}; sets = {('_hi', 0): full, ('_mid', 0): full, ('_mid', 1): mid1, ('', 0): far}
    for s, z in Z.items():
        w = Writer(z); names = [b['name'] for b in z.bones]; delta, _ = move_bones(z, w.d, D['move'], D['to']); print(f'{name}{s}:'); follow(z, w.d, delta); solid(z, w.d, delta, ('bonnet', 'boot')); tough(z, w.d, TOUGH); wheels(z, w.d, WHEELS); w.swing = swing(z, w.d)
        stay = np.array([kept(n, z, i) for i, n in enumerate(names)])
        for L, geos in enumerate(z.lod):
            if not geos or (s, L) not in sets: continue
            all_in = FULL and s and L == 0
            I = []; put = collections.defaultdict(list); lost_parts = collections.Counter(); where = collections.Counter()
            for g in geos if all_in else ():
                if z.mats[g['mat']]['shader'] in BODY and g['mat'] in FILL.get(g['model'], {}) and not stay[Mesh.of(z, g).bone].any(): g['mat'] = FILL[g['model']][g['mat']]; struct.pack_into('<H', w.d, z.p(z.u64(g['M'] + 0x20)) + 2 * g['geo'], g['mat'])
            for g in geos if not all_in else ():          # the borrowed materials
                if g['model'] == 1 and g['mat'] in SAME or g['model'] == 2 and CLASS.get(g['mat']) == 0:
                    g['mat'] = SAME.get(g['mat'], g['mat'] + 1); struct.pack_into('<H', w.d, z.p(z.u64(g['M'] + 0x20)) + 2 * g['geo'], g['mat'])
            for i, g in enumerate(geos):
                sh = z.mats[g['mat']]['shader']; d = decode(z, g); m = Mesh.of(z, g); one = z.u16(index_blob(z, g) + 2) >> 13 == 7
                if 24 not in m.raw or sh == 0xbd71bdbf or sh == 0x4d2b05e7 and 'weighted' in d: I.append(None); continue
                q = m.take(stay[m.bone[m.tris]].all(1))
                t = z.mats[g['mat']]['tex'].get(CLEAR[0]); I.append(dict(i=i, clear=bool(t) and t[1] == CLEAR[1], sh=sh, sec=g['model'], cls=CLASS.get(g['mat']), mat=g['mat'], d=d, c=collections.Counter(d['c24'][:, 3].tolist()) if 'c24' in d else collections.Counter(), n=len(m.tris), v=len(q.pos), t=len(q.tris), one=one, size=d['slots'].get(20, (0, 0))[1]))
                if len(q.tris):
                    q.pos = q.pos + delta[q.bone]
                    if 33 in q.raw: q.raw[33] = rigid(q.pos, q.bone).view(np.uint8).reshape(-1, 8)
                    put[i].append(q)
            usable = [q for q in I if q and (not q['one'] and q['size'] or all_in and q['one'] and not q['v'] and q['sh'] in BODY and q['sec'])]
            def biggest(mat, shaders):
                L_ = [q for q in usable if q['sh'] in shaders and (mat is None or q['mat'] == mat)]; return max(L_, key=lambda q: q['n'], default=None)
            prefer = dict(paint=biggest(0, BODY), outside=biggest(1, BODY), cabin=biggest(5, BODY), lamp=biggest(None, (0x03b27476,)), emit=biggest(None, GLOW), lamp_glass=next((q for q in usable if q['clear']), None) or biggest(None, LAMP), glass=biggest(None, GLASS))
            if L == 0: print('   meshes:', {k: (q['i'] if q else None) for k, q in prefer.items()})
            # the whole car: big joints first, they fill the meshes that hold one joint
            for p in sorted(whole, key=lambda p: (-weight[p['bone']], p['bone'], -len(p['tris']))) if all_in else sorted((x for p in sets[s, L] for x in pieces(p)), key=lambda p: -len(p['tris'])):
                kind = p['kind']; number = int(p['surf'], 16) if kind in ('paint', 'trim', 'cabin', 'frame') else None; bone = names[p['bone']]
                inside = kind == 'cabin'
                first = 'glass' if kind == 'glass' else kind if kind in ('lamp', 'emit', 'lamp_glass') else 'paint' if kind == 'paint' else 'cabin' if inside else 'outside'
                want = dict(glass=GLASS, lamp_glass=LAMP, emit=GLOW).get(kind, BODY + (0x03b27476,) if kind == 'lamp' else BODY)
                room = lambda q: q['v'] + len(p['pos']) * 1.35 < MOST_V and q['t'] + len(p['tris']) * (2 if kind == 'glass' else 1) < MOST_T and (q['size'] > 1 or p['bone'] < 256)
                if all_in: room = lambda q: q['v'] + p.get('points', 0) * (2 if kind == 'glass' else 1) < FULL_V and q['t'] + len(p['tris']) * (2 if kind == 'glass' else 1) < FULL_T and (q.get('bone', p['bone']) == p['bone'] and weight[p['bone']] > 100000 if q['one'] else q['size'] > 1 or p['bone'] < 256)
                if kind in ('paint', 'trim', 'cabin', 'frame') and s: can = next((c for h in homes(kind, bone) + ([(1, 1)] if all_in and is_inside(bone) else []) if (c := [q for q in usable if q['sh'] in want and (q['sec'], q['cls']) == h and room(q)])), [])
                else: can = [q for q in usable if q['sh'] in want and room(q)]
                if not can: lost_parts[f'{kind} {bone}'] += len(p['tris']); continue
                if kind in ('paint', 'trim', 'cabin', 'frame') and s: q = max(can, key=lambda q: (q['one'], q['t']))          # fill one up before the next
                else: q = prefer[first] if prefer[first] in can else max(can, key=lambda q: (q['mat'] in (0, 1, 5), q['c'].get(number, 0) if number is not None else 0, MOST_T - q['t']))
                if q['one']: q['bone'] = p['bone']
                if s: where[q['sec'], q['cls'] if q['cls'] is not None else 'lamp, glass', 'inside' if is_inside(bone) else 'outside'] += len(p['tris'])
                slots = q['d']['slots']; n = len(p['pos']); b = np.full(n, p['bone'])
                if kind == 'glass':
                    d = q['d']; j = d['bone'] == ix[p['surf'] or bone]; j = j if j.any() else np.ones(d['n'], bool); wins = {'': (common(d['c24'][j])[:3] + (254,), common(d['c26'][j]))}
                    new = [Mesh.new(slots, p['pos'], p['nrm'], p['tris'], b, look('window', '', wins, 0)), Mesh.new(slots, p['pos'] - p['nrm'] * .002, -p['nrm'], p['tris'][:, ::-1], b, look('window', '', wins, 1))]
                elif kind == 'paint' and bone in PANELS and 30 in slots:
                    old, t, worn, T, _ = p.get('worn') or marks.dress(p.get('was', bone), False, p['pos'], p['nrm'], p['tris'], look('paint', p['surf'])); new = [Mesh.new(slots, p['pos'][old], p['nrm'][old], t, b[old], worn, tan=T)]
                elif kind in ('paint', 'trim', 'cabin', 'frame'):
                    e = dict(p, kind=kind, tag=p['tag'])
                    if kind != 'paint' and r8_grain.has(e): old, t, uv, T, H = p.get('lay') or r8_grain.lay(p['pos'], p['nrm'], p['tris']); own = None if p.get('uv') is None else p['uv'][old]; new = [Mesh.new(slots, p['pos'][old], p['nrm'][old], t, b[old], {**look(kind, p['surf']), 29: uv, **({} if own is None else {28: own})}, tan=T, hand=H, relief=None if own is None else relief(p['pos'][old], t, p['nrm'][old], own))]
                    else: new = [Mesh.new(slots, p['pos'], p['nrm'], p['tris'], b, look(kind, p['surf']))]
                elif kind == 'lamp_glass' and q['clear']: new = [Mesh.new(slots, p['pos'], p['nrm'], p['tris'], b, cover(p['surf']))]
                else: new = [Mesh.new(slots, p['pos'], p['nrm'], p['tris'], b, look(dict(lamp='lamp', emit='emit', lamp_glass='lglass')[kind], p['surf']))]
                for m in new:
                    if 33 in m.raw and all_in and kind != 'glass':          # the same points in both models
                        if len(p.get('dent', ())) != len(m.pos): p['dent'] = dents(m.pos, m.bone).view(np.uint8).reshape(-1, 8)
                        m.raw[33] = p['dent']
                    elif 33 in m.raw: m.raw[33] = dents(m.pos, m.bone).view(np.uint8).reshape(-1, 8)
                put[q['i']] += new; q['v'] += sum(len(m.pos) for m in new); q['t'] += sum(len(m.tris) for m in new)
            for q in I:          # the displays, on the Drafter's own two meshes for them
                if q is None or q['sh'] != 0x5a693bbe: continue
                t = z.mats[q['mat']]['tex'].get(CLEAR[0]); live = bool(t) and t[1] == LIVE; same = np.median(q['d']['uv29'], 0)
                for p in D['screens']:
                    if p['live'] != live: continue
                    m = Mesh.new(q['d']['slots'], p['pos'], p['nrm'], p['tris'], np.full(len(p['pos']), ix['dials' if live else 'interior']), {24: (255,) * 4, 25: (255,) * 4, 28: p['uv'], 29: tuple(same)})
                    if 33 in m.raw: m.raw[33] = dents(m.pos, m.bone).view(np.uint8).reshape(-1, 8)
                    put[q['i']].append(m)
            for q in I:
                if q is None: continue
                i = q['i']
                if i in put: w.replace(L, i, Mesh.join(put[i]))
                else: w.empty(L, i)
            assert not (all_in and lost_parts), ('no room for parts of the car', dict(lost_parts))
            print(f'   level {L}: {sum(len(m.tris) for x in put.values() for m in x):,} triangles; no mesh for: {dict(lost_parts) or "nothing"}'); print('     (section, material, part): triangles', dict(where)) if where else None
        f = f'{out}/{name}{s}.zft'; told = w.save(f); y = forget(Zft(f, len(w.d)), {**{n: 'x' + n[1:] for n in GONE}, **AMBIENT}); was = area(y, {n: AMBIENT_AREA for n in AMBIENT.values()}, None if s == '_hi' else was if s else None); open(f, 'wb').write(y.d); near = y if s == '_hi' else near if s else None; assert all(max(n, t) < 65536 for _, _, n, t, _ in told)
        if FULL and s:
            y = Zft(f, len(w.d)); refs = [y.u32(index_blob(y, g) + 8) for g in y.lod[0]]; print('   fullest mesh: triangles %d, points %d, points named by the groups %d' % (max(t for l, _, _, t, _ in told if l == 0), max(n for l, _, n, _, _ in told if l == 0), max(refs))); assert max(refs) < 65536
        b, v = block_list(open(f, 'rb').read(), z.virt); b = bytearray(b)
        if lost(bytes(b), v): sort(b, v)
        was_ = opens(b, v, 'boot', -HATCH); open(f, 'wb').write(b); print(f'   the hatch opens {HATCH} degrees, the Drafter\'s boot {-was_:.0f}'); print(f'   {os.path.basename(f)}: {len(b):,} bytes, virtual size {v}, joint names lost: {len(lost(bytes(b), v))}')
    names = [b['name'] for b in Z['_hi'].bones]; print('panels on the whole car\'s dent zones, and how far a point still is outside (metres):', {names[b]: round(v, 3) for b, v in dents.told.items()})
    print('panels that move, points that bend / only follow the joint:', {names[b]: (dents.loose[b, 'bends'], dents.loose[b, 'follows the joint']) for b in sorted({b for b, _ in dents.loose})}, 'whole panel follows:', [names[b] for b in sorted(dents.stiff)])
    C = cabin_lights(near); json.dump(C, open(out + '/cabin_lights.json', 'w'), indent=0); own_header(C, out + '/own_lights.h')
    L = glow(D['parts'], D['lamps']); W = places(near)
    for b in near.bones:          # lamps without a shape: their point goes where the lamp is. Without one make_addon.py puts it at 'rest', in the engine bay
        if b['name'] in ('platelight', 'platelight1', 'bootlight_ls'): L[b['name']] = [np.round(W[b['i']], 3).tolist()]
    json.dump(L, open(out + '/lamps.json', 'w'), indent=0)
if __name__ == '__main__': main()
