"""Step 1b of the GT63: what a crash lays bare. Run between gt63_parts.py and gt63_build.py.

  python -I mods/amg-gt63/src/gt63_wreck.py <base_eu.pkl> <parts.pkl> <out parts.pkl>

The BeamNG car has flat black sheets behind its bumpers and front wings, a crash bar of 184 triangles and its radiators on the bumper. Here:
- crash beams with mounts, brackets, panels, hoses and bolts, modelled with the R8's kit (src/car-tools/r8_frame.py) to this car's room;
- the mod's own hidden parts that hold up: gearbox, transfer case, tank, front differential, shafts. (All 188 shapes of the mod were looked at: the rest is
  other kits. Its rear undertray hangs 12 cm under the floor without a middle piece that the mod doesn't have);
- the sheets keep their shape and get pressed panels, ribs and rivets from the detail sheet all the game's cars share (stamp);
- radiators stay on the car when the bumper goes;
- materials: steel exhaust, cast gearbox, matt black liners. '09' is shiny plastic.
Pieces of kind 'frame' carry their own place on the detail sheet ('uv', slot 28).
"""
import os, pickle, sys; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', ROOT + '/mods/amg-gt63/src']
import numpy as np
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
import r8_frame as F
from r8_frame import FINS, POCKET, SLOTS, BOLTS, RIBS, RIVETS, GROOVES, PLATE4, VENT, HORN, PLAIN, METAL, SHINY, STEEL, CAST, BLACK, RUBBER, CABLE, beam, box, bolt, lathe, line, plates, tube
from gt63_parts import game, TURN
from gt63_shape import backs, round_off
from gt63_build import shell
from hidden_check import settle, without

def pieces(v):
    """which connected piece each triangle belongs to"""
    u, i = np.unique(np.round(v.reshape(-1, 3) * 1e4).astype(int), axis=0, return_inverse=True); i = i.reshape(-1, 3)
    return connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), shape=(len(u),) * 2), False)[1][i[:, 0]]
def split(v, n, ax, step):
    """cut triangles along the planes ax = k * step"""
    done = []
    for _ in range(400):
        lo, hi = v[:, :, ax].min(1), v[:, :, ax].max(1); at = np.round((lo + hi) / 2 / step) * step; at = np.where(at <= lo + 1e-6, at + step, at); at = np.where(at >= hi - 1e-6, at - step, at); go = (at > lo + 1e-6) & (at < hi - 1e-6); done.append((v[~go], n[~go]))
        if not go.any(): break
        v, n, at = v[go], n[go], at[go]; d = v[:, :, ax] - at[:, None]; s = np.where(np.abs(d) < 1e-6, 0, np.sign(d)); odd = np.where((s == 0).any(1), (s == 0).argmax(1), np.where((s > 0).sum(1) == 1, (s > 0).argmax(1), (s < 0).argmax(1))); r = np.arange(len(v)); A, B, C = (v[r, (odd + k) % 3] for k in range(3)); a, b, c = (n[r, (odd + k) % 3] for k in range(3)); dA, dB, dC = (d[r, (odd + k) % 3] for k in range(3)); z = np.abs(dA) < 1e-6
        mix = lambda p, q, x, y: p + (q - p) * (x / (x - y + 1e-30))[:, None]; o, m = [], []
        k = z; X, x = mix(B[k], C[k], dB[k], dC[k]), mix(b[k], c[k], dB[k], dC[k]); o += [np.stack([A[k], B[k], X], 1), np.stack([A[k], X, C[k]], 1)]; m += [np.stack([a[k], b[k], x], 1), np.stack([a[k], x, c[k]], 1)]
        k = ~z; X, x, Y, y = mix(A[k], B[k], dA[k], dB[k]), mix(a[k], b[k], dA[k], dB[k]), mix(A[k], C[k], dA[k], dC[k]), mix(a[k], c[k], dA[k], dC[k]); o += [np.stack([A[k], X, Y], 1), np.stack([X, B[k], C[k]], 1), np.stack([X, C[k], Y], 1)]; m += [np.stack([a[k], x, y], 1), np.stack([x, b[k], c[k]], 1), np.stack([x, c[k], y], 1)]
        v, n = np.concatenate(o), np.concatenate(m)
    return np.concatenate([d[0] for d in done]), np.concatenate([d[1] for d in done])
def at_planes(v, n, cuts):
    """cut triangles where they cross single planes"""
    for ax, at in cuts: big = 1e3; q = v.copy(); q[:, :, ax] -= at; q, n = split(q, n, ax, big); q[:, :, ax] += at; v = q
    return v, n
def clear(v, n, P, room=.030):
    """the inner wing keeps its distance from the fender, or it comes through when both bend"""
    from r8_scratch import points; from scipy.spatial import cKDTree
    T = cKDTree(np.concatenate([points(p['pos'], p['tris'], .008)[0] for p in P if p['bone'] in ('wing_lf', 'wing_rf', 'bumper_f') and p['kind'] == 'paint'])); u, i = np.unique(np.round(v.reshape(-1, 3) * 1e4).astype(int), axis=0, return_inverse=True); i = i.ravel(); m = np.stack([np.bincount(i, n.reshape(-1, 3)[:, k], len(u)) for k in range(3)], 1); m /= np.linalg.norm(m, axis=1)[:, None] + 1e-12; d = T.query(u / 1e4)[0]
    print('inner wing: %d of %d points were nearer than %d mm to the fender' % ((d < room).sum(), len(u), room * 1000)); room = np.where(u[:, 1] / 1e4 > 1.70, .012, room); return v - (m * np.clip(room - d, 0, room)[:, None])[i].reshape(v.shape)          # by the headlights the sheet turns a corner: 30 mm would push it out through the paint
def stamp(v, n, surf, bone, tag, plan):
    """a plain sheet gets places of the detail sheet, a cell at a time, by turns mirrored so that the edges meet. plan: {axis it faces: (cell across, cell down, [places], turn)}, axes 0 x, 1 y, 2 z"""
    f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); axis = np.abs(f).argmax(1)
    for a in range(3):
        k = axis == a
        if not k.any(): continue
        if a not in plan: F.add(v[k], n[k], np.tile(PLAIN[:2], (3 * k.sum(), 1)), surf, tag, bone, both=False); continue
        across, down, places, turn = plan[a]; i, j = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[a]; q, m = split(*split(v[k], n[k], i, across), j, down); c = q.mean(1); I, J = np.floor(c[:, i] / across).astype(int), np.floor(c[:, j] / down).astype(int)
        s, t = q[:, :, i] / across - I[:, None], q[:, :, j] / down - J[:, None]; s, t = np.where((I % 2 == 1)[:, None], 1 - s, s), np.where((J % 2 == 0)[:, None], 1 - t, t); which = (I + J) % len(places); uv = np.zeros((*s.shape, 2)); e = .03
        for w, r in enumerate(places): h = which == w; uv[h] = F.on(r, np.clip(s[h], e, 1 - e), np.clip(t[h], e, 1 - e), turn)
        F.add(q, m, uv, surf, tag, bone, both=False)

CORE = (.7545, .356, .8265, .4225)          # the grooves of FINS without their frame, 20 of them
def core(v, n, bone):
    """a radiator's core. The mod's is 74 slats in front of a plate of two triangles: in a crash the slats' ends went back with the car and the plate, with nothing but its
    corners, stayed flat before them (user's picture, 28 December 2026). Now the plate itself, 8 mm further forward, with 14 mm wide grooves from the detail sheet.
    -> the pieces that are neither slat nor plate"""
    i = pieces(v); lo = np.full((i.max() + 1, 3), 9.); hi = -lo; np.minimum.at(lo, i, v.min(1)); np.maximum.at(hi, i, v.max(1)); s = hi - lo; many = np.bincount(i); at = lo[:, 1] > 1.9
    slat = at & (many == 14) & (s[:, 0] > .15) & (s[:, 2] < .02); plate = at & (many == 2) & (s[:, 0] > .15) & (s[:, 2] > .10) & (s[:, 1] < .04); tiny = at & (many == 66) & (s[:, 0] < .01) & (s[:, 2] < .02)          # tiny: the ribs across the slats of the side ones
    k = plate[i] & (n.mean(1)[:, 1] > 0)
    if k.any(): stamp(v[k] + [0, .008, 0], n[k], METAL, bone, 'core', {1: (.20, .28, [CORE], 1)})
    print('radiators: %d slats and ribs out, %d plates grooved' % (slat.sum() + tiny.sum(), len(np.unique(i[k])))); return ~(slat | plate | tiny)[i]
def supple(P, longest=.17):
    """no edge longer than this where the car crumples: a long triangle can't bend, and what lies behind comes through it. Edges are split in the middle, the same on both sides, so no gaps open"""
    for r in range(5):
        n = 0
        for x, p in enumerate(P):
            if p['kind'] in ('glass', 'lamp_glass', 'emit') or p['bone'].startswith(('seat', 'steer', 'interior', 'gas', 'brake', 'dial', 'window', 'mirror')): continue
            K = ['pos', 'nrm'] + (['uv'] if p.get('uv') is not None else []); A = [np.asarray(p[k])[p['tris']] for k in K]; v = A[0]; e = np.linalg.norm(v - np.roll(v, -1, 1), axis=2); far = np.abs(v[:, :, 1]) > .95; cut = (e > longest) & far & np.roll(far, -1, 1); q = cut.sum(1)
            if not q.any(): continue
            mid = [(a + np.roll(a, -1, 1)) / 2 for a in A]; mid[1] = mid[1] / (np.linalg.norm(mid[1], axis=2)[..., None] + 1e-12); out = [[a[q == 0]] for a in A]
            def add(k, t): [o.append(np.stack([(a if c < 3 else m)[k, c % 3] for c in t], 1)) for o, a, m in zip(out, A, mid)]          # 0 to 2 corners, 3 to 5 the middles after them
            for s in range(3):
                c, m = (lambda j: (s + j) % 3), (lambda j: 3 + (s + j) % 3); k = (q == 1) & cut[:, s]; add(k, (c(0), m(0), c(2))); add(k, (m(0), c(1), c(2))); k = (q == 2) & ~cut[:, s]; add(k, (m(1), c(2), m(2))); add(k, (c(0), c(1), m(1))); add(k, (c(0), m(1), m(2)))
            k = q == 3; [add(k, t) for t in ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5))]; new = [np.concatenate(o) for o in out]; n += len(new[0]) - len(v); P[x] = dict(p, **{k: a.reshape(-1, a.shape[-1]) for k, a in zip(K, new)}, tris=np.arange(3 * len(new[0])).reshape(-1, 3))
        if not n: break
        print('long triangles split:', n, 'more')
    return P
def front():
    way = (lambda x: 2.235 - .30 * np.asarray(x) ** 2, .555); beam(way, 1, .113, .158, .044, METAL, 'beam')
    x = .435; y1 = float(way[0](x)) - .044; y0 = 1.995          # crash mounts on the ends of the rails
    box((x, (y0 + y1) / 2, .1355), (.066, y1 - y0, .043), METAL, 'mounts', .008); box((x, y0 + .001, .100), (.105, .010, .125), METAL, 'mounts', .003); box((x, y0 + .45 * (y1 - y0), .1355), (.076, .010, .052), METAL, 'mounts', .0045)
    for a in (-1, 1):
        for b in (-1, 1): bolt((x + a * .040, y0 + .006, .100 + b * .049), (0, 1, 0), .0068)
    for q in (.385, .485): bolt((q, float(way[0](q)) - .010, .1355), (0, 1, 0), .0058)
    lathe((.24, float(way[0](.24)) - .010, .1355), (0, 1, 0), [(.017, 0), (.017, .010), (.011, .012), (.010, .002)], SHINY, 'eye', both=False); lathe((.24, float(way[0](.24)) - .0085, .1355), (0, 1, 0), [(.0102, 0)], BLACK, 'eye', both=False)
    # frame round the big radiator, and the cross member it stands on
    box((0, 2.112, -.3285), (.93, .050, .012), BLACK, 'shroud', .003, both=False); box((.4535, 2.112, -.106), (.012, .050, .433), BLACK, 'shroud', .003, face={'+x': (RIBS, 1)}); box((0, 2.066, -.296), (1.02, .036, .050), METAL, 'cross member', .006, face={'+y': (BOLTS, 0), '-z': (BOLTS, 0)}, both=False)
    for z in (-.27, .06): box((.468, 2.100, z), (.022, .030, .034), SHINY, 'clips', .003); bolt((.470, 2.1155, z), (0, 1, 0), .0055)
    # side radiators: shroud and hoses to the middle
    for z in (-.106, -.271): box((.637, 2.074, z), (.232, .046, .008), BLACK, 'shroud', .003)
    for z, e in ((-.135, (.462, 2.052, -.10)), (-.245, (.462, 2.050, -.22))): s = np.array([.545, 2.060, z]); P = line([s, s + [-.012, -.030, 0], np.array(e) + [.030, -.022, 0], e], 7); tube(P, .0155, RUBBER, 'hoses', 14); lathe(P[0] + [0, .002, 0], (0, -1, 0), [(.021, 0), (.021, .010), (.016, .011)], SHINY, 'clips')
    # horns on a bracket, and the panel that closes the gap to the wheelhouse
    plates([((.560, 1.905, -.045), (.150, .014, .170), SLOTS, 0, METAL, 'panel')])
    for q, z in ((.500, .025), (.620, .025), (.500, -.115), (.620, -.115)): bolt((q, 1.9135, z), (0, 1, 0), .0055)
    lathe((.560, 1.930, -.040), (0, 1, 0), [(.034, 0), (.042, .004), (.042, .014), (.039, .018)], BLACK, 'horns', 24, HORN); box((.560, 1.921, .004), (.022, .014, .044), SHINY, 'horns', .002)
def rear():
    # pressed back panel, the beam in front of it on short mounts
    plates([((.150, -2.093, .060), (.296, .016, .290), POCKET, 1, METAL, 'panel'), ((.452, -2.082, .060), (.300, .016, .290), GROOVES, 0, METAL, 'panel')]); box((0, -2.092, .2100), (1.19, .026, .014), METAL, 'panel', .004, face={'-y': (BOLTS, 0)}, both=False); box((0, -2.092, -.0905), (1.19, .026, .014), METAL, 'panel', .004, face={'-y': (BOLTS, 0)}, both=False)
    way = (lambda x: 2.178 - .24 * np.asarray(x) ** 2, .56); beam(way, -1, -.022, .052, .040, METAL, 'beam')
    x = .43; y1 = float(way[0](x)) - .040; box((x, -(2.088 + y1) / 2, .015), (.075, max(y1 - 2.088, .012), .062), METAL, 'mounts', .004); box((x, -2.094, .015), (.125, .009, .118), METAL, 'mounts', .003)
    for a in (-1, 1):
        for b in (-1, 1): bolt((x + a * .050, -2.099, .015 + b * .047), (0, -1, 0), .0068)
    for q in (.38, .48): bolt((q, -float(way[0](q)) + .010, .015), (0, -1, 0), .0058)
    lathe((.21, -float(way[0](.21)) + .010, .015), (0, -1, 0), [(.017, 0), (.017, .010), (.011, .012), (.010, .002)], SHINY, 'eye', both=False); lathe((.21, -float(way[0](.21)) + .0085, .015), (0, -1, 0), [(.0102, 0)], BLACK, 'eye', both=False)
    # air vents, cable loom, bolts
    plates([((.505, -2.093, .130), (.120, .012, .080), VENT, 0, BLACK, 'vents')]); P = line([(-.36, -2.106, .178), (-.18, -2.108, .169), (0, -2.108, .175), (.18, -2.108, .169), (.36, -2.106, .178)], 8); tube(P, .0070, CABLE, 'loom', 10, both=False)
    for q in (.09, .27): lathe((q - .006, -2.1075, .1715), (1, 0, 0), [(.0100, 0), (.0100, .012)], BLACK, 'loom', 10)
    for q, z in ((.02, .190), (.28, .190), (.02, -.070), (.28, -.070), (.58, .190), (.58, -.070)): bolt((q, -2.1025 if q < .3 else -2.0915, z), (0, -1, 0), .0058)
    # straps that hold the silencers
    for y in (-1.80, -2.02): box((.600, y, -.160), (.030, .026, .034), RUBBER, 'hangers', .006); box((.600, y, -.1395), (.075, .030, .006), METAL, 'hangers', .002); bolt((.625, y, -.1425), (0, 0, -1), .005)

TYRE = .366, 1.417, -.155          # radius, and the front axle with the wheel 1.4 cm up, as it stands in the game
def roomy(P):
    """the black liners of the front arches were as tight as the Drafter's smaller tyre let them be (up to build 22): what lies over the tyre goes 3 cm away from it. The arch's edge on the wing is .40 to .42 from the axle"""
    r, y, z = TYRE; most = 0.
    for p in P:
        if p['bone'] != 'chassis' or p['tag'] not in ('arch liner', 'inner wing', 'inside'): continue
        q = p['pos'].copy(); d = q[:, 1:] - (y, z); l = np.hypot(*d.T); k = (np.abs(q[:, 0]) > .55) & (l > .26) & (l < r + .034) & (q[:, 2] > -.24)
        if not k.any(): continue
        new = r + .030 + .1 * (l[k] - r); most = max(most, float((new - l[k]).max())); q[k, 1:] = np.array((y, z)) + d[k] / l[k][:, None] * new[:, None]; p['pos'] = q
    print(f'front arch liners: up to {most * 1000:.0f} mm further from the tyre'); return P
def main():
    base, src, dst = sys.argv[1:4]; D = pickle.load(open(src, 'rb')); P = D['parts']; F.out.clear(); n0 = sum(len(p['tris']) for p in P); new = []; T = lambda p: (p['pos'][p['tris']], p['nrm'][p['tris']])
    def put(p, k, **more): v, n = T(p); new.append(dict(p, pos=v[k].reshape(-1, 3), nrm=n[k].reshape(-1, 3), tris=np.arange(3 * int(k.sum())).reshape(-1, 3), **more)) if k.any() else None
    for p in P:
        v, n = T(p); t, s, c = p['tag'], p['surf'], v.mean(1)
        if t == 'bumper_F' and p['kind'] == 'trim':          # the radiators stay when the bumper goes
            i = pieces(v); lo = np.full((i.max() + 1, 3), 9.); hi = -lo; np.minimum.at(lo, i, v.min(1)); np.maximum.at(hi, i, v.max(1)); big = (lo[:, 1] > 2.09) & (hi[:, 1] < 2.155) & (np.abs(lo[:, 0]) < .46) & (np.abs(hi[:, 0]) < .46) & (hi[:, 2] < .112); side = (lo[:, 1] > 2.055) & (hi[:, 1] < 2.095) & (hi[:, 2] < -.10) & (np.minimum(np.abs(lo[:, 0]), np.abs(hi[:, 0])) > .52) & (np.maximum(np.abs(lo[:, 0]), np.abs(hi[:, 0])) < .75) & (hi[:, 0] - lo[:, 0] > .003); r = (big | side)[i]
            put(p, ~r); w = np.flatnonzero(r)
            if len(w): rest = np.zeros(len(v), bool); rest[w[core(v[w], n[w], 'chassis')]] = True; put(p, rest, bone='chassis', tag='radiator', surf=METAL if s == '1f' else BLACK)
            continue
        if t == 'enginebay' and s == '09' and len(v):          # the inner wings and the lock carrier are one big sheet
            i = pieces(v); size = np.bincount(i); w = np.flatnonzero([(np.ptp(v[i == j].reshape(-1, 3), axis=0) > (1.4, 1.4, .3)).all() if size[j] > 300 else False for j in range(len(size))]); k = np.isin(i, w); put(p, ~k, surf=BLACK)
            if k.any(): a = k & ((np.abs(c[:, 0]) > .52) & (c[:, 1] < 1.93) & (c[:, 1] > .90)); post = k & (np.abs(c[:, 0]) > .52) & (c[:, 1] <= .90); stamp(v[post], n[post], BLACK, p['bone'], 'door post', {}); k = k & ~post; stamp(v[a], n[a], METAL, p['bone'], 'inner wing', {0: (.42, .24, [POCKET, GROOVES], 0), 1: (.24, .24, [POCKET], 0), 2: (.30, .12, [RIVETS], 0)}); a = k & ~a; stamp(v[a], n[a], BLACK, p['bone'], 'lock carrier', {0: (.20, .08, [RIBS], 0), 1: (.20, .08, [RIBS], 0), 2: (.20, .08, [BOLTS], 0)})
            continue
        if t == 'underbody':          # one sheet: floor, the hollow shell behind the rear bumper, and the inner front wings
            up = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); wall = np.abs(up).argmax(1) != 2; back = (c[:, 1] < -1.60) & (v[:, :, 2].max(1) > -.10); wing = ~back & (c[:, 1] > .45) & (np.abs(c[:, 0]) > .45) & (v[:, :, 2].max(1) > -.05)
            stamp(v[~back & ~wing], n[~back & ~wing], BLACK, p['bone'], 'floor', {2: (.40, .46, [POCKET, GROOVES], 1), 1: (.30, .16, [GROOVES], 0), 0: (.30, .16, [GROOVES], 0)})
            q, m = at_planes(v[back], n[back], ((0, -.61), (0, .61), (1, -1.95), (2, -.088), (2, .210))); d = q.mean(1); gone = (np.abs(d[:, 0]) < .61) & (d[:, 1] < -1.95) & (d[:, 2] > -.088) & (d[:, 2] < .210); print('rear shell: taken out', int(gone.sum()), 'of', len(q)); side = np.abs(d[:, 0]) > .61          # its middle makes room for beam and panel, its sides become pressed panels
            stamp(q[side & ~gone], m[side & ~gone], BLACK, p['bone'], 'rear side', {0: (.36, .20, [POCKET], 0), 1: (.20, .33, [POCKET], 1), 2: (.30, .30, [RIVETS], 0)}); stamp(q[~side & ~gone], m[~side & ~gone], BLACK, p['bone'], 'rear tray', {1: (.30, .16, [GROOVES], 0), 2: (.30, .30, [POCKET], 0)})
            q, m = at_planes(clear(v[wing], n[wing], P), n[wing], ((2, .30), (1, 1.45), (2, .10))); e = q.mean(1); low = (e[:, 2] < .30) & ~((e[:, 1] > 1.45) & (e[:, 2] > .10)) & (e[:, 1] > .90)          # black: the strip along the hood's gap, and the corner by the headlight, where it comes out in a hit; and all behind the wing's rear end, where bare metal with holes shone out of the door's gap (build 22)
            stamp(q[low], m[low], METAL, p['bone'], 'inner wing', {0: (.40, .26, [POCKET, SLOTS], 0), 1: (.24, .26, [POCKET], 0), 2: (.30, .12, [RIVETS], 0)}); stamp(q[~low], m[~low], BLACK, p['bone'], 'inner wing', {}); continue
        if t == 'tubs': stamp(v, n, BLACK, p['bone'], 'arch liner', {0: (.22, .22, [RIBS], 0), 1: (.22, .22, [RIBS], 0), 2: (.22, .22, [RIBS], 0)}); continue
        if t == 'enginebay' and s == '1f': put(p, core(v, n, 'chassis')); continue
        more = {}
        if t.startswith('exhaust_'): more['surf'] = STEEL
        elif t == 'engine_block': more['surf'] = CAST
        new.append(dict(p, **more))
    # the mod's drivetrain, seen from below and through the arches
    kinds = dict(fueltank=BLACK, transmission=CAST, transfercase=CAST, diff_F=CAST, driveshaft=STEEL, driveshaft_F=STEEL); seen = set()
    for p in pickle.load(open(base, 'rb')):
        t = p['mesh'].replace('amggt_', '')
        if t not in kinds or (t, len(p['pos'])) in seen: continue
        seen.add((t, len(p['pos']))); v = game(p['pos']); f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); l = np.linalg.norm(f, axis=1); k = l > 1e-10; v, f, l = v[k], f[k], l[k]; n = np.repeat((f / l[:, None])[:, None], 3, 1) if p['nrm'] is None else p['nrm'][k] * TURN; w = (f[:, None] * n).sum((1, 2)) < 0; v[w], n[w] = v[w][:, ::-1], n[w][:, ::-1]; new.append(dict(kind='trim', surf=kinds[t], bone='chassis', pos=v.reshape(-1, 3), nrm=n.reshape(-1, 3), tris=np.arange(3 * len(v)).reshape(-1, 3), tag='drivetrain'))
    front(); rear()
    for q in F.out: q['tag'] = q['tag'].replace('r8_new_', ''); q.pop('w', None)
    by = {}; [by.__setitem__(q['tag'], by.get(q['tag'], 0) + len(q['tris'])) for q in F.out]; D['parts'] = roomy(without(backs(settle(round_off(supple(new + F.out), lambda p: p['kind'] in ('paint', 'glass', 'lamp_glass') or shell(p)))))); D['rounded'] = True;          # rounded first: a hollow panel sinks a little, and an inside made before would come through it
    print('drivetrain:', sorted(seen)); print('new and stamped:', by); print('triangles', n0, '->', sum(len(p['tris']) for p in D['parts'])); pickle.dump(D, open(dst, 'wb'))
if __name__ == '__main__': main()
