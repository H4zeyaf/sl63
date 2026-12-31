"""Step 1b of the SL63: the underside, and what a crash lays bare. Run between sl63_parts.py and sl63_build.py.

  python -I mods/sl63/src/sl63_wreck.py <open.pkl> <parts.pkl> <out parts.pkl>

As on the GT63 (gt63_wreck.py, whose plain-sheet and splitting tools this uses):
- the mod's own hidden parts: subframes, gearbox, transfer case, both differentials, shafts, tank, steering rack, anti-roll bars, radiator support. (All 131 shapes of the mod were looked at,
  30 December 2026: the rest is other kits. Arms, shocks, hubs and half shafts stay the Zion's: they move.) The mod names two more, SL63_bumperbar_F and SL63_radiator, whose shapes it doesn't have;
  the bar's place is in its jbeam: y 2.144 in the middle and 2.088 at |x| .57, z -.03 to .07;
- materials by the mod's own picture of the underside (etkc_main_m): bare metal, or underseal;
- behind the rear bumper the mod has an empty black shell, 13 cm of nothing before the boot's lining. Its middle is cut out for a pressed back panel with crash beam, mounts, vents and loom, modelled with
  the R8's kit (src/car-tools/r8_frame.py) to this car's room;
- insides, matt black, for whatever can be seen from behind once a panel is off: the game draws fronts only, a loose bumper would be see-through;
- flat sheets (floor, tunnel shield, arch liners, tray, shell) get pressed panels, ribs and rivets from the detail sheet all the game's cars share.
Pieces of kind 'frame' carry their own place on the detail sheet ('uv', slot 28).
"""
import os, pickle, sys; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', ROOT + '/mods/amg-gt63/src', ROOT + '/mods/sl63/src']
import numpy as np
import r8_frame as F
from r8_frame import SLOTS, POCKET, GROOVES, BOLTS, PLAIN, RIVETS, RIBS, VENT, HORN, METAL, SHINY, STEEL, BLACK, RUBBER, CABLE, beam, box, bolt, frames, lathe, line, loft, plates, rounded, tube
from gt63_wreck import at_planes, stamp, supple
from sl63_frame import game, TURN, JOINT
import gt63_shape; from gt63_shape import backs, round_off; from hidden_check import without
from unpuff import settle
gt63_shape.LOOSE.update(boot=('boot', 'boot_mesh', 'brakelight_m1', 'spoiler'), door_l=('door_dside_f', 'doorcard_dside_f', 'window_lf'), door_r=('door_pside_f', 'doorcard_pside', 'window_rf'), mirror_l=('mirror_l', 'mirror_glass_l'), mirror_r=('mirror_r', 'mirror_glass_r'), archliner_l=('archliner_lf',), archliner_r=('archliner_rf',), exhaust=('exhaust_midsec_mesh', 'exhaust_pipe_lr', 'exhaust_pipe_rr'))
ALU, DARK = '99', '2d'          # cast aluminium (METAL is the rough sheet), and dark grey: underseal, painted steel. BLACK is quite black, a floor in it shows nothing of its panels
PULL = dict(subframe_F=ALU, subframe_R=ALU, diff=ALU, diff_F=ALU, driveshaft=STEEL, driveshaft_F=STEEL, transmission=ALU, transfercase=ALU, fueltank=METAL, steeringbox=ALU, swaybar_F=DARK, swaybar_R=DARK, radsupport=METAL)

BAR = (lambda x: 2.156 - .19 * np.asarray(x) ** 2, .56)          # the front bar, where the mod's jbeam has it
def front():
    way = BAR; beam(way, 1, -.028, .070, .046, METAL, 'beam'); z = .021
    x = .40; y1 = float(way[0](x)) - .046; y0 = 1.985          # crash cans to the radiator support
    box((x, (y0 + y1) / 2, z), (.078, y1 - y0, .070), METAL, 'cans', .010); box((x, y0 + .001, z), (.122, .010, .115), METAL, 'cans', .003); box((x, y0 + .45 * (y1 - y0), z), (.088, .010, .080), METAL, 'cans', .0045)
    for a in (-1, 1):
        for b in (-1, 1): bolt((x + a * .049, y0 + .006, z + b * .045), (0, 1, 0), .0072)
    for q in (.34, .46): bolt((q, float(way[0](q)) - .010, z), (0, 1, 0), .006)
    lathe((.22, float(way[0](.22)) - .011, z), (0, 1, 0), [(.019, 0), (.019, .011), (.012, .013), (.011, .002)], SHINY, 'eye', both=False); lathe((.22, float(way[0](.22)) - .0095, z), (0, 1, 0), [(.0112, 0)], BLACK, 'eye', both=False)
    for x in (.16,): lathe((x, 2.075, -.075), (0, 1, 0), [(.034, 0), (.043, .004), (.043, .014), (.040, .018)], BLACK, 'horns', 24, HORN); box((x, 2.069, -.040), (.022, .012, .036), SHINY, 'horns', .002); bolt((x, 2.094, -.075), (0, 1, 0), .006)

PANEL, HALF, LOW, HIGH = 2.168, .565, -.030, .340          # the back panel: how far back, half its width, from and to
SHELL = lambda x: np.interp(np.abs(x), (0, .1, .2, .3, .4, .5, .6, .7, .8, .9), (2.262, 2.258, 2.250, 2.238, 2.220, 2.200, 2.150, 2.090, 1.960, 1.750))          # the mod's black shell, measured
def rear():
    # pressed back panel in three fields, seams between them
    h = HIGH - LOW; m = (HIGH + LOW) / 2
    plates([((.1420, -PANEL, m), (.280, .016, h), POCKET, 1, METAL, 'back panel'), ((.4240, -PANEL + .004, m), (.280, .016, h), GROOVES, 0, METAL, 'back panel')])
    for x in (.0, .2835): box((x, -PANEL - .010, m), (.020, .010, h - .02), METAL, 'back panel', .003, face={'-y': (BOLTS, 1)}, both=x > 0)
    # its frame out to the shell: posts at the sides, ledges above and below
    e = float(SHELL(HALF)); box((HALF + .006, -(PANEL - .020 + e + .006) / 2, m), (.026, e + .006 - PANEL + .020, h + .03), METAL, 'back frame', .005, face={'-y': (RIVETS, 1)})
    for z, r in ((HIGH + .006, BOLTS), (LOW - .008, PLAIN)):          # curved like the shell
        q = np.linspace(-HALF, HALF, 25)
        for a, b in zip(q[:-1], q[1:]):
            ya, yb = -float(SHELL(a)) - .004, -float(SHELL(b)) - .004; i = -PANEL + .02; w = .022 / 2
            for s, k in ((1, 1), (-1, -1)): F.add([[a, i, z + s * w], [b, i, z + s * w], [b, yb, z + s * w], [a, i, z + s * w], [b, yb, z + s * w], [a, ya, z + s * w]], [[0, 0, k]] * 6, [PLAIN[:2]] * 6, METAL, 'back frame', both=False)
            n = np.array([yb - ya, -(b - a), 0.]); n /= np.linalg.norm(n); u = lambda x: (x + HALF) / (2 * HALF); U = lambda x, t: F.on(r, np.array(u(x)), np.array(t)); F.add([[a, ya, z - w], [b, yb, z - w], [b, yb, z + w], [a, ya, z - w], [b, yb, z + w], [a, ya, z + w]], [n] * 6, [U(a, 1), U(b, 1), U(b, 0), U(a, 1), U(b, 0), U(a, 0)], METAL, 'back frame', both=False)
    # crash beam on its mounts
    way = (lambda x: 2.300 - .30 * np.asarray(x) ** 2, .60); beam(way, -1, .030, .128, .044, METAL, 'beam'); z = .079; x = .43; y1 = float(way[0](x)) - .044
    box((x, -(PANEL + y1) / 2, z), (.080, y1 - PANEL, .070), METAL, 'cans', .006); box((x, -PANEL - .008, z), (.135, .010, .125), METAL, 'cans', .003); box((x, -(PANEL + .55 * (y1 - PANEL)), z), (.090, .010, .080), METAL, 'cans', .0045)
    for a in (-1, 1):
        for b in (-1, 1): bolt((x + a * .054, -PANEL - .013, z + b * .050), (0, -1, 0), .0070)
    for q in (.37, .49): bolt((q, -float(way[0](q)) + .010, z), (0, -1, 0), .006)
    lathe((.24, -float(way[0](.24)) + .011, z), (0, -1, 0), [(.018, 0), (.018, .011), (.012, .013), (.011, .002)], SHINY, 'eye', both=False); lathe((.24, -float(way[0](.24)) + .0095, z), (0, -1, 0), [(.0110, 0)], BLACK, 'eye', both=False)
    # air vents, cable loom with clips and its plugs, bolts, rubber plugs
    plates([((.475, -PANEL - .002, .255), (.120, .014, .080), VENT, 0, BLACK, 'vents')])
    P = line([(-.535, -PANEL - .030, .300), (-.40, -PANEL - .020, .205), (-.20, -PANEL - .018, .188), (0, -PANEL - .022, .194), (.20, -PANEL - .018, .188), (.40, -PANEL - .020, .205), (.535, -PANEL - .030, .300)], 8); tube(P, .0070, CABLE, 'loom', 10, both=False)
    for q, zz in ((.10, .1905), (.30, .1945)): lathe((q - .006, -PANEL - .0185, zz), (1, 0, 0), [(.0105, 0), (.0105, .012)], BLACK, 'loom', 10)
    for q, zz in ((.070, .275), (.210, .275), (.070, .000), (.210, .000)): lathe((q, -PANEL - .008, zz), (0, -1, 0), [(.020, 0), (.018, .003), (.008, .0035)], RUBBER, 'plugs', 16)
    for q, zz in ((.35, .315), (.53, .160), (.53, -.005), (.35, -.005)): bolt((q, -PANEL - .004, zz), (0, -1, 0), .0058)
    # the guides the bumper clips into, under the lamps
    for zz, hh in ((.300, .030), (.060, .022)):
        q = np.array([.600, .660, .720, .780, .830, .870]); P = line([(a, -float(SHELL(a)) - .012, zz) for a in q], 4); T, U, V = frames(P); O, M = rounded(.022, hh, .004, 3); O_ = P[:, None] + V[:, None] * O[None, :, :1] + U[:, None] * O[None, :, 1:]; N = V[:, None] * M[None, :, :1] + U[:, None] * M[None, :, 1:]; loft(np.swapaxes(O_, 0, 1), np.swapaxes(N, 0, 1), BLACK, 'guide')
        for i in range(2, len(P) - 1, 4): nn = np.array([-T[i, 1], T[i, 0], 0]); nn *= -np.sign(nn[1]); bolt(P[i] + nn * .011, nn, .0055)
    # rubber straps that hold the silencers
    for y in (-1.80, -2.03): box((.545, y, .018), (.030, .026, .040), RUBBER, 'hangers', .006); box((.545, y, .038), (.080, .030, .006), METAL, 'hangers', .002)

def under(base, P):
    """the mod's hidden parts, in the game's place"""
    out = []; told = {}; seen = set()
    for p in pickle.load(open(base, 'rb')):
        t = p['mesh'].replace('SL63_', '')
        if t not in PULL or (t, p['mat'], len(p['pos'])) in seen: continue
        seen.add((t, p['mat'], len(p['pos']))); v = p['pos'].astype(float); f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); l = np.linalg.norm(f, axis=1); k = l > 1e-10; v, f, l = v[k], f[k], l[k]; n = np.repeat((f / l[:, None])[:, None], 3, 1) if p['nrm'] is None else p['nrm'][k] / (np.linalg.norm(p['nrm'][k], axis=2)[..., None] + 1e-12)
        flip = (f[:, None] * n).sum((1, 2)) < 0; v[flip] = v[flip][:, ::-1]; n[flip] = n[flip][:, ::-1]; v, n = game(v), n * TURN; c = v.mean(1); s = PULL[t]
        if t == 'swaybar_R' or t == 'swaybar_F': k = np.abs(c[:, 0]) < .60; v, n = v[k], n[k]          # the ends hang on arms that move
        if t == 'radsupport':
            if p['mat'].endswith('vivace_engine'): s = BLACK          # the frame round the radiator
            else: k = ~((v[:, :, 1].min(1) > 2.00) & (c[:, 2] > -.06) & (c[:, 2] < .10)); v, n = v[k], n[k]          # its bar: the modelled one is there
        if t in ('fueltank', 'subframe_R', 'subframe_F', 'radsupport'):          # the flat ones: pressed panels
            stamp(v, n, s, 'chassis', t, {2: (.30, .26, [GROOVES] if t == 'fueltank' else [POCKET], 1)} if t != 'radsupport' else {1: (.24, .10, [RIVETS], 0)})
        else: out.append(dict(kind='trim', surf=s, bone='chassis', pos=v.reshape(-1, 3), nrm=n.reshape(-1, 3), tris=np.arange(3 * len(v)).reshape(-1, 3), tag='under_' + t))
        told[t] = told.get(t, 0) + len(v)
    print('from the mod:', told); assert set(told) == set(PULL), set(PULL) - set(told); return out

def insides(rounded_off):
    """the parts with their insides. The near model is rounded off, the middle one is not (no room in the archive): each gets insides that lie behind its own surface"""
    from sl63_build import shell, PARTS_OF_THE_TOP, BETWEEN
    P = pickle.load(open(sys.argv[3], 'rb'))['parts']
    if rounded_off: before = P; P = settle(before, round_off(P, lambda p: p['kind'] in ('paint', 'glass', 'lamp_glass') or shell(p)))          # never far from the mod's own shape: the silver strip behind the doors had become a blob (the author, build 15)
    bar = np.concatenate([p['pos'][p['tris']].mean(1) for p in P if p['tag'] == 'carrier']); no = lambda p: p['bone'] in PARTS_OF_THE_TOP or p['tag'].startswith('soft') or p['tag'] in BETWEEN          # the top folds, the struts stretch
    L = []; say = lambda *a: L.append(' '.join(map(str, a))); o = without(backs([p for p in P if not no(p)], say), say)
    from scipy.spatial import cKDTree
    T = cKDTree(bar)
    for p in o:
        if p['tag'] == 'inside' and p['bone'] == 'chassis': p['tris'] = p['tris'][T.query(p['pos'][p['tris']].mean(1))[0] > .0015]
    return o + [p for p in P if no(p)], L

PIPE = -1.43          # where the Zion's exhaust comes apart: pipes from the engine to here in one, from here a silencer at each side
def loosen(P):
    """what comes off by itself on the game's cars gets joints of its own here too, instead of being one with the floor (up to build 15 the Zion's empty parts fell off, unseen, and ours stayed): front arch liners, exhaust"""
    o = []; told = {}
    for p in P:
        v, n = p['pos'][p['tris']], p['nrm'][p['tris']]; c = v.mean(1); L = [(slice(None), None)]
        if p['tag'] == 'arch liner' and p['bone'] == 'chassis': k = c[:, 1] > 0; L = [(k & (c[:, 0] < 0), 'archliner_lf'), (k & (c[:, 0] >= 0), 'archliner_rf'), (~k, 'chassis')]
        elif p['tag'].startswith('exhaust_') and p['bone'] == 'chassis': assert p.get('uv') is None; v, n = at_planes(v, n, ((1, PIPE),)); c = v.mean(1); k = c[:, 1] < PIPE; L = [(~k, 'exhaust_midsec_mesh'), (k & (c[:, 0] < 0), 'exhaust_pipe_lr'), (k & (c[:, 0] >= 0), 'exhaust_pipe_rr')]
        else: o.append(p); continue
        for k, bone in L:
            if not k.any(): continue
            q = dict(p, bone=bone, pos=v[k].reshape(-1, 3), nrm=n[k].reshape(-1, 3), tris=np.arange(3 * int(k.sum())).reshape(-1, 3)); told[bone] = told.get(bone, 0) + int(k.sum())
            if p.get('uv') is not None: q['uv'] = p['uv'][p['tris']][k].reshape(-1, 2)
            o.append(q)
    print('parts of their own:', told); return o
def main():
    base, src, dst = sys.argv[1:4]; D = pickle.load(open(src, 'rb')); F.out.clear(); new = []; n0 = sum(len(p['tris']) for p in D['parts']); cut = 0.
    size = lambda v: float(np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum() / 2)
    for p in D['parts']:
        t = p['tag']; v, n = p['pos'][p['tris']], p['nrm'][p['tris']]
        if t in ('floor', 'floor_metal') or t == 'body' and p['kind'] == 'trim' and p['surf'] == '09':
            back = v[:, :, 1].max(1) < -1.72          # the shell behind the bumper
            q, m = at_planes(v[back], n[back], ((0, -HALF), (0, HALF), (2, LOW), (2, HIGH), (2, .30), (1, .022 - PANEL))); c = q.mean(1); f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); f /= np.linalg.norm(f, axis=1)[:, None] + 1e-12
            mid = (np.abs(c[:, 0]) < HALF) & (c[:, 2] > LOW) & (c[:, 2] < HIGH) & (c[:, 1] < .022 - PANEL); cut += size(q[mid])
            side = ~mid & (np.abs(c[:, 0]) >= HALF) & (c[:, 2] < .30) & (c[:, 2] > -.17) & (c[:, 1] < -SHELL(c[:, 0]) + .05) & (np.abs(c[:, 0]) < .90)
            turned = (f[:, None] * m).sum((1, 2)) < 0; m = np.where(turned[:, None, None], f[:, None], m)          # which side is seen is said by the winding: stamp() would turn them to the normals
            stamp(q[side], m[side], METAL, 'chassis', 'rear side', {0: (.36, .20, [POCKET], 0), 1: (.36, .20, [POCKET], 0)})
            low = ~mid & ~side; rest = np.concatenate([v[~back], q[low]]), np.concatenate([n[~back], m[low]])
            if t == 'body': new.append(dict(p, pos=rest[0].reshape(-1, 3), nrm=rest[1].reshape(-1, 3), tris=np.arange(3 * len(rest[0])).reshape(-1, 3))); continue
            q, m = rest; f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); turned = (f[:, None] * m).sum((1, 2)) < 0; f /= np.linalg.norm(f, axis=1)[:, None] + 1e-12; m = np.where(turned[:, None, None], f[:, None], m)
            c = q.mean(1); up = np.where(c[:, 1] < -1.72, c[:, 2] > .42, c[:, 2] > .30); new.append(dict(p, tag='body', pos=q[up].reshape(-1, 3), nrm=rest[1][up].reshape(-1, 3), tris=np.arange(3 * int(up.sum())).reshape(-1, 3))); q, m = q[~up], m[~up]          # door posts and the like show in the gaps of the closed car: black as they were
            stamp(q, m, METAL if t == 'floor_metal' else DARK, 'chassis', 'floor', {2: (.40, .46, [POCKET, GROOVES], 1), 1: (.30, .16, [GROOVES], 0), 0: (.30, .16, [GROOVES], 0)}); continue
        if t == 'heatshield': stamp(v, n, METAL, p['bone'], 'tunnel shield', {2: (.16, .30, [GROOVES], 1), 0: (.30, .16, [GROOVES], 0)}); continue
        if t == 'tubs': stamp(v, n, BLACK, p['bone'], 'arch liner', {0: (.22, .22, [RIBS], 0), 1: (.22, .22, [RIBS], 0), 2: (.22, .22, [RIBS], 0)}); continue
        if t == 'undertray': stamp(v, n, DARK, p['bone'], 'tray', {2: (.35, .30, [POCKET, GROOVES], 1)}); continue
        if t == 'enginebay' and p['kind'] == 'paint':          # the painted bar over the radiator: the mod has it from behind only
            f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); f /= np.linalg.norm(f, axis=1)[:, None] + 1e-12; k = (f[:, 1] < -.4) & (v[:, :, 1].min(1) > 1.90) & (v[:, :, 2].min(1) > .20); new.append(dict(p, tag='carrier', pos=(v[k] - f[k][:, None] * .0010)[:, ::-1].reshape(-1, 3), nrm=np.repeat(-f[k], 3, 0), tris=np.arange(3 * int(k.sum())).reshape(-1, 3)))
        new.append(dict(p, surf=STEEL) if t.startswith('exhaust_') else dict(p, surf=ALU) if t == 'engine_block' else p)
    new += under(base, D['parts']); front(); rear()
    for q in F.out: q['tag'] = q['tag'].replace('r8_new_', ''); q.pop('w', None)
    by = {}; [by.__setitem__(q['tag'], by.get(q['tag'], 0) + len(q['tris'])) for q in F.out]; D['parts'] = loosen(new + supple(list(F.out)))
    print('shell behind the bumper: %.2f square metres cut out' % cut); print('new and stamped:', by); pickle.dump(D, open(dst, 'wb'))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as X: (D['parts'], a), (D['round'], b) = X.map(insides, (False, True))
    print(*a, 'rounded off:', *b, sep='\n   '); print('triangles', n0, '->', sum(len(p['tris']) for p in D['parts']), 'rounded off', sum(len(p['tris']) for p in D['round'])); pickle.dump(D, open(dst, 'wb'))
if __name__ == '__main__': main()
