"""Step 2 of the SL63: write the three models on the Zion Cabrio's, and lamps.json for make_addon.py.

  bash mods/sl63/src/build.sh <out folder>          (or: sl63_build.py <parts.pkl> <out folder> [shapes | far | _hi | _mid])

The GT63's writer (gt63_build.py), with the Zion's meshes and materials, and the soft top: its joints carry the mod's panels rigidly, and
the donor's balls around the meshes are widened to everywhere the roof's movement takes them (sl63_roof.py).
"""
import collections, json, os, pickle, struct, sys; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); ROOT = os.path.abspath(HERE + '/../../..').replace('\\', '/')
sys.path[:0] = [ROOT + '/src/car-tools', ROOT + '/mods/amg-gt63/src', HERE]
import numpy as np
import r8_grain, r8_scratch, sl63_finish, sl63_people
import zones
from zft import Zft, decode
from zft_write import Mesh, Writer, block_list, index_blob, rigid, relief
from crash_joints import follow, places, stiff, table
from r8_build import look, thinner, weld, groups, move_bones
from joint_names import lost, sort
from hinges import rehang, solid, tough, wheels; from lamps_off import forget, stand_in
from gt63_shape import round_off, visible
from gt63_build import Dents, glow, pieces, common, homes, is_inside, cover, BODY, GLASS, LAMP, GLOW, CLEAR
from sl63_frame import DONOR, JOINT, LEVELS
import sl63_roof

PARTS_OF_THE_TOP = {*JOINT.values(), 'windscreen_r', 'roof_cover'}
MOST_V, MOST_T = 50000, 55000
FULL_V, FULL_T = 57000, 62000          # the near models, whole car: as far as the GT63 filled them (seen in the game)
BETWEEN = 'strut', 'hinge'          # one end on the body, the other on the boot lid
# the Zion's materials by what they are for (0 paint, 1 trim and metal, 5 cabin and seats), per model; the middle one has a second level of its own
CLASS = {'_hi': {0: 0, 1: 1, 5: 5, 8: 5}, '_mid': {0: 0, 1: 1, 4: 5, 8: 5, 27: 0, 28: 1, 31: 5, 34: 5}, '': {0: 0, 1: 1}}
# section 1's nearly empty meshes take the paint's and the trim's material: same shader, same layout
ONE = {'_hi': {0: 1, 2: 1, 7: 1, 3: 5}, '_mid': {0: 1, 2: 1, 6: 1, 3: 4}, '': {}}          # section 2's: those with a single joint for all points take the engine bay
SAME = {'_hi': {2: 1, 3: 0, 5: 0, 7: 0, 9: 1}, '_mid': {2: 1, 3: 0, 4: 0, 6: 0, 9: 1, 31: 27, 33: 28}, '': {}}
BUDGET = dict(softtop=10 ** 6, rig=3500, steeringwheel=14000, frame=10 ** 6, cabin=92000, engine=50000, head=18000, tail=17000, shell=60000, outside=40000, paint=10 ** 6, glass=10 ** 6)
SHELL = ('body', 'door_', 'trunk', 'spoiler', 'fender', 'mirror_', 'exhausttips', 'hood', 'bumper')
def shell(p): return p['kind'] == 'trim' and p['tag'].startswith(SHELL)
def group_of(p):
    b, t = p['bone'], p['tag']
    if t == 'softrig': return 'rig'
    if t.startswith('soft') or t == 'backlight': return 'softtop'
    if p['kind'] == 'frame': return 'frame'
    if p.get('shell'): return 'shell'
    if p['kind'] == 'glass': return 'glass'
    if p['kind'] == 'paint': return 'paint'
    if t.startswith('steeringwheel'): return 'steeringwheel'
    if p['kind'] == 'cabin': return 'cabin'
    if t.startswith('headlight'): return 'head'
    if t.startswith('taillight'): return 'tail'
    if b == ENGINE: return 'engine'
    return 'outside'
WHEELS = dict(wheel_lf=(.357, .275), wheel_rf=(.357, .275), wheel_lr=(.357, .300), wheel_rr=(.357, .300))
# sideways: the Zion's wheels stand further out than the SL63's arches, whose widest place is .956 from the middle
PLACE = dict(sus_mp_car_lf=.034, sus_mp_car_rf=-.034, sus_mp_car_lr=.025, sus_mp_car_rr=-.025)
BODYWORK = 'wing_lf', 'wing_rf'          # part of the body, like the rear wings (GT63: as parts of their own every knock tore them off)
# how hard a hit takes a part off (tough() in hinges.py). The game's cars have 100 on everything: gone at a touch, before anything has bent. The one its makers tuned by hand, the Vectre, has 5000 on what may come off
# and 300 on the mirrors: ours crumples first and loses its panels in a real crash. Below 0 never: what has no shape here (the Zion's radiator, tank and engine fell off unseen), the folding top, and since build 24 the
# bumpers: a Mansory one that came off was not back after a repair (the author chose this over losing none but the stock ones)
TOUGH = {**dict.fromkeys(BODYWORK, -1.), **dict.fromkeys(('door_dside_f', 'door_pside_f', 'exhaust_midsec_engineRev'), 5000.), **dict.fromkeys(('bumper_f', 'bumper_r', 'bonnet', 'boot'), -2.), **dict.fromkeys(('archliner_lf', 'archliner_rf', 'exhaust_pipe_lr', 'exhaust_pipe_rr'), 2500.),
         **dict.fromkeys(('mirror_l', 'mirror_r', 'plate_f', 'plate_r'), 300.), **dict.fromkeys(('radiator', 'fuel_tank', 'engineblock', 'engine_fan_mesh', 'cargo_volume', 'roof_cover', 'convertible_roof', 'softtop_lowlod'), -1.)}
LIVE, PRINTED = 0xa800afccf01aa36b, 0xe1bde819a33b697b          # the sheet the game draws its gauges on, and the one sl63_face.py takes its colours from
LOOSE_PARTS = 'archliner_lf', 'archliner_rf', 'exhaust_midsec_mesh'          # with dent zones of their own that come off with them
GONE = ()
# The Zion's glow mesh can only name joints up to 255, its tail lamps are 351 and 353, and its middle model has none at all: there the bars were drawn as reflectors and only the
# points of light shone, a string of fairy lights (build 06). Eight of the game's cars have the same mesh with two bytes a joint; the Windsor Drop's is the pattern.
# (section, mesh) per model and level: the Zion's own, and in the middle model a mesh of a few triangles we have no use for. Then the glow material's number
GLOWS = {('_hi', 0): ((0, 4), 6), ('_mid', 0): ((0, 5), 7), ('_mid', 1): ((0, 5), 7)}
WINDSOR = HERE + '/../work/donors/windsor2'
def glow_mesh(w, z, L, i, mat, tz):
    """level L's mesh number i becomes a glow mesh laid out like the Windsor's. -> its slots"""
    g = z.lod[L][i]; tg = next(h for h in tz.lod[0] if tz.mats[h['mat']]['shader'] in GLOW); at = lambda q, h: q.p(q.u64(q.p(q.u64(h['off'] + 8)) + 0x40)); a, b = at(z, g), at(tz, tg); assert z.mats[mat]['shader'] in GLOW
    w.d[a:a + 0x139] = tz.d[b:b + 0x139]; assert w.d[z.p(z.u64(g['off'] + 0x40)) + 12] == 0x80; g['mat'] = mat; struct.pack_into('<H', w.d, z.p(z.u64(g['M'] + 0x20)) + 2 * g['geo'], mat); w.tpl[L, i] = tz, tg; return decode(tz, tg)['slots']

# the glow shader's light is a picture (1918f352de57c135, linear .18 to 1 between y .51 and .63 at x .5): a place on it is a brightness
def spot(surf): y = np.interp((LEVELS[int(surf[1:])] ** (1 / 2.2)) * 255, (118, 145, 202, 247, 255), (.512, .54, .57, .60, .66)); return {28: (.5, float(y))}
# the lower row of the tail lamp only lights on the brakes. The Zion has no lamp for that: two of its joints without a use get the names, and a place on the list of joints that can shine from two that hold no lamp.
# Areas in square metres, near model: with the numbers in pack.sh they make the brightness. The reversing lamps' takes in what their number in the sheet was, the brakes have their lines there now
SPARE = {'strut_male_target_lr': 'brakelight_l', 'strut_male_target_rr': 'brakelight_r'}
# a car with joints of these two names gets the game's part for a spoiler that moves (src/car-tools/spoiler.h). `struts` only has to be there. HINGE: just ahead of the spoiler's front edge, which is curved: further back its ends dip into the lid
MOVES = {'mod_spoiler_attach': 'spoiler', 'brakelight_m2_glass': 'struts'}; HINGE = np.array([0., -1.925, .550]); CAN_MOVE = 0xd077          # the flags of the donor's joints that turn and shift
CRUISE, BRAKE = 16., 26.5          # degrees. Speeds (the BeamNG mod's): up from 65 km/h, down below 50, on the brakes from 50
SEATS = {'boot_mesh': ('brakelight_l', .0763), 'bodyshell': ('brakelight_r', .0763)}; AREAS = {'reversinglight_l': .0840, 'reversinglight_r': .0840}

def bars(parts, step=.010):
    """the tail lamps' points of light: one row along each of the two bars, a point every 10 mm. glow() takes each of their 106 small pieces for a bar of its own"""
    o = {}; rows = collections.defaultdict(list)
    for p in parts:
        if p['tag'] == 'prism': rows[p['bone']].append(p['pos'][p['tris']].reshape(-1, 3))
    for b, V in rows.items():
        V = np.concatenate(V); q = r8_scratch.points(V, np.arange(len(V)).reshape(-1, 3), .003)[0]; way = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][0]; t = (q - q.mean(0)) @ way; c = np.linspace(t.min(), t.max(), 24); mid = np.array([q[np.abs(t - x) < .02].mean(0) for x in c])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]; at = np.linspace(0, s[-1], int(round(s[-1] / step)) + 1); o[b] = np.stack([np.interp(at, s, mid[:, i]) for i in range(3)], 1).round(3).tolist()
    return o

def shapes(parts, ix, rounded):
    """-> the near, middle and far models' parts. The top is left out of the look for what can't be seen: with the roof down one sees into the whole cabin, and the roof itself moves"""
    def whole(L, apart=()): L = [weld(dict(p, bone=ix[p['bone']], w=None, uv=p.get('uv') if p['kind'] == 'frame' else None)) for p in L]; return groups([p for p in L if p['kind'] == 'frame']) + [g for t in ('', 'softtop', 'softrig', 'softfine', 'softcloth', *BETWEEN, *apart) for g in groups([p for p in L if p['kind'] != 'frame' and (p['tag'] if p['tag'] in ('softtop', 'softrig', 'softfine', 'softcloth', *BETWEEN, *apart) else '') == t])]
    # the middle model without the rounding: the three models share the 30.6 MB (packed) of the convertibles' archive, both rounded were 0.2 MB too much
    full = whole(rounded); parts = [p for p in parts if p['tag'] != 'softfine']; rounded = [p for p in rounded if p['tag'] != 'softfine']; plain = whole(parts, ('enginebay', 'engine_block'));          # the top's pins and seams (sl63_top.py) only from near: the archive is full
    flaps = ix[JOINT['flap_l']], ix[JOINT['flap_r']]; inner = lambda p: p['tag'] in ('softrig', 'enginebay', 'engine_block') or p['tag'] == 'softtop' and p['bone'] not in flaps          # from some metres away: the linkage and the brackets inside the top, a third and half of their triangles, and the engine bay under the hood three in five (.5 MB over the archive otherwise, with the screens)
    rig = [p for p in plain if inner(p)]; less, = thinner(rig, (.3,), lambda p: 1. if p['tag'] == 'softrig' else 2. if p['tag'].startswith('engine') else 1.7); print('inside the top and under the hood, middle model:', sum(len(p['tris']) for p in rig), '->', sum(len(p['tris']) for p in less)); plain = [p for p in plain if not inner(p)] + less
    count = lambda L: sum(len(p['tris']) for p in L); print(f"the whole car, nothing left out or thinned: {sum(len(p['tris']) for p in parts):,} triangles, close model rounded off {count(full):,}, middle {count(plain):,}")
    stays = {*PARTS_OF_THE_TOP, 'boot_mesh', 'spoiler'}; top = [p for p in rounded if p['bone'] in stays]; P = visible([p for p in rounded if p['bone'] not in stays]) + top          # the lid too: its tray shows when the spoiler is up
    P = [p for p in P if p['tag'] != 'inside']          # they lie .8 mm behind the paint: thinned, both come out through each other (build 12: black shards on the rear bumper from afar)
    P = [weld(dict(p, bone=ix[p['bone']], w=None, uv=p.get('uv') if p['kind'] == 'frame' else None)) for p in P]; new = groups([p for p in P if p['kind'] == 'frame']); P = [p for p in P if p['kind'] != 'frame']; P = [dict(p, shell=True) for p in groups([p for p in P if shell(p)])] + groups([p for p in P if not shell(p) and not p['tag'].startswith('soft') and p['tag'] not in BETWEEN]) + groups([p for p in P if p['tag'] == 'strut']) + groups([p for p in P if p['tag'] == 'hinge']) + groups([p for p in P if p['tag'] in ('softtop', 'softrig')]) + groups([p for p in P if p['tag'] == 'softcloth']) + new
    have = collections.Counter(); [have.update({group_of(p): len(p['tris'])}) for p in P]; ratio = {k: min(1., BUDGET[k] / max(n, 1)) for k, n in have.items()}
    print('thinning', {k: f'{have[k]} -> {int(have[k] * ratio[k])}' for k in have})
    share = lambda p: ratio.get(group_of(p), 1.) * (.35 if group_of(p) in ('engine', 'cabin', 'frame', 'steeringwheel') else 1.75)          # from afar: what is inside gives its triangles to the outside (the grille had lost its bars)
    mid1, = thinner(P, (.15,), share);          # from afar. .28 up to build 11: 115,000 triangles where the Zion has 24,000, and with the underside the three models were 1 MB over the archive
    far, = thinner(P, (.09,), share); print('full', sum(len(p['tris']) for p in full), 'mid', sum(len(p['tris']) for p in mid1), 'far', sum(len(p['tris']) for p in far))
    return full, plain, mid1, far

def stretched(p):
    """points of a boot strut or hinge arm -> how far each goes with the lid: 0 at the body, 1 at the lid. The strut's cylinder keeps its length, the rod comes out of it"""
    y, z = sl63_roof.beam(p['pos'])[:, 1:].T
    if p['tag'] == 'strut': return np.interp(z, (.625, .832, .885), (0, .25, 1))
    a, b = np.array([1.7175, .747]), np.array([1.639, .917]); return np.clip((np.c_[y, z] - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)

def swing(z, d, top):
    """for every joint that turns: where it can take a point (the balls of the triangle groups). top: the roof's movement, {joint: (turns, places)} per frame"""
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
    h, lid, up = J[ix['spoiler']], o[ix['boot']], turn(J[ix['spoiler']], 1, 2, (-BRAKE / 2, -BRAKE)); o[ix['spoiler']] = lambda v: np.concatenate([lid(v), up(v), lid(up(v))])
    for n, (R, t) in top.items():          # the roof: the same points at every sixth of a second of its way (the shift of the joints is nothing here)
        f = lambda v, R=R, t=t: np.concatenate([v @ R[k].T + t[k] for k in (*range(0, len(t), 5), len(t) - 1)]); o.update(dict.fromkeys(fam(n), f))
    J_ = np.array([ix[n] for n in sl63_roof.JOINTS]); k = [*range(0, sl63_roof.FRAMES, 4), sl63_roof.FRAMES - 1]
    for i, n in enumerate(sl63_roof.JOINTS):          # the cloth's points follow several joints: where all of them together take it, and where this one alone would
        def g(v, own=o[ix[n]]):
            W = sl63_roof.skin(sl63_roof.beam(v)); return np.concatenate([own(v)] + [sum(W[:, i, None] * (v @ top[j][0][f].T + top[j][1][f]) for i, j in enumerate(sl63_roof.JOINTS)) for f in k])
        o[ix[n]] = g
    return o

def kept(z, b):
    """the Zion's own shapes that stay: what hangs in the wheel arches, and the wipers"""
    while b is not None:
        n = z.bones[b]['name']
        if n.startswith(('sus_', 'wiper_')) or n == 'suspension_subframe': return True
        b = z.bones[b]['parent']
    return False

def number(bone, c, hard=False):
    """a painted panel's number for scratches, as the Zion's own models have them (read 30 December 2026: the doors have two each, the front bumper six). None: no outside panel"""
    x, y, z = c.T; r = x > 0; w = np.where
    if bone == 'bonnet_mesh': return w(r, 1, 0)
    if bone == 'spoiler': return w(r, 8, 9)
    if bone == 'boot_mesh': return w(z > .47, w(r, 8, 9), w(r, 7, 6))
    if bone == 'bumper_f': return w(z > .02, w(r, 15, 14), w(z > -.2, w(r, 16, 13), w(r, 17, 12)))
    if bone == 'bumper_r': return w(z > .03, w(r, 20, 21), w(r, 19, 18))
    if bone in ('door_dside_f', 'door_pside_f'): return (24 if bone == 'door_dside_f' else 32) + (z > .4)
    if bone in ('wing_lf', 'wing_rf'): return np.full(len(c), 83 if bone == 'wing_lf' else 87)
    if bone == 'bodyshell': return w((y > .16) & (z > .5), w(r, 69, 67), w((z > .44) & (y < -.68), w(r, 78, 72), w(r, 77, 71)))
PANELS = 'bonnet_mesh', 'boot_mesh', 'spoiler', 'bumper_f', 'bumper_r', 'door_dside_f', 'door_pside_f', 'wing_lf', 'wing_rf', 'bodyshell'
def scratches(parts, stock):
    """a place of its own for every painted panel on the scratch sheet (slot 30), as on the GT63: see src/car-tools/r8_scratch.py"""
    r8_scratch.number = number; full = {}
    for p in groups([p for p in parts if p['kind'] == 'paint' and p['bone'] in PANELS]): full.setdefault(p['bone'], []).append(p)
    assert all(len(v) == 1 for v in full.values()), {k: len(v) for k, v in full.items()}; near = [(p['pos'], p['tris']) for p in parts if p['kind'] not in ('glass', 'lamp_glass')]
    o = r8_scratch.Sheet30([(b, False, p['pos'], p['nrm'], p['tris']) for b, (p,) in full.items()], {False: near, True: near}, stock)
    for v in range(6):          # no panel of the Zion faces that way: a plain spot of the splash sheet
        if not any(k[1] == v for k in o.like): o.like[-1, v] = np.array([[0, 0], [0, 0], [.416, .749]]), np.zeros(3), 0.
    return o

def reshape(far, parts):
    """the Zion's crash zones made to fit the SL63's panels (src/car-tools/zones.py, as on the GT63). With the zones as they were, the hood tore by 26 cm on paper and the front bumper by 32"""
    pts = lambda *b: np.unique(np.round(np.concatenate([p['pos'] for p in parts if p['bone'] in b and p['kind'] != 'lamp_glass' and p['tag'] not in BETWEEN]) / .004), axis=0) * .004
    lid, hood, fr, rr = pts('boot', 'boot_mesh', 'brakelight_m1'), pts('bonnet_mesh'), pts('bumper_f'), pts('bumper_r'); mirror = lambda s: pts('mirror_' + s, 'mirror_glass_' + s, 'indicator_' + s + 'm')
    # The seats stay on the Zion's zones and their points follow the joint (Dents.stiff): bending ones (builds 16 to 21) vanished at the first touch, the driver's even with every tie right
    zones.reshape(far, [((135, 48), lambda C, G: zones.sheet(C, G, lid, 2, 1, 0), 'the boot lid', lid), ((119, 32), lambda C, G: zones.sheet(C, G, hood, 2, 1, 0), 'the hood', hood),
        ((57,), lambda C, G: zones.block(C, G, fr), 'the front bumper', fr), ((60,), lambda C, G: zones.block(C, G, rr), 'the rear bumper', rr),
        *(((q,), lambda C, G, b=b: zones.shifted(C, G, pts(b)), name, pts(b)) for q, b, name in ((30, 'archliner_lf', 'left arch liner'), (31, 'archliner_rf', 'right arch liner'))),
        ((180, 99), lambda C, G: zones.block(C, G, pts('exhaust_midsec_mesh')), 'the exhaust', pts('exhaust_midsec_mesh')),
        *(((g, f), lambda C, G, s=s: zones.fitted(C, G, mirror(s)), 'mirror ' + s, mirror(s), True) for f, g, s in ((156, 75, 'l'), (169, 88, 'r')))])

def movable(z):
    d = bytearray(z.d); rec = z.p(z.u64(z.skel + 0x28))
    for b in z.bones:
        if b['name'] in MOVES.values(): struct.pack_into('<H', d, rec + 80 * b['i'] + 0x40, CAN_MOVE)
    t = table(z)          # the far model's crash table: mark 0x200 'moves by itself', as all the game's joints that move on a lid or door have it (window movers, struts: 0203). Without it a joint
    for b in z.bones if t else ():          # is put where its dent zone goes after the first hit, whatever moves it: the spoiler stood still after a touch (builds 13 to 22)
        if b['name'] in MOVES.values(): o = t[0] + 48 * b['i']; assert struct.unpack_from('<H', d, o)[0] & 0x203 == 3, b['name']; struct.pack_into('<H', d, o, struct.unpack_from('<H', d, o)[0] | 0x200)
    z.d = bytes(d)

def main():
    src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); D = pickle.load(open(src, 'rb'))
    far0 = Zft(f'{DONOR}/zion2.zft', json.load(open(DONOR + '/donor.json'))['virt'][0]); sit = {n: v + dict(D['move'])['interior'] for n, v in zip([b['name'] for b in far0.bones], places(far0))}; sit.update({k: np.asarray(v) for k, v in D['to'].items()})          # joints of the cabin in our car
    for k in ('parts', 'round'): D[k] = sl63_people.fit(D[k], sit, f'{DONOR}/zion2_hi.zft', json.load(open(DONOR + '/donor.json'))['virt'][1])          # seats and wheel to where the people sit
    for k in ('parts', 'round'): D[k] = sl63_finish.mark(D[k])          # surfaces the mod shop recolours
    D['move'] = [(n, (v[0] + PLACE.get(n, 0), v[1], v[2])) for n, v in D['move']]; assert set(PLACE) <= {n for n, _ in D['move']}
    virt = json.load(open(DONOR + '/donor.json'))['virt']; V = dict(zip(('', '_hi', '_mid'), virt)); Z = {s: Zft(f'{DONOR}/zion2{s}.zft', v) for s, v in V.items()}
    # number plate, plate lamps and reversing lamps belong to the SL63's body, on the Zion they ride on the boot lid. The dent zones are learned from the Zion as it is
    asis = Zft(f'{DONOR}/zion2_hi.zft', V['_hi']); off_lid = [rehang(z, 'boot', 'plate_r') for z in Z.values()][0]; print('on the body now, not on the boot lid:', off_lid)
    for s, z in Z.items(): forget(z, {**SPARE, **MOVES}); movable(z); print('lamps of its own', s, stand_in(z, SEATS, AREAS, Zft(f'{DONOR}/zion2_hi.zft', V['_hi'])))
    off_lid = [SPARE.get(n, n) for n in off_lid]; D['to'].update({j: D['lamps'][j].mean(0) for j in SPARE.values()}); D['to']['spoiler'] = HINGE
    reshape(Z[''], D['parts'])
    ix = {b['name']: b['i'] for b in Z['_hi'].bones}
    at = places(Z['']); D['to'].update({n: at[ix[n]] for n in ('boot_latch', 'boot_breakin', 'bonnet_latch', 'bonnet_mesh') if n in ix})
    # points of light for lamps without shapes. The doors' lamps under the armrests
    door = lambda s: (lambda q: q[(q[:, 2] < np.percentile(q[:, 2], 10))].mean(0))(np.concatenate([p['pos'] for p in D['parts'] if p['bone'] == f'doorcard_{s}']))
    puddle = {f'doorlight_{s}f': door(side) for s, side in (('l', 'dside_f'), ('r', 'pside'))}; D['to'].update({k: v for k, v in puddle.items() if k in ix})
    global ENGINE; ENGINE = ix['chassis']
    kept_in = HERE + '/../work/shapes.pkl'          # the shapes are made once per parts.pkl; then the three models can be written at the same time
    if not os.path.exists(kept_in) or os.path.getmtime(kept_in) < max(os.path.getmtime(src), os.path.getmtime(__file__)): pickle.dump(shapes(D['parts'], ix, D['round']), open(kept_in, 'wb'))
    full, plain, mid1, far = pickle.load(open(kept_in, 'rb'))
    if len(sys.argv) > 3 and sys.argv[3] == 'shapes': return
    marks = scratches(D['parts'], Zft(f'{DONOR}/zion2_hi.zft', V['_hi']))
    own = {ix[n]: n for n in BODYWORK}; shell_ = ix['bodyshell']
    for p in {id(p): p for L in (full, plain, mid1, far) for p in L}.values():
        if p['bone'] in own: p['was'] = own[p['bone']]; p['bone'] = shell_
    hard = stiff(Z['']); dents = Dents(asis, hard, Z['']); dents.moves -= {ix[n] for n in off_lid}; dents.breaks |= {ix[n] for n in LOOSE_PARTS}; dents.plan(full); dents.stiff |= {ix[f'seat_{p}_{s}f'] for p in ('base', 'back') for s in 'lr'}; dents.whole |= {ix[n] for n in off_lid}
    dents.stiff |= {ix[n] for n in (*PARTS_OF_THE_TOP, 'spoiler')}          # the top goes with its joints, never with a dent zone
    top = sl63_roof.world(Z['_hi'])
    shown = {}; near = None; sets = {('_hi', 0): full, ('_mid', 0): plain, ('_mid', 1): mid1, ('', 0): far}
    for s, z in Z.items():
        if len(sys.argv) > 3 and s != sys.argv[3].strip('far'): continue
        w = Writer(z); names = [b['name'] for b in z.bones]; delta, _ = move_bones(z, w.d, D['move'], D['to']); print(f'zion2{s}:'); follow(z, w.d, delta); solid(z, w.d, delta, ('bonnet', 'boot')); tough(z, w.d, TOUGH); wheels(z, w.d, WHEELS); w.swing = swing(z, w.d, top)
        assert all(np.linalg.norm(delta[names.index(n)]) < .002 for n in PARTS_OF_THE_TOP), 'a joint of the top was moved: the clip would put it back'
        stay = np.array([kept(z, i) for i in range(len(names))]); cls = CLASS[s]
        for L, geos in enumerate(z.lod):
            if not geos or (s, L) not in sets: continue
            new_glow = {}
            if (s, L) in GLOWS: (sec, geo), mat = GLOWS[s, L]; i = next(i for i, g in enumerate(geos) if (g['model'], g['geo']) == (sec, geo)); new_glow[i] = glow_mesh(w, z, L, i, mat, Zft(WINDSOR + '/windsor2_mid.zft', json.load(open(WINDSOR + '/donor.json'))['virt'][2]))
            I = []; put = collections.defaultdict(list); lost_parts = collections.Counter(); where = collections.Counter()
            for g in geos:          # the borrowed materials
                if s and L == 0 and g['model'] == 2 and g['mat'] in ONE[s] and z.mats[g['mat']]['shader'] in BODY: g['mat'] = ONE[s][g['mat']]; struct.pack_into('<H', w.d, z.p(z.u64(g['M'] + 0x20)) + 2 * g['geo'], g['mat']); continue
                if g['model'] == 1 and g['mat'] in SAME[s] or g['model'] == 2 and cls.get(g['mat']) == 0:
                    g['mat'] = SAME[s].get(g['mat'], g['mat'] + 1); struct.pack_into('<H', w.d, z.p(z.u64(g['M'] + 0x20)) + 2 * g['geo'], g['mat'])
            for i, g in enumerate(geos):
                if i in new_glow: I.append(dict(i=i, clear=False, sh=z.mats[g['mat']]['shader'], sec=g['model'], cls=None, mat=g['mat'], d=dict(slots=new_glow[i]), c=collections.Counter(), n=0, v=0, t=0, one=False, size=new_glow[i][20][1])); continue
                sh = z.mats[g['mat']]['shader']; d = decode(z, g); m = Mesh.of(z, g); one = z.u16(index_blob(z, g) + 2) >> 13 == 7
                if 24 not in m.raw or sh == 0xbd71bdbf or sh == 0x4d2b05e7 and 'weighted' in d: I.append(None); continue
                q = m.take(stay[m.bone[m.tris]].all(1))
                t = z.mats[g['mat']]['tex'].get(CLEAR[0]); I.append(dict(i=i, clear=bool(t) and t[1] == CLEAR[1], sh=sh, sec=g['model'], cls=cls.get(g['mat']), mat=g['mat'], d=d, c=collections.Counter(d['c24'][:, 3].tolist()) if 'c24' in d else collections.Counter(), n=len(m.tris), v=len(q.pos), t=len(q.tris), one=one, size=d['slots'].get(20, (0, 0))[1]))
                if len(q.tris):
                    q.pos = q.pos + delta[q.bone]
                    if 33 in q.raw: q.raw[33] = rigid(q.pos, q.bone).view(np.uint8).reshape(-1, 8)
                    put[i].append(q)
            usable = [q for q in I if q and (not q['one'] and q['size'] or q['one'] and s and L == 0 and q['sec'] == 2 and q['sh'] in BODY and not q['v'])]
            def biggest(mat, shaders):
                L_ = [q for q in usable if q['sh'] in shaders and (mat is None or q['mat'] == mat)]; return max(L_, key=lambda q: q['n'], default=None)
            prefer = dict(paint=biggest(0, BODY), outside=biggest(1, BODY), cabin=biggest(5 if s == '_hi' else 4, BODY), lamp=biggest(None, (0x03b27476,)), emit=biggest(None, GLOW), lamp_glass=next((q for q in usable if q['clear']), None) or biggest(None, LAMP), glass=biggest(None, GLASS))
            if L == 0: print('   meshes:', {k: (q['i'] if q else None) for k, q in prefer.items()})
            all_in = s and L == 0; most_v, most_t = (FULL_V, FULL_T) if all_in else (MOST_V, MOST_T); todo = [x for p in sets[s, L] for x in pieces(p, 4000 if all_in else 12000)]
            for p in todo:          # the grain's seams need points twice: how many it will be
                if all_in and 'points' not in p: p['lay'] = r8_grain.lay(p['pos'], p['nrm'], p['tris']) if p['kind'] in ('trim', 'cabin', 'frame') and r8_grain.has(p) else None; p['points'] = len(p['lay'][0]) if p['lay'] else len(p['pos'])
            for p in todo:          # paint: its place on the scratch sheet, which cuts some points in two
                if p['kind'] == 'paint' and p.get('was', names[p['bone']]) in PANELS: p['worn'] = marks.dress(p.get('was', names[p['bone']]), False, p['pos'], p['nrm'], p['tris'], look('paint', p['surf'])); p['points'] = len(p['worn'][0])
                else: p['worn'] = None
            for p in sorted(todo, key=lambda p: (p['tag'] != 'softcloth' and p['tag'] not in BETWEEN, p['bone'] < 256, -len(p['tris']))):          # first what only some meshes can hold: several joints to a point, then high joint numbers
                kind = p['kind']; bone = names[p['bone']]
                if kind == 'emit' and not any(q['sh'] in GLOW and (q['size'] > 1 or p['bone'] < 256) for q in usable): kind = 'lamp'; p = dict(p, kind=kind, surf='17')          # the Zion draws these lamps with the lamps' own shader: its tail lamps' joints are past what the glow mesh can name, the middle model has none
                number = int(p['surf'], 16) if kind in ('paint', 'trim', 'cabin', 'frame') else None
                first = 'glass' if kind == 'glass' else kind if kind in ('lamp', 'emit', 'lamp_glass') else 'paint' if kind == 'paint' else 'cabin' if kind == 'cabin' else 'outside'
                want = dict(glass=GLASS, lamp_glass=LAMP, emit=GLOW).get(kind, BODY + (0x03b27476,) if kind == 'lamp' else BODY)
                cloth = p['tag'] == 'softcloth'; between = p['tag'] in BETWEEN; room = lambda q: (not (cloth or between) or q['size'] == 8) and q['v'] + p.get('points', len(p['pos']) * 1.35) * (2 if kind == 'glass' else 1) < most_v and q['t'] + len(p['tris']) * (2 if kind == 'glass' else 1) < most_t and (p['bone'] == ENGINE and kind == 'trim' if q['one'] else q['size'] > 1 or p['bone'] < 256)
                if kind in ('paint', 'trim', 'cabin', 'frame') and s: can = next((c for h in homes(kind, bone) + ([(1, 1), (0, 1), (2, 1)] if kind == 'frame' else []) + [(1, 0), (1, 1), (0, 1), (2, 1), (0, 5), (2, 5)] if (c := [q for q in usable if q['sh'] in want and (q['sec'], q['cls']) == h and room(q) and (kind == 'paint') <= (h[1] == 0)])), [])
                else: can = [q for q in usable if q['sh'] in want and room(q)]
                if not can: lost_parts[f'{kind} {bone}'] += len(p['tris']); continue
                if kind in ('paint', 'trim', 'cabin', 'frame') and s: q = max(can, key=lambda q: (q['one'], q['size'] == 8 and (cloth or between), q['size'] != 8, q['t']))          # fill one up before the next
                else: q = prefer[first] if prefer[first] in can else max(can, key=lambda q: (q['mat'] in (0, 1, 4, 5), q['c'].get(number, 0) if number is not None else 0, MOST_T - q['t']))
                if s and kind == 'frame' and q['cls'] != 1: lost_parts['WRONG SHEET: ' + p['tag']] += len(p['tris'])          # pressed panels only look right with the trim's pictures
                if s: where[q['sec'], q['cls'] if q['cls'] is not None else 'lamp, glass', 'inside' if is_inside(bone) else 'outside'] += len(p['tris'])
                slots = q['d']['slots']; n = len(p['pos']); b = np.full(n, p['bone']); W = None
                if cloth: k, W = sl63_roof.cloth(p['pos']); b = np.array([ix[j] for j in sl63_roof.JOINTS])[k]
                if between: f = stretched(p); W = np.c_[f, 1 - f, 0 * f, 0 * f]; b = np.tile([p['bone'], ix['bodyshell'], 0, 0], (n, 1))
                if kind == 'glass':
                    d = q['d']; j = d['bone'] == ix[p['surf'] or bone]; j = j if j.any() else np.ones(d['n'], bool); wins = {'': (common(d['c24'][j])[:3] + (254,), common(d['c26'][j]))}
                    new = [Mesh.new(slots, p['pos'], p['nrm'], p['tris'], b, look('window', '', wins, 0)), Mesh.new(slots, p['pos'] - p['nrm'] * .002, -p['nrm'], p['tris'][:, ::-1], b, look('window', '', wins, 1))]
                elif kind in ('paint', 'trim', 'cabin', 'frame'):
                    e = dict(p, kind=kind, tag=p['tag'])
                    if kind == 'paint' and p['worn']: old, t, uv, T, _ = p['worn']; new = [Mesh.new(slots, p['pos'][old], p['nrm'][old], t, b[old], uv, weights=None if W is None else W[old], tan=T)]
                    elif kind != 'paint' and r8_grain.has(e): old, t, uv, T, H = p.get('lay') or r8_grain.lay(p['pos'], p['nrm'], p['tris']); own_ = None if p.get('uv') is None else p['uv'][old]; new = [Mesh.new(slots, p['pos'][old], p['nrm'][old], t, b[old], {**look(kind, p['surf']), 29: uv, **({} if own_ is None else {28: own_})}, weights=None if W is None else W[old], tan=T, hand=H, relief=None if own_ is None else relief(p['pos'][old], t, p['nrm'][old], own_))]
                    else: new = [Mesh.new(slots, p['pos'], p['nrm'], p['tris'], b, look(kind, p['surf']), weights=W)]
                elif kind == 'lamp_glass' and q['clear']: new = [Mesh.new(slots, p['pos'], p['nrm'], p['tris'], b, cover(p['surf']))]
                else: new = [Mesh.new(slots, p['pos'], p['nrm'], p['tris'], b, {**look(dict(lamp='lamp', emit='emit', lamp_glass='lglass')[kind], 'ff' if kind == 'emit' else p['surf']), **(spot(p['surf']) if kind == 'emit' and p['surf'][0] == 'L' else {})})]
                for m in new:
                    if between: m.bone[:] = p['bone']          # its points only follow their joints; the group's ball has to reach as far as the lid takes them
                    elif 33 in m.raw: m.raw[33] = dents(m.pos, m.bone).view(np.uint8).reshape(-1, 8)
                put[q['i']] += new; q['v'] += sum(len(m.pos) for m in new); q['t'] += sum(len(m.tris) for m in new)
            for q in I:          # the displays: the Zion's printed sheet (its middle screen's, both faces use it) and the live one
                if q is None or q['sh'] != 0x5a693bbe or not D['screens'] or (s == '_mid' and L) or not s: continue
                t = z.mats[q['mat']]['tex'].get(CLEAR[0]); is_ = t[1] if t else 0
                if is_ not in (LIVE, PRINTED): continue
                for p in D['screens']:
                    if p['live'] != (is_ == LIVE) or p['far'] != (s == '_mid'): continue
                    m = Mesh.new(q['d']['slots'], p['pos'], p['nrm'], p['tris'], np.full(len(p['pos']), ix['dials' if p['live'] else 'interior']), {24: (255,) * 4, 25: (255,) * 4, 28: p['uv'], 29: tuple(np.median(q['d']['uv29'], 0))})
                    if 33 in m.raw: m.raw[33] = dents(m.pos, m.bone).view(np.uint8).reshape(-1, 8)
                    put[q['i']].append(m); shown[p['live']] = shown.get(p['live'], 0) + len(m.tris)
            for q in I:
                if q is None: continue
                i = q['i']
                if i in put: w.replace(L, i, Mesh.join(put[i]))
                else: w.empty(L, i)
            if shown: print('   displays, triangles: printed %d, live %d' % (shown.get(False, 0), shown.get(True, 0))); shown = {}
            print(f'   level {L}: {sum(len(m.tris) for x in put.values() for m in x):,} triangles; no mesh for: {dict(lost_parts) or "nothing"}'); print('     (section, material, part): triangles', dict(where)) if where else None
        f = f'{out}/zion2{s}.zft'; told = w.save(f); y = forget(Zft(f, len(w.d)), {n: 'x' + n[1:] for n in GONE}); open(f, 'wb').write(y.d); near = y if s == '_hi' else near
        refs = [y.u32(index_blob(y, g) + 8) for l in y.lod for g in l]; print('   fullest mesh: points %d, triangles %d, points named by the groups %d' % (max(x[2] for x in told), max(x[3] for x in told), max(refs))); assert max(refs) < 65536; assert all(max(n, t) < 65536 for _, _, n, t, _ in told)
        b, v = block_list(open(f, 'rb').read(), z.virt); b = bytearray(b)
        if lost(bytes(b), v): sort(b, v)
        open(f, 'wb').write(b); print(f'   {os.path.basename(f)}: {len(b):,} bytes, virtual size {v}, joint names lost: {len(lost(bytes(b), v))}')
    if near is None: return
    names = [b['name'] for b in Z['_hi'].bones]; print('panels on the whole car\'s dent zones, and how far a point still is outside (metres):', {names[b]: round(v, 3) for b, v in dents.told.items()})
    print('panels that move, points that bend / only follow the joint:', {names[b]: (dents.loose[b, 'bends'], dents.loose[b, 'follows the joint']) for b in sorted({b for b, _ in dents.loose})}, 'whole panel follows:', [names[b] for b in sorted(dents.stiff)])
    L = glow(D['parts'], D['lamps']); L.pop('brakelight_l'), L.pop('brakelight_r'); L.update(bars(D['parts'])); W = places(near)
    for n, q in puddle.items(): L[n] = [np.round(q, 3).tolist()]
    for b in near.bones:          # lamps without a shape: their point goes where the lamp is. Without one make_addon.py puts it at 'rest', in the engine bay
        if b['name'] in ('platelight', 'platelight1'): L[b['name']] = [np.round(W[b['i']], 3).tolist()]
    json.dump(L, open(out + '/lamps.json', 'w'), indent=0); at = {b['name']: b['i'] for b in near.bones}; assert near.bones[at['spoiler']]['parent'] == at['boot_mesh'] and near.bones[at['struts']]['parent'] is not None; q = W[at['spoiler']] - W[at['boot_mesh']]
    open(out + '/own_spoiler.h', 'w').write('/* made by sl63_build.py: the joint the spoiler hangs on, its hinge there; radians, metres a second */\nstatic const SpCar own_spoiler = {0, %d, {%.5ff, %.5ff, %.5ff}, %.5ff, %.5ff, %.4ff, %.4ff, %.4ff};\n' % (at['boot_mesh'], *q, np.radians(CRUISE), np.radians(BRAKE), 65 / 3.6, 50 / 3.6, 50 / 3.6))
if __name__ == '__main__': main()
