"""The Mansory kit as mod shop parts: model files and the list for make_addon.py --shop.
  python -I mods/sl63/src/mansory_shop.py <kit.pkl> <models folder of a finished build>          (needs its zion2*.zft)
Each part takes the place of one of the Zion's own that is switched off (codes: work/zion2_vehicleinfo.zmt), with a shop item of its own that Valet adds to the game ([part1].. in valet.ini).
Files from the template comet7_bonnet_01, as on the R8; paint and carbon are our car's materials, dent zones those of the panel a part stands for."""
import collections, json, os, pickle, sys; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', ROOT + '/mods/amg-gt63/src', ROOT + '/mods/sl63/src']
import numpy as np
from zft import Zft, decode; from zft_write import Mesh, Writer, block_list; from crash_joints import places, stiff; from make_addon import joaat, mm3
import r8_grain; from r8_part import TEMPLATE, same_material, rename; from r8_build import groups, weld, thinner, look
from sl63_frame import DONOR
T = 'comet7_bonnet_01'; W = ROOT + '/mods/sl63/work/'; VIRT = {'': 654816, '_hi': 402240, '_mid': 476640}
SLOT = dict(hood='659da09b', front='e7a4b1f5', rear='8d48fd33', skirts='5a4394ab', spoiler='8cb81681')
# name, words in the shop, slot, the Zion's part and its item (whose price and page ours gets), pieces: (its piece, joint it hangs on, joints it hides, our model, shapes of the kit, whose dent zones), and a list of hidden joints to borrow
PARTS = [('hood', 'Mansory Vented Hood', 'hood', 'f88b32e1', 'ae64ac90', [('5123a107', 'bonnet', ['bonnet_mesh'], 'sl63_mnsry_hoodv', ['hood'], 'bonnet_mesh')], None),
    ('front', 'Mansory Front Bumper', 'front', '1c4d2daf', 'ac900c99', [('bf7e999d', 'bumper_f', ['bumper_f'], 'sl63_mnsry_front', ['front'], 'bumper_f')], None),
    ('rear', 'Mansory Rear Bumper', 'rear', '10321244', '2bbde786', [('777f57a1', 'bumper_r', ['bumper_r'], 'sl63_mnsry_rearb', ['rear', 'vents'], 'bumper_r')], None),
    ('skirts', 'Mansory Side Skirts', 'skirts', '8c5023a8', '48db290f', [('b263e63e', 'chassis', [], 'sl63_mnsry_skrtl', ['skirt_l'], 'bodyshell'), ('744b8627', 'chassis', [], 'sl63_mnsry_skrtr', ['skirt_r'], 'bodyshell')], None),
    ('wide', 'Mansory Skirts & Wide Arches', 'skirts', '537431ed', '8e42b3e1', [('afa1f9f7', 'chassis', [], 'sl63_mnsry_widel', ['skirt_l', 'arch_l'], 'bodyshell'), ('8c31d40d', 'chassis', [], 'sl63_mnsry_wider', ['skirt_r', 'arch_r'], 'bodyshell')], None),
    ('spoiler', 'Mansory Carbon Spoiler', 'spoiler', 'e1fecc06', 'fe76ae77', [('3e327da8', 'spoiler', ['spoiler'], 'sl63_mnsry_spoil', ['wing'], None)], 'ac95af08')]
MOST = dict(hood=60000, front=84000, rear=56000, skirt_l=9000, skirt_r=9000, wing=14000)          # triangles from near
# what a part says about itself (records of the game's common sheet): 474be30e "surface 02 is mine", d22c4ff9 "03", 86fb935f "71"; and what it wears to begin with: two records of the Zion's own sheet, rewritten, and the game's "Black Plastic" for the spoiler
RELATIONS = {'c2c66669': [5, 'c0a4ed87'], '3956202c': [5, 'd8a46821']}
SAYS = dict(front=['474be30e', 'c2c66669'], skirts=['474be30e', 'c2c66669'], wide=['474be30e', 'c2c66669'], rear=['d22c4ff9', '3956202c'], spoiler=['86fb935f', '3b932e2f'])
# the finishes a new car comes with: trim chrome (as it looked before), mirrors black plastic, bumper parts twill carbon, spoiler too, tips chrome
FINISHES = {'2d2757fb': 'dc67eca1', '0d18aab9': '21e48fe9', '0c11ae5a': 'c0a4ed87', '18ec47fb': 'd8a46821', '1b5879f1': '6e9ee3b3', 'a4148d12': '81c0c69b'}
PAINT = dict(hood=.97, front=.45, rear=.55)          # the paint's part of that
def material(z, L, want):
    """the car's material of that kind: the one its hood's paint / its bumpers' black trim is drawn with"""
    c = collections.Counter(); names = [b['name'] for b in z.bones]; paint = want == 'paint'; at = {names.index(n) for n in (('bonnet_mesh', 'bodyshell') if paint else ('bumper_f', 'bumper_r'))}
    for g in z.lod[L]:
        if z.mats[g['mat']]['shader'] not in (0x4aa38282, 0x476ac73a): continue
        m = Mesh.of(z, g)
        if len(m.tris) < 3 or 24 not in m.raw: continue
        s = m.raw[24][:, 3]; t = m.tris[:, 0]; c[g['mat']] += int((np.isin(m.bone[t], list(at)) & ((s[t] == 0) if paint else (s[t] == 9))).sum())
    return c.most_common(1)[0][0]
def pieces_of(p, most=16000):
    """a large shape in strips from left to right, so that it fits into several meshes. Nothing is left out"""
    t = p['tris']
    if len(t) <= most: return [p]
    o = np.argsort(p['pos'][t].mean(1)[:, 0], kind='stable'); r = []
    for part in np.array_split(o, -(-len(t) // most)):
        u, k = np.unique(t[part], return_inverse=True); q = {a: (b[u] if isinstance(b, np.ndarray) and a != 'tris' and len(b) == len(p['pos']) else b) for a, b in p.items()}; r.append(dict(q, tris=k.reshape(-1, 3)))
    return r
def main():
    kit, models = sys.argv[1:3]; K = pickle.load(open(kit, 'rb')); import sl63_build as B; from gt63_build import Dents
    Z = {s: Zft(f'{models}/zion2{s}.zft', VIRT[s]) for s in VIRT}; asis = Zft(f'{DONOR}/zion2_hi.zft', 402240); far = Z['']; dents = Dents(asis, stiff(far), far); J = places(far); names = [b['name'] for b in far.bones]; ix = {n: i for i, n in enumerate(names)}
    virt, mesh, _ = TEMPLATE[T]; mats = {(s, L, k): material(Z[s], L, k) for s in VIRT for L in range(len(Z[s].lod)) if L < (2 if s == '_mid' else 1) for k in ('paint', 'trim')}; print('materials', mats)
    shop = []
    for name, words, slot, part, item, pieces, borrow in PARTS:
        for piece, bone, hide, model, shapes, zones in pieces:
            P = [dict(p, bone=0, w=None) for k in shapes for p in K[k]]; full = groups([weld(p) for p in P]); n = sum(len(p['tris']) for p in full); most = sum(MOST.get(k, 12000) for k in shapes); at = J[ix[bone]]
            print('%s: %d triangles, %d kept, hangs on %s at %s' % (model, n, sum(len(p['tris']) for p in full), bone, at.round(3))); m1, fr = thinner(full, (min(.25, .25 * most / n), min(.08, .08 * most / n))); sizes = {}; kept = {}          # only for far away. From near the parts are whole (the author: thinning messed everything up)
            if zones: dents.plan([dict(p, bone=ix[zones]) for p in full])
            for s in ('_hi', '_mid', ''):
                z = Zft(f'{W}templates/{T}{s}.zft', virt[s]); w = Writer(z)
                for L in range(len(z.lod)):
                    if (s, L) not in (('_hi', 0), ('_mid', 0), ('_mid', 1), ('', 0)): continue
                    near = (s, L) in (('_hi', 0), ('_mid', 0)); slots = dict(mesh, **({'paint': [1, 2, 3], 'trim': [0]} if shapes[0] == 'hood' else {'paint': [1], 'trim': [0, 2, 3]})) if near else {k: [i] for k, i in mesh.items()}; fill = collections.Counter()          # a mesh holds 65,535 corners: near, the two spare ones help out
                    use = {('_hi', 0): full, ('_mid', 0): full, ('_mid', 1): m1, ('', 0): fr}[s, L]; put = collections.defaultdict(list); done = set()
                    for k, ii in slots.items():
                        for i in ii:
                            m = z.lod[L][i]['mat']
                            if m in done or k == 'trim' and s == '': continue
                            done.add(m); same_material(z, w.d, z.mats[m], Z[s], Z[s].mats[mats[s, L, k]])
                    for p in (q for p in use for q in (pieces_of(p) if near else [p])):
                        k = 'paint' if p['kind'] == 'paint' else 'trim'; pos0 = p['pos']; e = dict(p, kind='trim', tag='kit'); g = r8_grain.lay(pos0, p['nrm'], p['tris']) if s and (k == 'trim' and r8_grain.has(e) or p['surf'] == '01') else None; count = len(g[0]) if g else len(pos0)
                        i = next((i for i in slots[k] if fill[i, 'v'] + count < 65000 and fill[i, 't'] + len(p['tris']) < 65000), None); assert i is not None, (model, 'more than the meshes hold', dict(fill)); fill[i, 'v'] += count; fill[i, 't'] += len(p['tris'])
                        sl = decode(z, z.lod[L][i])['slots']; car = pos0; pos = car - at          # in this mesh's own form: they are not all alike, and one written in another's reads as rubbish
                        if g: old, t, uv, tan, hand = g; m = Mesh.new(sl, pos[old], p['nrm'][old], t, np.zeros(len(old), int), {**look(k, p['surf']), 29: uv}, tan=tan, hand=hand); car = car[old]
                        else: m = Mesh.new(sl, pos, p['nrm'], p['tris'], np.zeros(len(pos), int), look(k, p['surf']))
                        if 33 in m.raw: m.raw[33] = (dents(car, np.full(len(car), ix[zones])) if zones else np.tile(np.array([0x8000, 0, 0, 0], '<u2'), (len(car), 1))).astype('<u2').view(np.uint8).reshape(-1, 8)
                        put[i].append(m)
                    for i in range(len(z.lod[L])): w.replace(L, i, Mesh.join(put[i])) if i in put else w.empty(L, i)
                    kept.update({(s, L, i): Mesh.join(put[i]) for i in put})
                path = f'{models}/{model}{s}.zft'; rep = w.save(path); f, size = block_list(open(path, 'rb').read(), virt[s]); f = rename(f, size, T, model); open(path, 'wb').write(f); sizes[s] = size; worst = [(x[2], x[3], x[4]) for x in rep if x[3] > 1]; print('  ', model + s, worst, len(f), 'bytes'); assert all(a < 65536 and b < 65536 for a, b, _ in worst)
            for (s, L, i), a in kept.items():          # read back: every point and every triangle must be there
                z = Zft(f'{models}/{model}{s}.zft', sizes[s]); b = Mesh.of(z, z.lod[L][i]); assert len(a.pos) == len(b.pos) and len(a.tris) == len(b.tris) and b.tris.max() < len(b.pos), (model, s, L, i, len(a.pos), len(b.pos)); assert abs(a.pos - b.pos).max() < 2e-4, (model, s, L, i, 'points moved')
                x, y = (np.sort(np.round(q.pos[q.tris].mean(1) * 2e3).astype(int) @ [1, 7919, 104729]) for q in (a, b)); assert len(x) == len(y)
            print('   read back: %d meshes whole' % len(kept)); json.dump([sizes[s] for s in ('', '_hi', '_mid')], open(f'{models}/{model}.sizes.json', 'w'))
        i = 'valet_sl63_mansory_' + name; shop.append({**(dict(says=SAYS[name]) if name in SAYS else {}), **(dict(flags='20000000800') if name in ('front', 'rear') else {}), **dict(name=name, words=words, id=i, slot=SLOT[slot], part=part, like=item, label='%08x' % joaat(i), pieces=[dict(piece=a, bone=b, hide=c, model=d, seen=1500) for a, b, c, d, *_ in pieces]), **({'long': borrow} if borrow else {})})
    json.dump(dict(template=T, listed_like='zion2_bonnet_01', archive='vehicles_cars_sport', parts=shop, relations=RELATIONS, finishes=FINISHES), open(f'{models}/shop.json', 'w'), indent=1); print('listed like', hex(mm3('zion2_bonnet_01')))
if __name__ == '__main__': main()
