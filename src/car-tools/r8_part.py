"""A mod shop part with a model of our own, from one of the game's part models.

  python -I r8_part.py <template name> <folder with it> <folder with comet7*.zft> <parts.pkl> <key in it> <out folder> <new name> [--at x y z] [--zones bumper_r]

For a body kit's part (r8_kit.py): --joint bumper_f, the joint whose shapes it replaces: place, dent zones and places for scratches are that joint's.
Then --coupe <coupe-parts.pkl> too. --rename: the template gets the part's own name inside (16 letters, as long as comet7_bonnet_01), so one
template serves any number of parts on one car.

Templates: banshee_roof_stock (trim, paint, a third one, glass) and comet7_bonnet_01 (trim, paint, two more). A part's points count from the
bone it hangs on (--at: where that is), its dent zones are the car's.
"""
import argparse, json, os, pickle, struct, sys; sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import collections; import numpy as np; from zft_write import *; from r8_build import VIRT, groups, weld, thinner, look, dents, cage_of; import r8_scratch, r8_grain
TEMPLATE = dict(banshee_roof_stock=({'': 50656, '_hi': 39072, '_mid': 53632}, dict(trim=0, paint=1, bay=2, glass=3), 2), comet7_bonnet_01=({'': 12496, '_hi': 21536, '_mid': 35184}, dict(trim=0, paint=1), 0))
JOB = {('_hi', 0): dict(trim=1, bay=1, paint=16, glass=14), ('_mid', 0): dict(trim=1, bay=1, paint=14, glass=12), ('_mid', 1): dict(trim=1, bay=1, paint=14, glass=12), ('', 0): dict(trim=0, paint=0, glass=3)}      # the Comet's meshes with the same jobs
BASE = 0x50000000
def same_material(z, d, m, cz, cm):
    """the Comet's settings and pictures in a material with the same shader"""
    assert m['shader'] == cm['shader'] and [a for a, _ in m['params']] == [a for a, _ in cm['params']]
    a, b = z.p(z.u64(m['off'] + 8)), cz.p(cz.u64(cm['off'] + 8)); n = z.p(z.u64(m['off'] + 0x10)) - a; assert n == cz.p(cz.u64(cm['off'] + 0x10)) - b and 0 < n < 1024; words = 0
    for o in range(8, n, 4):                                   # the first 8 bytes are a pointer
        if z.d[a + o:a + o + 4] != cz.d[b + o:b + o + 4]: assert cz.u32(b + o) >> 28 not in (5, 6), 'a pointer'; d[a + o:a + o + 4] = cz.d[b + o:b + o + 4]; words += 1
    # every picture slot has a record of its own, and that a name record of its own. The game converts the links in them once per slot, so a
    # shared one is converted twice and crashes the game (24 December 2026). So the records stay, only the name in them changes
    def name(q, info): return z.p(z.u64(z.p(z.u64(z.p(z.u64(q['off'] + 0x10)) + 8 * (info >> 2 & 0xff))) + 0x30))
    have = {}
    for q in z.mats:
        for ident, info in q['params']:
            if info & 3 == 0 and q['tex'].get(ident):
                n = name(q, info)
                if z.u64(n + 16) == 6: have.setdefault(q['tex'][ident][1], z.d[n + 8:n + 32])
    pics = 0
    for ident, info in m['params']:
        if info & 3: continue
        x, y = m['tex'].get(ident), cm['tex'].get(ident)
        if (x and x[1]) != (y and y[1]): assert y and y[1] in have, 'the template has no such picture: %x' % ident; n = name(m, info); assert x and z.u64(n + 16) == 6; d[n + 8:n + 32] = have[y[1]]; pics += 1
    return words, pics
def rename(d, virt, old, new):
    """another name inside the file: the text and its checksum, in the first section only, and the checksum in its new slot of the table of names (joint_names.py)"""
    from make_addon import joaat; import joint_names; a, b = old.encode(), new.encode(); assert len(a) == len(b), f'{new}: {len(a)} letters, please'; h = bytearray(d[:virt]); j, k = (struct.pack('<I', joaat(x)) for x in (old, new)); n = h.count(a), h.count(j); assert n[0] and n[1] == (7 if old == 'banshee_roof_stock' else 3) and k not in h, n; h = h.replace(a, b).replace(j, k); assert a not in h and j not in h; joint_names.sort(h, virt); print('   name inside:', new, n); return bytes(h) + d[virt:]
def main():
    a = argparse.ArgumentParser(); [a.add_argument(x) for x in ('template', 'folder', 'comet', 'parts', 'key', 'out', 'name')]; a.add_argument('--at', type=float, nargs=3, default=(0, 0, 0)); a.add_argument('--zones', default='bodyshell'); a.add_argument('--scratch', help='the car\'s parts.pkl: the paint gets a place of its own for scratches (r8_scratch.py)'); a.add_argument('--joint'); a.add_argument('--coupe'); a.add_argument('--rename', action='store_true'); a.add_argument('--mid-far', type=float, default=.28); a.add_argument('--far', type=float, default=.09); a = a.parse_args(); os.makedirs(a.out, exist_ok=True)
    virt, mesh, pane = TEMPLATE[a.template]; P = [weld(p) for p in pickle.load(open(a.parts, 'rb'))[a.key]]; heavy = lambda p: .45 if p['kind'] == 'bay' else 1.       # not the louvres: thinned, their honeycomb falls apart
    H = [p for p in P if heavy(p) < 1]; P = [p for p in P if heavy(p) == 1] + (thinner(H, (1,), lambda p: heavy(p))[0] if H else []); full = [weld(p) for p in groups(P)]; m1, fr = thinner(full, (a.mid_far, a.far)); sets = {('_hi', 0): full, ('_mid', 0): full, ('_mid', 1): m1, ('', 0): fr}; C = {s: Zft(os.path.join(a.comet, 'comet7' + s + '.zft'), VIRT[s]) for s in VIRT}; cells = cage_of(C['_hi']); marks = r8_scratch.sheet(pickle.load(open(a.scratch, 'rb')), pickle.load(open(a.coupe or a.parts, 'rb')), [b['name'] for b in C['_hi'].bones], C['_hi']) if a.scratch else None; joint = a.joint or {'parts': 'chassis', 'lmh_body': 'chassis', 'wid_body': 'chassis', 'chr_body': 'chassis', 'bumper': 'panel'}[a.key]
    sizes = {}
    for s in ('_hi', '_mid', ''):
        z = Zft(os.path.join(a.folder, a.template + s + '.zft'), virt[s]); w = Writer(z); cz = C[s]; done = set()
        for L in (0, 1):
            if (s, L) not in sets: continue
            job = JOB[s, L]; put = collections.defaultdict(list)
            for k, i in mesh.items():
                m = z.lod[L][i]['mat']
                if (k in ('trim', 'bay') and s == '') or m in done: continue            # far away the Comet has one material for everything, and the part's own black one is the better match
                done.add(m); r = same_material(z, w.d, z.mats[m], cz, cz.mats[cz.lod[L][job[k]]['mat']]); print(f'   {s or "far"} level {L} {k}: {r[0]} settings and {r[1]} pictures taken from the Comet')
            q = decode(cz, cz.lod[L][job['glass']]); wins = None
            names = [b['name'] for b in cz.bones]; j = q['bone'] == names.index('windscreen_r'); top = lambda c: tuple(int(x) for x in collections.Counter(map(tuple, q[c][j].tolist())).most_common(1)[0][0]); wins = dict(rear=(top('c24')[:3] + (254,), top('c26')))
            plain = r8_grain.without([p for p in sets[s, L] if not (p['kind'] in ('bay', 'louvre') and s and 'bay' in mesh)])
            for p in sets[s, L]:
                pos = p['pos'] - np.array(a.at)
                if p['kind'] == 'window':
                    i = mesh['glass']; sl = decode(z, z.lod[L][i])['slots']
                    for layer, (off, sg) in enumerate(((0, 1), (.002, -1))): put[i].append((Mesh.new(sl, pos - p['nrm'] * off, p['nrm'] * sg, p['tris'][:, ::sg], np.full(len(pos), pane), look('window', 'rear', wins, layer)), p['pos'])); 
                    continue
                if p['kind'] == 'paint' and marks: i = mesh['paint']; old, t, lk, tan, _ = marks.dress(joint, not a.joint, p['pos'], p['nrm'], p['tris'], look('paint', p['surf'])); put[i].append((Mesh.new(decode(z, z.lod[L][i])['slots'], pos[old], p['nrm'][old], t, np.zeros(len(old), int), lk, tan=tan), p['pos'][old])); continue
                k = 'paint' if p['kind'] == 'paint' else 'bay' if p['kind'] in ('bay', 'louvre') and s and 'bay' in mesh else 'trim'; i = mesh[k]; sl = decode(z, z.lod[L][i])['slots']
                if k == 'trim' and r8_grain.has(p) and id(p) not in plain: old, t, uv, T, H = r8_grain.lay(p['pos'], p['nrm'], p['tris']); put[i].append((Mesh.new(sl, pos[old], p['nrm'][old], t, np.zeros(len(old), int), {**look('trim', p['surf']), 29: uv}, tan=T, hand=H), p['pos'][old])); continue
                put[i].append((Mesh.new(sl, pos, p['nrm'], p['tris'], np.zeros(len(pos), int), look('paint' if k == 'paint' else 'trim', p['surf'])), p['pos']))
            for i in range(len(z.lod[L])):
                if i not in put: w.empty(L, i); continue
                for m, car in put[i]: m.raw[33] = dents(car, np.full(len(car), names.index(a.zones)), names, cells).view(np.uint8).reshape(-1, 8)
                w.replace(L, i, Mesh.join([m for m, _ in put[i]]))
        path = os.path.join(a.out, a.name + s + '.zft'); rep = w.save(path); f, size = block_list(open(path, 'rb').read(), virt[s]); open(path, 'wb').write(f); sizes[s] = size; f = rename(f, size, a.template, a.name) if a.rename else f; print(a.name + s, [(x[0], x[2], x[3]) for x in rep if x[3] > 1], os.path.getsize(path), 'bytes'); y = Zft(path, size)
        links = [o for o in range(0, virt[s] - 7, 8) if (o != 8 or size == virt[s]) and (BASE <= z.u64(o) < BASE + virt[s] or BASE <= y.u64(o) < BASE + virt[s])]; assert all(z.u64(o) == y.u64(o) for o in links), 'a link differs from the game\'s file'; print(f'   {len(links)} links, all as in the game\'s file')
        open(path, 'wb').write(f)
        for x in rep: assert x[2] <= 50106 and x[3] <= 55760 and x[4] <= 521, x
    json.dump([sizes[s] for s in ('', '_hi', '_mid')], open(os.path.join(a.out, a.name + '.sizes.json'), 'w'))
if __name__ == '__main__': main()
