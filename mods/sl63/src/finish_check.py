"""Do the shop's finishes reach the car? Follows them in the finished files.   python -I mods/sl63/src/finish_check.py mods/sl63/builds/NN-name          ends with "finishes ok" or "BROKEN"
on sale (the car's groups) -> the names a finish colours -> declared by the body or by the part itself -> surface numbers -> on that model, near and far"""
import collections, json, struct, sys; sys.dont_write_bytecode = True; sys.path.insert(0, 'src/car-tools')
from make_addon import Sheet, KEY, PART, MAIN, RECIPE, RELATION, U; from zft import Zft, decode; import r8_lean as L, numpy as np
B = sys.argv[1]; D = [open(p, 'rb').read() for p in ('mods/sl63/work/common.sheet', B + '/mods/sl63/vehicleinfo.zmt')]; Z = [Sheet(d) for d in D]; K = {}; bad = []
for w, z in enumerate(Z):
    for _, t, a in z.structs():
        k = next((f[1] for f in z.schemas[t][1] if f[0] == KEY and f[2] & 255 == 0x4a), None)
        if k is not None: K.setdefault(U('<I', D[w], a + k)[0], (w, t, a))
fld = lambda w, t, f: next(x[1] for x in Z[w].schemas[t][1] if x[0] == f)
def arr(w, o):
    n, _, q = U('<IIQ', D[w], o)
    if not n: return []
    b, x = Z[w].loc(q); return list(U('<%dI' % n, D[w], Z[w].rows[b][2] + x))
get = lambda h, f: U('<I', D[K[h][0]], K[h][2] + fld(*K[h][:2], f))[0]
def layer(h): w, t, a = K[h]; n, _, q = U('<IIQ', D[w], a + fld(w, t, 0xe9bf9f2d)); b, p = Z[w].loc(q) if n else (0, 0); return get(h, 0x662d9b79), set(D[w][Z[w].rows[b][2] + p:Z[w].rows[b][2] + p + n]) if n else set()
says = lambda h: arr(K[h][0], K[h][2] + fld(*K[h][:2], 0x61e1e572))
body = max((h for h, (w, t, a) in K.items() if t == PART and get(h, 0x37a6f9ef) == L.CHASSIS), key=lambda h: len(says(h))); own = collections.defaultdict(set)
for x in says(body):
    if x in K and K[x][1] == L.LAYERS: n, s = layer(x); own[n] |= s
def names(h, seen=None):
    seen = seen or set()
    if h in seen or h not in K: return set()
    seen.add(h); w, t, a = K[h]
    if t == L.OPTION: return {U('<I', D[w], a + 20)[0]}
    q = says(h) if t == PART else arr(w, a + fld(w, t, 0xbf340aab)) if t == L.SET else []; return set().union(*[names(x, seen) for x in q]) if q else set()
def numbers(path, virt):
    z = Zft(path, virt); c = collections.Counter()
    for g in next(l for l in z.lod if l):
        if z.mats[g['mat']]['shader'] not in (0x4aa38282, 0x476ac73a): continue
        d = decode(z, g)
        if 'c24' in d and len(d['tris']) > 1: v, n = np.unique(d['c24'][d['tris'][:, 0], 3], return_counts=True); c.update({int(a): int(b) for a, b in zip(v, n)})
    return c
M = B + '/models/'; V = {'': int(sys.argv[2]) if len(sys.argv) > 2 else 654768, '_hi': 402240, '_mid': 476640}
main = next(a for w, t, a in K.values() if t == MAIN and w == 1) if any(t == MAIN and w == 1 for w, t, a in K.values()) else next(a for _, t, a in Z[1].structs() if t == MAIN)
offer = collections.defaultdict(list)
for g in arr(1, main + fld(1, MAIN, 0xab8e6e7d)):
    if g in K and K[g][1] == L.GROUP:
        for p in arr(K[g][0], K[g][2] + fld(*K[g][:2], 0xbf340aab)):
            if p in K and K[p][1] == PART: offer[get(p, 0x37a6f9ef)].append(p)
near = numbers(M + 'zion2_hi.zft', V['_hi']); IDS = json.load(open(M + 'shop_ids.json')); SHOP = {x['name']: x for x in json.load(open(M + 'shop.json'))['parts']}
TEST = [('trim', 0x2d2757fb, 0x0c, None), ('hood', 0xad04b881, 0x01, None), ('mirrors', 0x0d18aab9, 0x45, None), ('exhaust tips', 0xa4148d12, 0x11, None), ('Mansory hood', 0xad04b881, 0x01, 'hood'), ('Mansory front', 0x0c11ae5a, 0x02, 'front'), ('Mansory rear', 0x18ec47fb, 0x03, 'rear'), ('Mansory tips', 0xa4148d12, 0x11, 'rear'), ('Mansory skirts', 0x0c11ae5a, 0x02, 'skirts'), ('Mansory wide', 0x0c11ae5a, 0x02, 'wide'), ('Mansory spoiler', 0x1b5879f1, 0x71, 'spoiler')]
for what, slot, surf, part in TEST:
    ps = offer[slot]; mine = collections.defaultdict(set, {k: set(v) for k, v in own.items()}); start = ''
    if part:
        h = int(IDS[part]['part'], 16)
        if h not in K: bad.append(what + ': part not in the sheet'); continue
        for x in says(h):
            if x not in K: bad.append('%s: record %08x is nowhere' % (what, x)); continue
            if K[x][1] == L.LAYERS: n, s = layer(x); mine[n] |= s
            elif K[x][1] == RELATION and D[K[x][0]][K[x][2] + fld(*K[x][:2], 0x3165b05d)] == 5: c = get(x, 0x5eb5e655); start = 'starts with %08x' % c; (c in ps or get(c, 0x37a6f9ef) != slot) or bad.append(what + ': what it starts with is not on sale')
    reach = [p for p in ps if any(surf in mine[n] for n in names(p))]; count = near if not part else sum((numbers(M + q['model'] + '_hi.zft', json.load(open(M + q['model'] + '.sizes.json'))[1]) for q in SHOP[part]['pieces']), collections.Counter()); far = numbers(M + 'zion2.zft', V['']) if not part else sum((numbers(M + q['model'] + '.zft', json.load(open(M + q['model'] + '.sizes.json'))[0]) for q in SHOP[part]['pieces']), collections.Counter())
    print('%-16s surface %02x: %d finishes on sale, %d reach it; triangles near %d, far %d  %s' % (what, surf, len(ps), len(reach), count[surf], far[surf], start))
    if len(reach) < 10 or not count[surf]: bad.append(what)
    if not far[surf]: print('      (none far away)')
c = collections.Counter(get(p, 0x37a6f9ef) and p for _, t, a in Z[1].structs() if t == RECIPE for p in arr(1, a + fld(1, RECIPE, 0xe89b8540)) if p in K and K[p][1] == PART and get(p, 0x37a6f9ef) in {x[1] for x in TEST}); print('new cars come with:', {'%08x' % k: v for k, v in c.items()})
print('BROKEN: ' + '; '.join(bad) if bad else 'finishes ok'); sys.exit(bool(bad))
