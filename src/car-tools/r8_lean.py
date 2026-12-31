"""What the donor's shop offers and our car can't use. Writes the list that make_addon.py --lean takes out.
usage: python -I r8_lean.py <common_vehicle sheet> <donor's vehicleinfo sheet> <models folder> <name> <out.json> <far> <hi> <mid> [<group>=<why> ...: more groups that go]
- A kit offers groups of parts (list AB8E6E7D). Most are colours for numbered surfaces: part -> swatch -> option 501FF112 -> list 6225734F of
  surface numbers. A model names its surfaces in the last byte of vertex slot 24. A group goes if none of its surfaces is on our models.
- Glass counts for itself: the last byte of slot 25 is 0 windscreen, 1 front, 2 rear screen, 3 rear windows.
- Stickers go: our glass has one sticker point for all of it. Things placed in the donor's cabin and boot go too."""
import sys, os, re, glob, json, collections, struct
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from make_addon import Sheet, KEY, PART, PIECE, MAIN, RECIPE, NOTHING, U
from zft import Zft, decode
SET, SWATCH, OPTION, LAYERS, GROUP, STICKER, PROPS = 0xf5e9d7df, 0xb94308f5, 0x501ff112, 0x6225734f, 0x63368d27, 0x86cdf3df, 0xbe692119
OFF = {0xac89920d: 'cabin props', 0xfc3062ec: 'door props', 0x4acff0eb: 'props', 0xd450d996: 'cargo', 0xf225a922: 'cargo', 0x6ae72f96: 'sun strip', 0xb341236f: 'side stickers', 0xae6293fd: 'windscreen stickers', 0x574ac2cd: 'rear stickers', 0x12e67559: 'small rear stickers'}
GLASS = {0x089932e9: 0, 0x9c998498: 1, 0x737a0d64: 2, 0x0627ef0c: 3}          # the four groups of window tint
LAMPS = {0xb2cb17ba, 0x8713fb9b, 0xa9bcd4c6, 0x1641d732}                      # tint of lamp glass: lamp types 04 to 07, all on our car
SHARED = {0x1f, 0x2d, 0x63, 0x75, 0xaa, 0xb9, 0xc8, 0xc9, 0xcb}               # on the game's own catches, tow straps and seats
WRONG = {0x6e43c357: 'exhaust finishes: surface 25 is cloth of our soft top'}
WRAPS = (0x805d8f10, 0x46268fee)                                              # shop categories that stay: the game's own wraps
# everything about a wheel: rim, tyre (two kinds of slot), brakes, their colours and stickers, size, width, place, camber, suspension
WHEEL = (0x5fbd8e4d, 0x85be39be, 0xcdad26d9, 0xc98dbea6, 0xee557cc2, 0x39d5e253, 0x07be9004, 0x892f1b11, 0x17937b6a, 0x40665bb5, 0x1e262ed5, 0x814a6407, 0xe2f7859b, 0xddb76582, 0xe6de018f, 0x70cc453c, 0xf58f0e57, 0xaff34718, 0x22102152, 0xf75a745a, 0x96c92330, 0x45331854, 0x7c20a488, 0x3db98196, 0x53c722e4,
    0xe3bfb1ac, 0xb4e0aa5f, 0x4fd7ad01, 0x357978a1, 0x8a2d1486, 0xaace9da3, 0xf50312cd, 0xf1010ae0, 0x632b6f33, 0xce34fe6b, 0x9f20aa3f, 0x6f642b5a, 0x41504f3f, 0x6b020859, 0xb3749b39, 0x88084838, 0x76ea25fc, 0x2b81a780, 0xf8451dd4)
# a preset's one choice of each: hood, body trim, mirror caps, wing, exhaust tips, and the cabin's four colours
CHOICES = (0xad04b881, 0x2d2757fb, 0x0d18aab9, 0x1b5879f1, 0xa4148d12, 0xa00e9bb6, 0x32a87bf6, 0x7eb78bc5, 0x3ff7d4b1)
# groups that would stay by their surfaces, but do nothing on the R8 or put the Comet's things on it (seen in the game's shop): hood catches, layouts of the Comet's engine bay, tow charms. And the slot of its complete builds
NOT_OURS = {0xc6a09cfe: 'hood catches', 0xabfff2ca: 'engine bay layouts', 0x61585290: 'tow charms', 0xaa99e512: 'tow charms', 0xa20fde9a: 'roof finishes: they name the hood too, and our roof is not one surface'}; BUILDS = 0x9bbfb64c; CHASSIS = 0xd418625e; TRACKER = 0x8c570222          # five of the donor's presets have a police tracker: with one, Pay 'n' Sprays don't register the car early in the story, and it is traced
def surfaces(folder, name, virt):
    area = collections.Counter(); glass = set()
    for f in glob.glob(f'{folder}/{name}*.zft'):
        n = os.path.basename(f)[:-4]; suf = (re.search('_(hi|mid)$', n) or [''])[0]; base = n[:-len(suf)] if suf else n; i = ('', '_hi', '_mid').index(suf)
        s = Zft(f, virt[i] if base == name else json.load(open(f'{folder}/{base}.sizes.json'))[i])
        for g in next(l for l in s.lod if l):
            d = decode(s, g); sh = s.mats[g['mat']]['shader']; t = d['tris']
            if 'c24' not in d: continue
            if sh == 0xfa9cc069: glass |= set(np.unique(d['c25'][t[:, 0], 3]).tolist()); continue
            if sh in (0x389206d1, 0x29648098): continue
            c = d['pos'][t]; a = np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1) / 2; b = d['c24'][t[:, 0], 3]
            for x in np.unique(b): area[int(x)] += a[b == x].sum()
    return {k for k, v in area.items() if v > .001}, glass          # less than 10 cm2 on all models together: nobody would see it
def main():
    common, donor, folder, name, out = sys.argv[1:6]; virt = [int(x) for x in sys.argv[6:9]]; NOT_OURS.update((int(x.split('=')[0], 16), x.split('=')[1]) for x in sys.argv[9:]); have, glass = surfaces(folder, name, virt); D = [open(x, 'rb').read() for x in (common, donor)]; Z = [Sheet(d) for d in D]; K = {}
    for w, z in enumerate(Z):
        for _, t, a in z.structs():
            k = next((f[1] for f in z.schemas[t][1] if f[0] == KEY and f[2] & 255 == 0x4a), None)
            if k is not None: K.setdefault(U('<I', D[w], a + k)[0], (w, t, a))
    def field(w, t, f): return next(x[1] for x in Z[w].schemas[t][1] if x[0] == f)
    def arr(w, o):
        n, _, q = U('<IIQ', D[w], o)
        if not n: return []
        b, x = Z[w].loc(q); return list(U('<%dI' % n, D[w], Z[w].rows[b][2] + x))
    def slot(h): return U('<I', D[K[h][0]], K[h][2] + field(*K[h][:2], 0x37a6f9ef))[0] if h in K and K[h][1] == PART else None
    lay = {}          # an option names its list of surfaces by a second name, not by the list's key
    for w, z in enumerate(Z):
        for _, t, a in z.structs():
            if t == LAYERS: n, _, q = U('<IIQ', D[w], a + field(w, t, 0xe9bf9f2d)); b, x = z.loc(q) if n else (0, 0); lay[U('<I', D[w], a + field(w, t, 0x662d9b79))[0]] = set(D[w][z.rows[b][2] + x:z.rows[b][2] + x + n]) if n else set()
    # A finish names a group of surfaces (662D9B79), and which numbers are in the group is said by the car: the part that carries its body lists such records (61E1E572). The Comet's trim is 0c and its exhaust tips 11,
    # other cars have 10 and 6a. Only a group the body doesn't have is looked up in all cars' records
    body = max((arr(w, a + field(w, t, 0x61e1e572)) for h, (w, t, a) in K.items() if t == PART and slot(h) == CHASSIS), key=len); own = {}
    for x in body:
        if x in K and K[x][1] == LAYERS: w, t, a = K[x]; n, _, q = U('<IIQ', D[w], a + field(w, t, 0xe9bf9f2d)); b, p = Z[w].loc(q); own.setdefault(U('<I', D[w], a + field(w, t, 0x662d9b79))[0], set()).update(D[w][Z[w].rows[b][2] + p:Z[w].rows[b][2] + p + n])
    assert len(own) > 50; layers = lambda name: own.get(name) or lay.get(name, set())
    byfield = collections.defaultdict(set)          # a soft top colour names the option's kind, not the option
    for h, (w, t, a) in K.items():
        if t == OPTION: byfield[U('<I', D[w], a + 16)[0]] |= layers(U('<I', D[w], a + 20)[0])
    def touches(h, seen):
        """surface numbers and other kinds of records an item leads to"""
        if h in seen: return set(), set()
        seen.add(h)
        if h not in K: return set(), {'?'}
        w, t, a = K[h]; A, B = set(), set(); L = arr(w, a + field(w, t, 0x61e1e572)) + arr(w, a + field(w, t, 0x7e5d1612)) if t == PART else arr(w, a + field(w, t, 0xbf340aab)) if t == SET else None
        if L is not None:
            for x in L: e = touches(x, seen); A |= e[0]; B |= e[1]
            return A, B
        if t == OPTION: return layers(U('<I', D[w], a + 20)[0]), set()
        if t == 0xc328e66e: return set(byfield.get(U('<I', D[w], a + 16)[0], ())), {t}
        return A, {t}
    main_ = next(a for _, t, a in Z[1].structs() if t == MAIN); groups = arr(1, main_ + field(1, MAIN, 0xab8e6e7d)); go = {}
    for g in groups:
        if g not in K or K[g][1] != GROUP: continue          # lies in a sheet not looked at: stays
        w, t, a = K[g]; L = arr(w, a + field(w, t, 0xbf340aab)); A, B = set(), set(); s = {slot(x) for x in L}
        for x in L: e = touches(x, set()); A |= e[0]; B |= e[1]
        if g in WRONG: go[g] = WRONG[g]
        elif g in NOT_OURS: go[g] = NOT_OURS[g]
        elif g in GLASS: GLASS[g] in glass or go.update({g: 'tint for glass we do not have'})
        elif g in LAMPS: pass
        elif STICKER in B and not A and PIECE not in B or s & set(OFF) or PROPS in {K[x][1] for x in L if x in K}: go[g] = 'stickers or things for the donor\'s cabin'
        elif A and not A & (have | SHARED): go[g] = 'surfaces ' + ' '.join('%02x' % x for x in sorted(A)[:9])
    items = set()
    for _, t, a in Z[1].structs():
        for f in ({MAIN: 0x381baf1b, RECIPE: 0xe89b8540, SET: 0xbf340aab}.get(t),):
            if f: items |= {x for x in arr(1, a + field(1, t, f)) if slot(x) in OFF or slot(x) in (BUILDS, TRACKER) or x in K and K[x][1] == PROPS}
    # for make_addon.py's presets: what a preset wears that does nothing on our car (a place for a part of ours), its paint and its wraps
    worn = {x for _, t, a in Z[1].structs() if t == RECIPE for x in arr(1, a + field(1, t, 0xe89b8540))}; idle = {x for g, w in go.items() if w.startswith(('surfaces', 'tint')) for x in arr(K[g][0], K[g][2] + field(*K[g][:2], 0xbf340aab))} & worn; more = dict(idle=idle, paints={x for x in worn if slot(x) == 0xfdb508cb}, wraps={x for x in worn if slot(x) in WRAPS})
    n = lambda L: sum(len(arr(K[g][0], K[g][2] + field(*K[g][:2], 0xbf340aab))) for g in L if g in K)
    json.dump(dict(groups=['%08x' % g for g in groups if g in go], items=['%08x' % x for x in sorted(items)], categories=['%08x' % x for x in WRAPS], **{k: ['%08x' % x for x in sorted(v)] for k, v in more.items()}, slots={'%08x' % h: '%08x' % slot(h) for h, v in K.items() if v[1] == PART and slot(h) in CHOICES}, wheel={'%08x' % x: '%08x' % slot(x) for x in sorted(worn) if slot(x) in WHEEL}, why={'%08x' % g: w for g, w in go.items()}), open(out, 'w'), indent=1)
    print('surfaces on our models', ' '.join('%02x' % x for x in sorted(have)), '| glass', sorted(glass)); print({k: len(v) for k, v in more.items()}); print(f'groups: {len(groups)}, {len(go)} go; choices in them: {n(groups)}, {n(go)} go; single parts that go: {len(items)}', collections.Counter(OFF.get(slot(x), 'loose props') for x in items).most_common())
if __name__ == '__main__': main()
