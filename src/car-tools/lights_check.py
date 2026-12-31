"""Which lights of an add-on car's own really come on? Plays what the game does (500e5b0, 5362830), from the packed files.

  python -I src/car-tools/lights_check.py <packed car, .../mods/<car>> <its near model, _hi.zft> <virt> <register.sheet> <common.sheet> <presets.bin>          (the game's two shared sheets and its presets, decoded)

The game goes through the fixtures the car wears and files each light under its lamp, if the car has the joint. One light for each lamp: a later one takes the place of an earlier one, which is then never on, whatever the jobs
say (GT63 build 15 to 17). A job the car wears then switches lamps. Two joints for one lamp, as in the game's shared fixtures, are for different cars: only one of them is there.
And a preset has to be on the list of the row's bulb (7bb7b0), or no light is made at all: the vents of the GT63 build 15 to 19.
"""
import collections, glob, os, struct, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_addon import Sheet, KEY, joaat
from zft import Zft
U = struct.unpack_from; FIX, JOB, CAR = 0x865400aa, 0x0f93517e, 0xda592d57; SLOTS = {0x82c20def: 'parking', 0xc6a2c4f2: 'night', 0x3edd8f5c: 'day', 0xbe906223: 'accent', 0xe3a0bac9: 'high beam'}
folder, model, virt, *shared = sys.argv[1:6]; presets = open(sys.argv[6], 'rb').read(); own = Sheet(open(folder + '/vehicleinfo.zmt', 'rb').read()); joints = {joaat(b['name']): b['name'] for b in Zft(model, int(virt)).bones}
def at(z, t, a, h): return a + {f[0]: f[1] for f in z.schemas[t][1]}[h]
def bulbs(d):
    """bulb (name64) -> the presets it can have"""
    B = 0x50000000; t = U('<Q', d, 0x38)[0] - B; rows = [(a, n, p - B) for a, n, p in (U('<IIQ', d, t + 16 * k) for k in range(U('<H', d, 0x4c)[0]))]; at_ = lambda q: rows[(q & 0xfffff) - 1][2] + (q >> 20); out = {}
    for t, n, p in rows:
        if t != 0x82d6fc83: continue
        for a in range(p, p + n, 184):
            q, c = U('<QI', d, a + 0x90); have = set()
            for i in range(c & 0xffff):
                r = U('<Q', d, at_(q) + 8 * i)[0]; k = (r & 0xfffff) - 1
                if 0 <= k < len(rows) and rows[k][0] in (0x7af058f7, 0x27922c43): m, _, l = U('<IIQ', d, at_(r) + 0x20); have |= {U('<I', d, at_(l) + 24 * j)[0] for j in range(m)} if m and rows[k][0] == 0x7af058f7 else set()
            out[U('<Q', d, a + 8)[0]] = have
    return out
def lst(z, a):
    n, _, q = U('<IIQ', z.d, a)
    if not n: return 0, 0
    b, y = z.loc(q); return n, z.rows[b][2] + y
F, J = {}, {}
for z in [Sheet(open(p, 'rb').read()) for p in shared] + [own]:
    for _, t, a in z.structs():
        if t == FIX: n, p = lst(z, at(z, t, a, 0x804fdca7)); F[U('<I', z.d, at(z, t, a, KEY))[0]] = [(*U('<2I', z.d, p + 64 * i), U('<I', z.d, p + 64 * i + 16)[0], U('<3f', z.d, p + 64 * i + 48)) for i in range(n)]
        if t == JOB: n, p = lst(z, at(z, t, a, 0xd3d4919b)); J[U('<I', z.d, at(z, t, a, KEY))[0]] = U('<I', z.d, at(z, t, a, 0x37a6f9ef))[0], {U('<I', z.d, p + 24 * i)[0]: [z.d[q + 4 * k + 2] for k in range(m)] for i in range(n) for m, q in [lst(z, p + 24 * i + 8)]}
f = open(glob.glob(folder + '/*.s21reg')[0], 'rb').read(); n, nr = U('<II', f, 8); o = 24; T = []          # what the car brings along
for _ in range(n): t, k = U('<II', f, o); T.append((t, f[o + 8:o + 8 + k])); o += 8 + k + (-k % 16)
listed = {U('<II', f, o + 8 * i) for i in range(nr)}; to = lambda q: (T[(q & 0xfffff) - 1][1], q >> 20); mine, jobs = {}, {}
for i, (t, b) in enumerate(T):
    if t == FIX and (i, 0) in listed: k, _, q = U('<IIQ', b, 24); r, y = to(q); mine[U('<I', b, 8)[0]] = [(*U('<2I', r, y + 64 * m), U('<I', r, y + 64 * m + 16)[0], U('<3f', r, y + 64 * m + 48), U('<Q', r, y + 64 * m + 8)[0]) for m in range(k)]
    if t == JOB and (i, 0) in listed:
        k, _, q = U('<IIQ', b, 144); r, y = to(q); L = {}
        for m in range(k): la, _, c, _, q = U('<IIIIQ', r, y + 24 * m); e, w = to(q) if c else (b'', 0); L[la] = [e[w + 4 * x + 2] for x in range(c)]
        jobs[U('<I', b, 8)[0]] = U('<I', b, 16)[0], L
F.update(mine); J.update(jobs); car = next(a for _, t, a in own.structs() if t == CAR); worn = lambda h: (lambda n, p: [U('<I', own.d, p + 4 * i)[0] for i in range(n)])(*lst(own, at(own, CAR, car, h))); wf, wj = worn(0xdd466dfe), worn(0x1ff6a884)
table = {}; BULB = bulbs(presets)
for k in wf:
    for r in F.get(k, []):
        if r[1] in joints: table[r[0]] = k, r
ours = [(k, r) for k in mine for r in mine[k]]; good = 0; print('own fixtures', ['%08x' % k for k in mine], 'own jobs', ['%08x (%s, %d lamps)' % (k, SLOTS.get(v[0], '?'), len(v[1])) for k, v in jobs.items()], '| lamps in the table:', len(table))
for k, r in ours:
    by = sorted({SLOTS.get(J[x][0], '%08x' % J[x][0]) for x in wj if x in J and any(J[x][1].get(r[0], ()))}); listed = r[2] in BULB.get(r[4], ()); on = table.get(r[0]) == (k, r) and bool(by) and k in wf and listed; good += on; print('  %-9s %08x preset %08x at %-22s %s' % (joints.get(r[1], '(no joint)'), r[0], r[2], [round(x, 2) for x in r[3]], 'ON with ' + ', '.join(by) if on else 'never on: ' + ('the bulb %016x has no such preset' % r[4] if not listed else 'no such joint' if r[1] not in joints else 'its lamp has a later light' if table.get(r[0]) != (k, r) else 'nothing switches it')))
gone = [k for k in list(mine) + list(jobs) if k not in wf + wj]; slots = collections.Counter(J[x][0] for x in wj if x in J); twice = ['%08x' % s for s, n in slots.items() if n > 1]; print(f'{good} of {len(ours)} lights come on; not worn: {gone}; slots with two jobs: {twice}')
sys.exit(good != len(ours) or bool(gone or twice))
