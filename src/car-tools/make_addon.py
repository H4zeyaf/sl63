"""Make an add-on car for s21carloader from one of the game's own cars, under a new name.

  python -I make_addon.py <s21build.exe> <game files folder> <donor> <donor archive> <new name> <out folder>
                          --virt <far> <hi> <mid> [--models <folder with donor.zft, donor_hi.zft, donor_mid.zft>]
  e.g. ... comet7 vehicles_cars_sport cometrt mods/audi-r8/builds/comet-roof-test/mods --virt 681792 415568 485600 --models mods/audi-r8/builds/comet-roof-test

The virtual sizes are printed by pull_comet.py.

Writes <out>/<name>/. The switch <out>/<name>.dll (an empty DLL) has to be added beside it.
Only changes are stored for files that start from the game's own (S21DIFF1), so no game data is in the package, unless
--complete is given: then the car also works beside mods that change the donor's data (the R8 since 1.2). A model of
another size (--models with a real new car, <new name>*.zft) goes in whole, as in the Opel mod.
The method was checked by rebuilding the Opel Corsa mod's own files from the Futo, see docs/7-car-conversion.
"""
import argparse, collections, json, os, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
U = struct.unpack_from; M = (1 << 64) - 1; BASE = 0x50000000; ROOT = 0xd25ffb01; KEY = 0xe6e17f14
SHEETS = ('vehicleinfo', 'lights', 'hullinfo', 'handlinginfo', 'vehicleinfostr'); LODS = ('', '_hi', '_mid')

# ---- names
def mm3(s):
    """low half of MurmurHash3 x64_128, the game's 64-bit name code"""
    d = s.lower().encode(); n = len(d); a = b = 0; c1, c2 = 0x87c37b91114253d5, 0x4cf5ad432745937f
    rot = lambda x, r: ((x << r) | (x >> (64 - r))) & M
    def fin(k):
        k ^= k >> 33; k = k * 0xff51afd7ed558ccd & M; k ^= k >> 33; k = k * 0xc4ceb9fe1a85ec53 & M; return k ^ (k >> 33)
    for i in range(n // 16):
        k, q = U('<QQ', d, 16 * i)
        a ^= rot(k * c1 & M, 31) * c2 & M; a = (rot(a, 27) + b) & M; a = (a * 5 + 0x52dce729) & M
        b ^= rot(q * c2 & M, 33) * c1 & M; b = (rot(b, 31) + a) & M; b = (b * 5 + 0x38495ab5) & M
    t = d[n // 16 * 16:]
    if len(t) > 8: b ^= rot(int.from_bytes(t[8:], 'little') * c2 & M, 33) * c1 & M
    if t: a ^= rot(int.from_bytes(t[:8], 'little') * c1 & M, 31) * c2 & M
    a ^= n; b ^= n; a = (a + b) & M; b = (b + a) & M; a, b = fin(a), fin(b); return (a + b) & M
def joaat(s):
    h = 0
    for c in s.lower().encode(): h = (h + c) & 0xffffffff; h = (h + (h << 10)) & 0xffffffff; h ^= h >> 6
    h = (h + (h << 3)) & 0xffffffff; h ^= h >> 11; return (h + (h << 15)) & 0xffffffff
def fnv(b):
    h = 0xcbf29ce484222325
    for x in b: h = (h ^ x) * 0x100000001b3 & M
    return h

# ---- the vehicle sheets (resources with their own schemas)
class Sheet:
    def __init__(s, d):
        s.d = d; t = U('<Q', d, 0x38)[0] - BASE; s.rows = [(a, b, c - BASE) for a, b, c in (U('<IIQ', d, t + 16 * k) for k in range(U('<H', d, 0x4c)[0]))]
        s.schemas = {}; t = U('<Q', d, 0x28)[0] - BASE
        for k in range(U('<H', d, 0x48)[0]):
            h, sig = U('<II', d, t + 32 * k); p, sz, fl = U('<QII', d, t + 32 * k + 16)
            s.schemas[h] = (sz, [U('<4I', d, p - BASE + 16 * i) for i in range(fl >> 16)], sig)
        s.root = next(r for r in s.rows if r[0] == ROOT)[2]; n, q = U('<I', d, s.root + 0x28)[0], U('<Q', d, s.root + 0x30)[0]
        s.lb, a = s.loc(q); s.recs = [s.loc(U('<Q', d, s.rows[s.lb][2] + a + 8 * i)[0]) for i in range(n)]
    @staticmethod
    def loc(q): return (q & 0xfffff) - 1, q >> 20
    def structs(s):
        for i, (t, n, a) in enumerate(s.rows):
            if t in s.schemas:
                for j in range(n // s.schemas[t][0]): yield i, t, a + j * s.schemas[t][0]
    def refs(s):
        """file offsets of every reference to a block"""
        out = set(); n = len(s.rows)
        def ok(o): v = U('<Q', s.d, o)[0]; i = v & 0xfffff; return 1 <= i <= n and (v >> 20) < max(s.rows[i - 1][1], 1)
        def walk(h, o):
            for f in s.schemas[h][1]:
                if f[0] == 0x100: continue
                at, k = o + f[1], f[2] & 0xff
                if k == 5: walk(f[3], at)
                elif k == 0x5c: ok(at + 8) and out.add(at + 8)
                elif k in (7, 0x42, 0x52, 0x50): ok(at) and out.add(at)
        for _, t, a in s.structs(): walk(t, a)
        for t, z, a in s.rows:
            if t == 7: out.update(a + i for i in range(0, z - 7, 8) if ok(a + i))
            if t == 0x5c: out.update(a + i + 8 for i in range(0, z - 15, 16) if ok(a + i + 8))
        return out
    def hashes(s):
        """places of 32-bit and 64-bit name codes, and the keys of the records"""
        r = s.refs(); a4, a8, keys = [], [], []
        def walk(h, o, top):
            for f in s.schemas[h][1]:
                if f[0] == 0x100: continue
                at, k = o + f[1], f[2] & 0xff
                if k == 5: walk(f[3], at, False)
                elif k == 0x4a and at not in r:
                    a4.append(at)
                    if top and f[0] == KEY: keys.append(at)
                elif k == 0x4f and at not in r: a8.append(at)
        for i, t, a in s.structs(): walk(t, a, t != ROOT)
        for t, z, a in s.rows:
            if t == 0x4a: a4 += range(a, a + z - 3, 4)
            if t == 0x4f: a8 += range(a, a + z - 7, 8)
        first = {s.rows[b][2] + o for b, o in s.recs}; own = []
        for i, t, a in s.structs():
            if a in first: own += [a + f[1] for f in s.schemas[t][1] if f[0] == KEY and f[2] & 0xff == 0x4a]
        return a4, a8, own

def own_lights(reg, J):
    """lights of the car's own, for the game's register. J: {name, instead, common, jobs, rows}
    - a fixture: any number of lights, each with its lamp (what switches it), joint, preset (kind, colour, strength, size), offset from the joint and turn. Copied from one of the game's (924fe79b, the Schutzen's ambient light).
      **Every light needs a lamp of its own.** The game files them by lamp, one light each (500e5b0): of two with the same lamp, both on joints the car has, only the last is ever on (GT63 build 15 to 17). A joint may have many;
    - and since no job of the game knows such lamps: a copy of each job in 'jobs' (from the sheet 'common') with the new lamps added, in the place of the one the car wears. One job to a slot, as on the game's cars.
    -> [(what it takes the place of, its number)], the blocks, where they point at each other, the records"""
    FIX, ROW, JOB, LAMP, STEP = 0x865400aa, 0xba860a07, 0x0f93517e, 0x69a4bdea, 0x67cbceee; T, F, R, wear = [], [], [], []; key_of = lambda z, t: {f[0]: f[1] for f in z.schemas[t][1]}[KEY]; taken = {U('<I', reg.d, a + key_of(reg, t))[0] for _, t, a in reg.structs() if any(f[0] == KEY for f in reg.schemas[t][1])}
    def number(what): k = fnv(f"{J['name']}/{what}".encode()) & 0xffffffff; assert k > 0xffff and k not in taken, 'that number is taken'; taken.add(k); return k
    def find(z, t, key): return next(a for _, t_, a in z.structs() if t_ == t and U('<I', z.d, a + key_of(z, t))[0] == key)
    f = {x[0]: x[1] for x in reg.schemas[FIX][1]}; x = find(reg, FIX, 0x924fe79b); b = bytearray(reg.d[x:x + reg.schemas[FIX][0]]); i, y = reg.loc(U('<IIQ', b, f[0x804fdca7])[2]); assert reg.rows[i][0] == ROW and reg.schemas[ROW][0] == 64; like = reg.d[reg.rows[i][2] + y:][:64]; o = bytearray(); lamps = [int(r['lamp'], 16) if J.get('raw_lamps') else joaat(r['lamp']) for r in J['rows']]; assert len(set(lamps)) == len(lamps), 'two lights with one lamp'
    for la, r in zip(lamps, J['rows']): q = bytearray(like); struct.pack_into('<II', q, 0, la, joaat(r['joint'])); struct.pack_into('<I', q, 16, int(r['preset'], 16)); struct.pack_into('<4f', q, 32, *r['turn']); struct.pack_into('<4f', q, 48, *r['at'], r['at'][0]); 'kind' in r and struct.pack_into('<Q', q, 8, int(r['kind'], 16)); o += q
    k = number('fixture'); struct.pack_into('<I', b, f[KEY], k); struct.pack_into('<IIQ', b, f[0x804fdca7], len(lamps), len(lamps), 0); T += [(FIX, b), (ROW, o)]; F.append((0, f[0x804fdca7] + 8, 1, 0)); R.append(0); wear.append((J['instead'], k))
    if not J['jobs']: print(f'lights of its own: {len(lamps)}, on lamps the game switches already; in the place of', J['instead']); return wear, T, F, R
    z = Sheet(open(J['common'], 'rb').read())
    for t in (JOB, LAMP, STEP): assert t in reg.schemas and (reg.schemas[t][0], reg.schemas[t][2]) == (z.schemas[t][0], z.schemas[t][2]), 'the job looks different in the register'
    f = {x[0]: x[1] for x in reg.schemas[JOB][1]}
    for old in J['jobs']:
        x = find(z, JOB, int(old, 16)); b = bytearray(z.d[x:x + z.schemas[JOB][0]]); assert not any(b[f[0x2508c5f5]:f[0xd3d4919b]]), 'a job with conditions'; n, _, q = U('<IIQ', b, f[0xd3d4919b]); i, y = z.loc(q); p = z.rows[i][2] + y; at = len(T); L, E = bytearray(), bytearray()
        for m in range(n):
            la, _, c, _, q = U('<IIIIQ', z.d, p + 24 * m); assert la not in lamps; i, y = z.loc(q) if c else (0, 0); F.append((at + 1, 24 * m + 16, at + 2, len(E))) if c else None; L += struct.pack('<IIIIQ', la, 0, c, c, 0); E += z.d[z.rows[i][2] + y:][:4 * c] if c else b''
        for m, la in enumerate(lamps, n): F.append((at + 1, 24 * m + 16, at + 2, len(E))); L += struct.pack('<IIIIQ', la, 0, 1, 1, 0); E += bytes((0, 0, 1, 0))          # on, as int_acc1 is in the game's own
        k = number('job ' + old); struct.pack_into('<I', b, f[KEY], k); struct.pack_into('<IIQ', b, f[0xd3d4919b], n + len(lamps), n + len(lamps), 0); T += [(JOB, b), (LAMP, L), (STEP, E)]; F.append((at, f[0xd3d4919b] + 8, at + 1, 0)); R.append(at); wear.append((old, k))
    print(f'lights of its own: {len(lamps)}, jobs that switch them: {len(J["jobs"])};', ', '.join('%s -> %08x' % w for w in wear)); return wear, T, F, R
def register_fragment(sheets, reg, lights=None):
    """the records of whole sheets, as s21carloader adds them to the game's register"""
    T, R, F = [], [], []; local = {v[2]: h for h, v in reg.schemas.items() if 0x100 <= h < 0x1000}
    for d in sheets:
        z = Sheet(d); skip = {z.lb} | {i for i, r in enumerate(z.rows) if r[0] == ROOT}; ix = {}
        for i, (t, n, a) in enumerate(z.rows):
            if i in skip: continue
            if t in z.schemas:                       # numbers from 0x100 up only mean something inside one file
                size, _, sig = z.schemas[t]
                if 0x100 <= t < 0x1000: t = local[sig]
                assert t in reg.schemas and reg.schemas[t][0] == size and reg.schemas[t][2] == sig, f'type {t:08x} differs in the register'
            else: assert t < 0x100, hex(t)
            ix[i] = len(T); T.append((t, bytearray(d[a:a + n])))
        for o in sorted(z.refs()):
            b = next(i for i, (t, n, a) in enumerate(z.rows) if a <= o < a + n)
            if b in skip: continue
            v = U('<Q', d, o)[0]; q = (v & 0xfffff) - 1; assert q in ix, 'a reference to the record list'
            struct.pack_into('<Q', T[ix[b]][1], o - z.rows[b][2], (ix[q] + 1) | (v >> 20) << 20); F.append((ix[b], o - z.rows[b][2]))
        R += [(ix[b], o) for b, o in z.recs]
    if lights:
        k = len(T); T += [(t, bytearray(b)) for t, b in lights[1]]; R += [(k + b, 0) for b in lights[3]]
        for b, o, to, at in lights[2]: struct.pack_into('<Q', T[k + b][1], o, (k + to + 1) | at << 20); F.append((k + b, o))
    F.sort(); f = b'S21REG01' + struct.pack('<4I', len(T), len(R), len(F), 0)
    for t, b in T: f += struct.pack('<II', t, len(b)) + bytes(b) + b'\0' * (-len(b) % 16)
    return f + b''.join(struct.pack('<II', *x) for x in R + F)

# ---- the PSIN lists
def psin(d):
    at, S, B = 8, [], []
    while True:
        S.append(U('<II', d, at)); pad = d[at + 8:at + 16]; at += 16
        if d[at:at + 8] == b'\x70' * 8 or pad != b'\xaa' * 8: break
    for h, n in S: at = (at + 15) // 16 * 16; B.append((h, d[at:at + n])); at += n
    return B
def psin_schemas(d):
    at = 0
    while d[at:at + 4] != b'LSCH': at += U('>I', d, at + 4)[0]
    L = U('>I', d, at + 4)[0]; s = d[at:at + L]
    n = next(n for n in range(1, 999) if 8 + 32 * n + 16 * sum(U('<H', s, 8 + 32 * k + 30)[0] for k in range(n)) == L); o = {}; p = 8 + 32 * n
    for k in range(n): h, sig = U('<II', s, 8 + 32 * k); sz, fl = U('<II', s, 8 + 32 * k + 24); c = fl >> 16; o[h] = (sz, [U('<4I', s, p + 16 * i) for i in range(c)], sig); p += 16 * c
    return o
SIZE = {1: 1, 0x11: 1, 0x13: 2, 0x4a: 4, 7: 8, 0x4f: 8, 0x5c: 16, 0x34: 16}
def thin_lamps(B, donor, most):
    """keep at most `most` points of each light strip, evenly spaced. The list has little free room, and some cars bring
    over 1000 points. Per lamp the table says first point, number of points."""
    at = {h: i for i, (h, _) in enumerate(B)}; it, pts, tab = (bytearray(B[at[h]][1]) for h in (0x35113883, 0x34, 0x101))
    o = next(o for o in range(0, len(it), 176) if it[o + 8:o + 16] == mm3(donor).to_bytes(8, 'little')); n, q = U('<I', it, o + 112)[0], U('<Q', it, o + 120)[0] >> 20
    groups, q2 = U('<I', it, o + 160)[0], U('<Q', it, o + 168)[0] >> 20
    L = sorted((U('<HH', tab, e), e) for e in (q2 + 272 * g + 24 + 16 * s for g in range(groups) for s in range(16) if tab[q2 + 272 * g + s] < 0x80))
    assert [i for (a, c), _ in L for i in range(a, a + c)] == list(range(n)), 'lamp points not as expected'; old = bytes(pts[q:q + 16 * n]); out = b''
    for (a, c), e in L:
        keep = range(c) if c <= most else [round(i * (c - 1) / (most - 1)) for i in range(most)]
        struct.pack_into('<HH', tab, e, len(out) // 16, len(keep)); out += b''.join(old[16 * (a + i):16 * (a + i) + 16] for i in keep)
    pts += b'\0' * (-len(pts) % 16); m = len(out) // 16; struct.pack_into('<IIQ', it, o + 112, m, m, (at[0x34] + 1) | len(pts) << 20); pts += out
    for h, d in ((0x35113883, it), (0x34, pts), (0x101, tab)): B[at[h]] = (h, bytes(d))
    print(f'lamp points: {n} -> {m}')
def distant_lamps(d, z, L):
    """the car's own sheet says where its lamps are seen from far away: low beam, daytime light, tail light, number plate. They were the donor's places. The tail light's is behind the bumper, or it shines on it (r8_lights.py)"""
    F = {f[0]: f[1] for f in z.schemas[0x689f5ca3][1]}; mean = lambda k: [sum(p[i] for p in L[k]) / len(L[k]) for i in range(3)]; n = 0
    for _, t, a in z.structs():
        if t != 0x689f5ca3: continue
        x = U('<f', d, a + F[0x01166164])[0]; code = U('<I', d, a + F[0x066532dd])[0]; side = 'r' if x > 0 else 'l'
        if code == 0xce2b42de and 'taillight_m' not in L: struct.pack_into('<4f', d, a + F[0x01166164], 0., -1.6, -.05, 0.); n += 1; continue          # the Drafter's tail lamp in the middle, on a car without one: into the body, where nobody sees it
        k = {0xd7629357: 'headlight_' + side, 0xc706971d: 'headlight_' + side, 0x20f1cded: f'drlight_{side}f', 0xb897ec18: 'taillight_' + side, 0x81cd25a3: 'taillight_' + side, 0xf5bf305b: 'platelight1' if x > 0 else 'platelight'}.get(code) if 'taillight_m' not in L else None          # the Drafter's codes
        k = k or {0x8857e9a0: 'headlight_r' if x > 0 else 'headlight_l', 0x08acb399: 'drlight_rf' if x > 0 else 'drlight_lf', 0x9808b14a: 'taillight_m', 0xb23beaee: 'platelight'}.get(code)
        if k in L: p = mean(k); p[0] = p[0] if x else 0.; p[1] = -2.31 if k == 'taillight_m' else p[1]; struct.pack_into('<4f', d, a + F[0x01166164], *p, p[0]); n += 1
    print('lamps seen from far away:', n, 'at their places')
def lamp_divisor(d, z, L):
    """brightness of a glowing shape = lumens x strength of the job / (its area x this number). A car whose lamps are bulbs in reflectors has big ones"""
    F = {f[0]: f[1] for f in z.schemas[0xf142c048][1]}; want = {}; hit = {}
    for i, x in enumerate(L):          # old>new=number: the line of a lamp that can do without becomes another lamp's
        if '>' in x:
            old, x = x.split('>'); L[i] = x; at = [a + F[0x079baba7] for _, t, a in z.structs() if t == 0xf142c048 and U('<I', d, a + F[0x079baba7])[0] == joaat(old)]; assert len(at) == 1, old; struct.pack_into('<I', d, at[0], joaat(x.split('=')[0]))
        want[joaat(x.split('=')[0])] = float(x.split('=')[1])
    for _, t, a in z.structs():
        if t == 0xf142c048 and U('<I', d, a + F[0x079baba7])[0] in want: k = U('<I', d, a + F[0x079baba7])[0]; hit[k] = U('<f', d, a + F[0xfb8b3558])[0]; struct.pack_into('<f', d, a + F[0xfb8b3558], want[k])
    assert set(hit) == set(want), 'the sheet has no such lamp'; print('lamp divisors:', {x.split('=')[0]: f"{hit[joaat(x.split('=')[0])]:g} -> {x.split('=')[1]}" for x in L})
BLINK = {0x5923cf00: 0xad71238f, 0xe2a609c8: 0xe2535aaa}          # left and right
def blinkers(d, z):
    """the car's blinkers and its daytime light are one strip. The game goes through the jobs that are on, by a fixed ranking (hazard, left, right, brakes ... day, night), and the first one that names a joint has it; the
    others leave it alone. The Comet's jobs for the blinkers say nothing of the daytime light, so the night's white came on top of the orange. These two, of the same shared sheet, name it too, and switch it off"""
    F = {f[0]: f[1] for f in z.schemas[0xda592d57][1]}; a = [a for _, t, a in z.structs() if t == 0xda592d57]; assert len(a) == 1; n, _, q = U('<IIQ', d, a[0] + F[0x1ff6a884]); b, y = z.loc(q); at = z.rows[b][2] + y; L = list(U('<%dI' % n, d, at))
    for old, new in BLINK.items(): assert L.count(old) == 1 and new not in L; struct.pack_into('<I', d, at + 4 * L.index(old), new)
    print('blinkers: jobs that switch the daytime light off')
def other_lamps(tab, q2, groups, names=None):
    """the lamps of joints with another name (r8_joints.py). The table: groups of 16 places, first 16 bytes with the last 7 bits of each name (128: free), then 16 bytes each; the bits above them choose the group"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from r8_joints import RENAME; RENAME = RENAME if names is None else names
    spot = lambda h: [q2 + 272 * g + s for g in range(groups) for s in range(16) if tab[q2 + 272 * g + s] < 0x80 and U('<Q', tab, q2 + 272 * g + 16 + 16 * s)[0] == h]; full = lambda g: sum(tab[q2 + 272 * g + s] < 0x80 for s in range(16))
    for a, b in RENAME:
        a, b = joaat(a), joaat(b); e = spot(a)
        if not e: continue
        g, s = divmod(e[0] - q2, 272); assert not spot(b) and full(g) < 16; to = (b >> 7) % groups; free = [i for i in range(16) if tab[q2 + 272 * to + i] == 0x80]; assert free; body = bytes(tab[q2 + 272 * g + 16 + 16 * s + 8:q2 + 272 * g + 32 + 16 * s]); tab[e[0]] = 0x80; j = free[0] if to != g else s; tab[q2 + 272 * to + j] = b & 0x7f; p = q2 + 272 * to + 16 + 16 * j; tab[p:p + 16] = struct.pack('<Q', b) + body
    for g in range(groups):
        for s in range(16):
            c = tab[q2 + 272 * g + s]
            if c < 0x80: h = U('<Q', tab, q2 + 272 * g + 16 + 16 * s)[0]; assert c == h & 0x7f and (h >> 7) % groups == g, 'a lamp the game would not find'
HIDE_POINTS = {}          # --hide-points lamp=x,y,z: a lamp whose shape glows by itself keeps one point, there, where nobody sees it: the game draws its points over the shape
POINT_NAMES = []          # --point-names old=new: lamps in the donor's table of points that become others
def place_lamps(B, donor, lamps, most):
    """give the car's lamps new points of light: lamps = {bone name: points in metres}. Lamps that aren't named keep one
    point at `rest` (inside the car). The last number of a point is how far along the strip it lies."""
    at = {h: i for i, (h, _) in enumerate(B)}; it, pts, tab = (bytearray(B[at[h]][1]) for h in (0x35113883, 0x34, 0x101)); new = {joaat(k): v for k, v in lamps.items() if k != 'rest'}
    o = next(o for o in range(0, len(it), 176) if it[o + 8:o + 16] == mm3(donor).to_bytes(8, 'little')); groups, q2 = U('<I', it, o + 160)[0], U('<Q', it, o + 168)[0] >> 20; out = b''; hit = set(); donor == 'comet7' and other_lamps(tab, q2, groups)          # the joint names the R8 changed
    if POINT_NAMES: other_lamps(tab, q2, groups, POINT_NAMES)
    hide = {joaat(k): [p] for k, p in HIDE_POINTS.items()}; assert set(hide) <= set(new)
    for e in sorted((q2 + 272 * g + 24 + 16 * s for g in range(groups) for s in range(16) if tab[q2 + 272 * g + s] < 0x80), key=lambda e: U('<HH', tab, e)):
        h = U('<Q', tab, e - 8)[0]; P = hide.get(h) or new.get(h, [lamps['rest']]); hit.add(h); P = P if len(P) <= most else [P[round(i * (len(P) - 1) / (most - 1))] for i in range(most)]
        struct.pack_into('<HH', tab, e, len(out) // 16, len(P)); out += b''.join(struct.pack('<4f', *p, (i + .5) / len(P)) for i, p in enumerate(P))
    assert set(new) <= hit, 'the donor has no such lamp: ' + ', '.join(k for k in lamps if k != 'rest' and joaat(k) not in hit)
    pts += b'\0' * (-len(pts) % 16); m = len(out) // 16; struct.pack_into('<IIQ', it, o + 112, m, m, (at[0x34] + 1) | len(pts) << 20); pts += out
    for h, d in ((0x35113883, it), (0x34, pts), (0x101, tab)): B[at[h]] = (h, bytes(d))
    print(f'lamps: {len(new)} placed, {len(hit) - len(new)} put out of sight, {m} points')
def model_fragment(src, dst, donor, new, most=10 ** 6, lamps=None, extra=()):
    """the donor's two items in its class's model list, copied for the list s21carloader adds to"""
    B, C = psin(src), psin(dst); place_lamps(B, donor, lamps, most) if lamps else most < 10 ** 6 and thin_lamps(B, donor, most); S, D = psin_schemas(src), psin_schemas(dst); to = {h: i for i, (h, _) in enumerate(C)}; P, F, seen = {}, [], {}
    def size(h): return S[h][0] if h in S else SIZE[h]
    def copy(b, o, n):
        """copy n elements of block b from offset o; gives the place in the fragment"""
        if (b, o, n) in seen: return seen[b, o, n]
        h, d = B[b]; z = size(h); t = to[h]
        if h in S: assert D[h][0] == z and D[h][2] == S[h][2], 'the lists differ in layout'
        q = P.setdefault(t, bytearray()); al = 16 if h in (0x34, 0x5c, 0x35113883) or 0x100 <= h < 0x1000 else 8 if z % 8 == 0 else 1
        q += b'\0' * (-(len(C[t][1]) + len(q)) % al); at = len(q); q += d[o:o + z * n]; seen[b, o, n] = (t, at)
        def ref(p, n2):
            v = U('<Q', d, o + p)[0]
            if v & 0xfffff and n2: t2, a2 = copy((v & 0xfffff) - 1, v >> 20, n2); F.append((t, at + p, t2, a2))
        def walk(h2, p):
            for i, f in enumerate(S[h2][1]):
                if f[0] == 0x100: continue
                a, k = p + f[1], f[2] & 0xff
                if k == 5: walk(f[3], a)
                elif k in (0x5c, 0x75):               # an array, or a table of groups of 16
                    n2 = U('<I', d, o + a)[0]; ref(a + 8, n2)
                elif k == 7: ref(a, 1)
                else: assert k in (1, 0x11, 0x13, 0x21, 0x34, 0x4a, 0x4d, 0x4f, 0x15, 0x17, 0x50), hex(k)
        for i in range(n):
            if h in S: walk(h, i * z)
            elif h == 0x5c: ref(i * z + 8, U('<I', d, o + i * z)[0])
        return seen[b, o, n]
    name = mm3(donor).to_bytes(8, 'little'); fx = []
    for h in (0x06b510a2, 0x35113883):
        b = next(i for i, x in enumerate(B) if x[0] == h); z = size(h); at = [o for o in range(0, len(B[b][1]), z) if B[b][1][o + 8:o + 16] == name]; assert len(at) == 1; fx.append(copy(b, at[0], 1))
    fresh = []
    for like, n2, box in extra:            # a mod shop part's own model: one more item, with its box
        seen.clear(); was = {t: len(q) for t, q in P.items()}; z = size(0x35113883); at = [o for o in range(0, len(B[b][1]), z) if B[b][1][o + 8:o + 16] == mm3(like).to_bytes(8, 'little')]; assert len(at) == 1, like; t, o = copy(b, at[0], 1); fx.append((t, o)); struct.pack_into('<3f', P[t], o + 80, *box[0]); struct.pack_into('<3f', P[t], o + 96, *box[1]); fresh.append((was, {t: len(q) for t, q in P.items()}, {mm3(like + s).to_bytes(8, 'little'): mm3(n2 + s).to_bytes(8, 'little') for s in LODS}))
    old = {mm3(donor + s).to_bytes(8, 'little'): mm3(new + s).to_bytes(8, 'little') for s in LODS}; n = 0
    for t, q in P.items():
        if C[t][0] in (0x06b510a2, 0x35113883): at = range(8, len(q), size(C[t][0]))
        elif C[t][0] == 0x4f: at = range(0, len(q), 8)
        else: continue
        for o in at:
            own = next((x for a, b, x in fresh if a.get(t, 0) <= o < b.get(t, 0)), old)          # several parts may come from one template: each only in what was copied for it
            if bytes(q[o:o + 8]) in own: q[o:o + 8] = own[bytes(q[o:o + 8])]; n += 1
    assert n == 5 + 4 * len(extra), n
    rb = next(i for i, x in enumerate(C) if x[0] == 0x70a06c31)
    f = b'S21PSIN1' + struct.pack('<4I', len(P), len(F), 1, 0) + b''.join(struct.pack('<II', t, len(q)) + bytes(q) for t, q in sorted(P.items()))
    f += b''.join(struct.pack('<4I', *x) for x in sorted(F)) + struct.pack('<4I', rb, 40, 8, len(fx)) + bytes(8 * len(fx))
    return f + b''.join(struct.pack('<4I', 1, 0, *x) for x in fx)
def handling_fragment(d, donor, new):
    """the donor's handling under the new name; its tuning blocks are the donor's own"""
    B = psin(d); b = next(i for i, x in enumerate(B) if x[0] == 0x90779a14); q = B[b][1]; at = [o for o in range(0, len(q), 72) if U('<I', q, o + 8)[0] == joaat(donor)]; assert len(at) == 1
    it = bytearray(q[at[0]:at[0] + 72]); struct.pack_into('<I', it, 8, joaat(new)); r = next(i for i, x in enumerate(B) if len(x[1]) == 16 and U('<Q', x[1], 0)[0] & 0xfffff == 7 and U('<H', x[1], 8)[0] * 72 == len(q))
    return b'S21PSIN1' + struct.pack('<4I', 1, 0, 0, 1) + struct.pack('<II', b, 72) + bytes(it) + struct.pack('<5I', r, 0, 8, 1, 16) + bytes(8) + struct.pack('<4I', 1, 0, b, 0)

def handling_own(d, donor, new, changes=None):
    """the donor's handling under the new name with its own copy of everything it leads to. handling_fragment links to a fixed
    place in the game's list instead: when another mod has added something to that list, the car gets another car's settings"""
    B, S = psin(d), psin_schemas(d); size = {**SIZE, 0x14: 4, 0x21: 4, 0x4d: 4, 0x31: 16}; P, F, seen = {}, [], {}
    def copy(b, o, n):
        if (b, o, n) in seen: return seen[b, o, n]
        t, x = B[b]; z = S[t][0] if t in S else size[t]; q = P.setdefault(b, bytearray()); al = next(k for k in (16, 8, 4, 2, 1) if z % k == 0); assert o + z * n <= len(x)
        q += b'\0' * (-(len(x) + len(q)) % al); at = len(q); q += x[o:o + z * n]; seen[b, o, n] = b, at
        def ref(p, m):
            v = U('<Q', x, o + p)[0]
            if v & 0xfffff and m: F.append((b, at + p, *copy((v & 0xfffff) - 1, v >> 20, m)))
        def walk(h, p):
            for i, f in enumerate(S[h][1]):
                if f[0] == 0x100: continue
                a, k = p + f[1], f[2] & 0xff
                if k == 5: walk(f[3], a)
                elif k in (0x5c, 0x75): ref(a + 8, U('<I', x, o + a)[0])
                elif k == 7: ref(a, 1)
                elif k == 0x50:                     # a fixed number of elements in place, described by the member before it
                    e = S[h][1][i - 1]; assert e[0] == 0x100 and e[2] & 0xff in (1, 0x11, 0x21, 0x4a, 0x4d, 5), [hex(y) for y in e]
                    if e[2] & 0xff == 5:
                        for g in range(f[3]): walk(e[3], a + g * S[e[3]][0])
                elif k == 0x52: ref(a, U('<H', x, o + a + 8)[0])
                else: assert k in (1, 8, 0x62, 0x65, 0x11, 0x13, 0x14, 0x15, 0x17, 0x21, *range(0x30, 0x3a), 0x4a, 0x4d, 0x4f), hex(k)          # numbers, vectors and names: nothing that leads elsewhere
        for i in range(n):
            if t in S: walk(t, i * z)
            elif t == 7: ref(i * 8, 1)
            else: assert t != 0x5c
        return b, at
    old = handling_fragment(d, donor, new); b, z = U('<II', old, 24); row = bytearray(old[32:32 + z]); v = U('<Q', row, 24)[0]; assert z == 72
    F.append((b, 24, *copy((v & 0xfffff) - 1, v >> 20, U('<I', row, 16)[0]))); assert b not in P; P[b] = row
    if changes: tune(P, F, B, S, b, changes)
    mine = {(t, p) for t, p, _, _ in F}; left = [(t, p, hex(v)) for t, x in P.items() for p in range(0, len(x) - 7, 8) for v in U('<Q', x, p) if 1 <= v & 0xfffff <= len(B) and v >> 20 and v >> 20 < len(B[(v & 0xfffff) - 1][1]) and (t, p) not in mine]; print('own handling:', sum(map(len, P.values())), 'bytes,', len(F), 'links; numbers that look like a link to the game\'s list:', left)
    return b'S21PSIN1' + struct.pack('<4I', len(P), len(F), 0, 1) + b''.join(struct.pack('<II', t, len(x)) + bytes(x) for t, x in sorted(P.items())) + b''.join(struct.pack('<4I', *x) for x in sorted(F)) + old[32 + z:]

def tune(P, F, B, S, row, changes):
    """other numbers in the car's own handling. changes: path -> value. A path starts with the type of the block ('EDF48412'), then the fields; [n] picks from a list; a {} sets several fields of one record.
    The names: what vicerpf's `gta5 handling` calls them, written beside each in mods/amg-gt63/src/handling.json"""
    L = {(b, p): (c, q) for b, p, c, q in F}; b, p = L[row, 24]; n = U('<I', P[row], 16)[0]; top = {}
    for i in range(n): c, q = L[b, p + 8 * i]; top['%08X' % B[c][0]] = c, q
    def step(t, c, q, name):
        h, _, i = name.partition('['); f = S[t][1]; k = next(k for k, x in enumerate(f) if x[0] == int(h, 16)); x = f[k]; kind = x[2] & 0xff; at = q + x[1]; i = int(i[:-1]) if i else None
        if kind == 5: return x[3], c, at
        if kind == 7: c, q = L[c, at]; return B[c][0], c, q
        if kind in (0x5c, 0x75): m = U('<I', P[c], at)[0]; assert i < m; c, q = L[c, at + 8]; return (B[c][0], c, q + i * S[B[c][0]][0]) if B[c][0] in S else (lambda y: (B[y[0]][0], *y))(L[c, q + 8 * i])
        if kind == 0x52: assert i < U('<H', P[c], at + 8)[0]; c, q = L[c, at]; return B[c][0], c, q + i * S[B[c][0]][0]
        if kind == 0x50 and i is not None: e = f[k - 1]; assert e[2] & 0xff == 5 and i < x[3]; return e[3], c, at + i * S[e[3]][0]
        return kind, c, at
    def put(kind, c, at, v):
        if isinstance(v, list): assert kind in (0x33, 0x34, 0x35) and len(v) == 4; was = U('<4f', P[c], at); struct.pack_into('<4f', P[c], at, *v)
        else: assert kind == 0x21, hex(kind); was = U('<f', P[c], at)[0]; struct.pack_into('<f', P[c], at, v)
        return was
    done = []
    for path, v in changes.items():
        a, *rest = path.split('.'); c, q = top[a]; t = B[c][0]
        for name in rest: t, c, q = step(t, c, q, name)
        for h, w in v.items() if isinstance(v, dict) else [(None, v)]:
            k, d, o = step(t, c, q, h) if h else (t, c, q); was = put(k, d, o, w); done.append((path + ('.' + h if h else ''), was, w))
    print('handling tuned:', len(done), 'numbers'); return done
RIM = 0x39d5e253          # slot: how much of the wheel is rim ("Sizing"). A part's number 3d37e0df is the rim's radius as a part of the tyre's
def rim_share(d, z, common, share):
    """every version of the car wears the Sizing part with this share (steps of .01 from .50 to .86) in place of its own. How big the wheel is comes from the car's model (hinges.py, wheels()): steps up or
    down in size and width that a version of the donor wears are taken off, or its tyres stand out of the arches"""
    A, P, R = ({f[0]: f[1] for f in q.schemas[t][1]} for q, t in ((common, 0x9a172293), (common, PART), (z, RECIPE))); size = {U('<I', common.d, a + A[KEY])[0]: a for _, t, a in common.structs() if t == 0x9a172293}; parts = {}; steps = set()
    for _, t, a in common.structs():
        if t == PART and U('<I', common.d, a + P[0x37a6f9ef])[0] in (0x70cc453c, 0xaff34718): steps.add(U('<I', common.d, a + P[KEY])[0])
        if t != PART or U('<I', common.d, a + P[0x37a6f9ef])[0] != RIM: continue
        n, _, q = U('<IIQ', common.d, a + P[0x61e1e572])
        if n == 1: b, x = common.loc(q); w = U('<I', common.d, common.rows[b][2] + x)[0]; parts[U('<I', common.d, a + P[KEY])[0]] = round(U('<f', common.d, size[w] + A[0x3d37e0df])[0], 3) if w in size else None
    new, = (k for k, v in parts.items() if v == share); told = []
    for _, t, a in z.structs():
        if t != RECIPE: continue
        n, _, q = U('<IIQ', d, a + R[0xe89b8540]); b, x = z.loc(q); o = z.rows[b][2] + x; L = list(U('<%dI' % n, d, o)); at = [i for i, v in enumerate(L) if v in parts]; assert len(at) == 1, 'one Sizing part a version'; told.append(parts[L[at[0]]]); struct.pack_into('<I', d, o + 4 * at[0], new)
        for i, v in enumerate(L):
            if v in steps: struct.pack_into('<I', d, o + 4 * i, NOTHING); told[-1] = '%g without step %08x' % (told[-1], v)
    print(f'rims: {share:g} of the tyre on {len(told)} versions (part {new:08x}), were', told); assert told
def wear(d, z, pairs):
    """the car wears another light part from the sheet all cars share, in the place of one it has no use for: old=new, eight hex digits each. The place in the list stays, so nothing in the sheet moves"""
    F = {f[0]: f[1] for f in z.schemas[0xda592d57][1]}; a = [a for _, t, a in z.structs() if t == 0xda592d57]; assert len(a) == 1; hit = 0
    for old, new in ([int(x, 16) for x in p.split('=')] for p in pairs):
        for h in (0x1ff6a884, 0xdd466dfe):
            n, _, q = U('<IIQ', d, a[0] + F[h]); b, y = z.loc(q); at = z.rows[b][2] + y; L = list(U('<%dI' % n, d, at)); assert new not in L
            if old in L: struct.pack_into('<I', d, at + 4 * L.index(old), new); hit += 1
    assert hit == len(pairs), 'the car does not wear that'; print('light parts put on:', ', '.join(p.replace('=', ' -> ') for p in pairs))
NOTHING = 0x3adb3357   # the game's own code for an empty choice
def donor_parts(d, donor):
    """the donor's optional parts that bring a model of their own (hoods, bumpers, spoilers ...), and how many extra
    pieces its body part always carries (the Comet: a front plate bracket, on the bone bumper_f)"""
    z = Sheet(d); PART, PIECE = 0x0caef606, 0x77f2b89e; at = lambda t: {f[0]: f[1] for f in z.schemas[t][1]}; P, Q = at(PART), at(PIECE); piece = {U('<I', d, a + Q[KEY])[0]: U('<Q', d, a + Q[0x8605bf0e])[0] for _, t, a in z.structs() if t == PIECE}; off = {}; extra = None
    for _, t, a in z.structs():
        if t != PART: continue
        n, n2, q = U('<IIQ', d, a + P[0x7e5d1612])
        if not n: continue
        b, o = z.loc(q); L = [U('<I', d, z.rows[b][2] + o + 4 * i)[0] for i in range(n)]; m = [piece.get(x) for x in L]
        if mm3(donor) in m: assert extra is None and m[0] == mm3(donor) and n == n2; extra = n - 1
        else: assert None not in m, 'a part from elsewhere'; off[U('<I', d, a + P[KEY])[0]] = m
    assert extra is not None; return off, extra

WRAP = 0xb07176ab     # a wrap (livery); the records lie in the sheet vehicleinfostr, and vehicleinfo names them
def donor_wraps(d):
    """the donor's optional parts that paint a wrap on the car. They are drawn for the donor's body"""
    z = Sheet(d); P = {f[0]: f[1] for f in z.schemas[PART][1]}; Q = {f[0]: f[1] for f in z.schemas[0x44cc9d8c][1]}; own = {U('<I', d, a + Q[KEY])[0] for _, t, a in z.structs() if t == 0x44cc9d8c}; out = set()
    for _, t, a in z.structs():
        if t != PART: continue
        for f in (0x7e5d1612, 0x61e1e572):
            n, _, q = U('<IIQ', d, a + P[f])
            if n and not own.isdisjoint(U('<%dI' % n, d, z.rows[z.loc(q)[0]][2] + z.loc(q)[1])): out.add(U('<I', d, a + P[KEY])[0])
    return out

PART, PIECE, MAIN = 0x0caef606, 0x77f2b89e, 0x78814510
def roof_part(d, z, spec):
    """turn one of the donor's optional parts, which is switched off anyway, into a roof part of our own. Nothing changes size.
    spec: part (its code), long (a piece with a long list of hidden bones, switched off too), label, tags, pieces = [(piece, bone it hangs on,
    bones it hides, model, how far it is seen (grows with a part's size, the game's highest is 6000), 0 or 2 (not known)]. Gives back the places where the part must stay on offer: the car's own list, which the mod shop shows"""
    at = lambda t: {f[0]: f[1] for f in z.schemas[t][1]}; P, Q, K = at(PART), at(PIECE), at(MAIN); key = {}
    for _, t, a in z.structs():
        if t in (PART, PIECE): key[U('<I', d, a + at(t)[KEY])[0]] = a
    def arr(o): n, m, q = U('<IIQ', d, o); b, x = z.loc(q); return n, z.rows[b][2] + x, q
    users = [U('<Q', d, o)[0] for o in z.refs()]; a = key[spec['part']]; n, o, q = arr(a + P[0x7e5d1612]); assert [U('<I', d, o + 4 * i)[0] for i in range(n)] == [x[0] for x in spec['pieces']]
    struct.pack_into('<I', d, a + P[0x37a6f9ef], spec.get('slot', 0xbc96a7e5)); struct.pack_into('<I', d, a + P[0x73b59518], spec['label'])
    if 'flags' in spec: struct.pack_into('<Q', d, a + P[0x5f648f4f], spec['flags'])
    if 'tags' not in spec: struct.pack_into('<IIQ', d, a + P[0x61e1e572], 0, 0, 0)          # none at all, like 95 of the game's front bumpers
    else:
        n, o, q = arr(a + P[0x61e1e572])
        if n >= len(spec['tags']) and users.count(q) == 1: struct.pack_into('<%dI' % len(spec['tags']), d, o, *spec['tags']); struct.pack_into('<II', d, a + P[0x61e1e572], len(spec['tags']), len(spec['tags'])); print('roof part: tags set')
        else: print('roof part: tags left as they were,', n, 'of them,', users.count(q), 'users')
    free = 'long' in spec
    if free: ln, lo, lq = arr(key[spec['long']] + Q[0x2b490ab7]); assert users.count(lq) == 1
    for code, bone, hide, model, far, mark in spec['pieces']:
        a = key[code]; n, _, q = U('<IIQ', d, a + Q[0x2b490ab7]); o = arr(a + Q[0x2b490ab7])[1] if n else 0
        if not hide: assert not n, 'a list left over'
        elif len(hide) > n: assert free and len(hide) <= ln; free = False; o = lo; struct.pack_into('<Q', d, a + Q[0x2b490ab7] + 8, lq); struct.pack_into('<IIQ', d, key[spec['long']] + Q[0x2b490ab7], n, n, q)      # the two swap lists, so that none has two owners
        else: assert users.count(q) == 1, 'a list others use too'
        if hide: struct.pack_into('<II', d, a + Q[0x2b490ab7], len(hide), len(hide)); struct.pack_into('<%dI' % len(hide), d, o, *map(joaat, hide))
        struct.pack_into('<I', d, a + Q[0x079baba7], joaat(bone)); struct.pack_into('<Q', d, a + Q[0x8605bf0e], mm3(model)); struct.pack_into('<H', d, a + Q[0x8dcff55d], far); struct.pack_into('<I', d, a + Q[0x67d26872], mark)
    keep = []
    for _, t, a in z.structs():
        if t == MAIN: n, o, _ = arr(a + K[0x381baf1b]); keep += [o + 4 * i for i in range(n) if U('<I', d, o + 4 * i)[0] == spec['part']]
    assert len(keep) == 1; return keep
OWN_REAR = ('bumper_r', 'brakelight_m1', 'brake_m1_gls')          # what another rear bumper replaces: the car's own, with the third brake light in its lip
SOFT_TOP = ('SoftTop_01', 'SoftTop_02', 'SoftTop_03', 'frame_base_mesh', 'roof_cover', 'top_frame_front_mesh', 'top_frame_mid_mesh', 'tension_frame_front_mesh', 'fuel_tank', 'doorlight_lf', 'doorlight_rf', 'engine_belt')          # twelve, the most the list holds
def hard_top(new):
    """the R8's coupe body on the Comet: exhaust 19 (two pieces) becomes the roof part, after the Coquette Classic's hard top"""
    return dict(part=0xcd4dc89f, long=0xab3f8144, label=0xf371ff78, tags=(0x0a43f710, 0xfe88d981), pieces=[(0x5a2016ff, 'chassis', SOFT_TOP, new + '_coupe', 6000, 0), (0x1c1b2180, 'bumper_r', ('splitter_r', 'bonnet_mesh'), new + '_panel', 1500, 2)]), [('banshee_roof_stock', new + '_coupe'), ('comet7_bonnet_01', new + '_panel')]

FRONT, REAR, SKIRTS, WING, FENDERS = 0xe7a4b1f5, 0x8d48fd33, 0xa0e3ab7f, 0x8cb81681, 0x47f5fa25          # the shop's slots. Skirts: its page Skirts > Style (5a4394ab is Skirts > Skirt Splitter). Its page Side Steps, for trucks, is our Fenders; the plugin names it so
def kits(new):
    """body kits: {name: (parts for roof_part, the spawn preset that becomes the whole kit, its models)}. The parts are ones of the Comet that are switched off"""
    n = new + '_gt23_'
    return dict(gt23=([dict(part=0x7ac793b4, slot=FRONT, label=0x14a5c205, flags=0x20000000800, pieces=[(0x9ffdfa58, 'bumper_f', ('bumper_f',), n + 'fbmp', 1500, 0)]),
                       dict(part=0x6520da88, slot=REAR, label=0x14a5c205, flags=0x20000000800, pieces=[(0xa7a908cc, 'bumper_r', OWN_REAR, n + 'rbmp', 1500, 0)]),
                       dict(part=0x4b78b8b3, slot=SKIRTS, label=0x71066f36, flags=0x800, pieces=[(0x10ed5611, 'skirt_l', ('skirt_l',), n + 'skrl', 600, 0), (0xbc6303dc, 'skirt_r', ('skirt_r',), n + 'skrr', 600, 0)]),
                       dict(part=0x63eb7789, slot=WING, label=0xcbfd5e85, pieces=[(0xc447b8b2, 'chassis', (), n + 'wing', 1000, 0)])], 0x4b45d516))
RECIPE = 0x51019114
def preset(d, z, recipe, parts):
    """put parts into one of the donor's spawn presets: in place of what it has in the same slot (two parts in one slot, and the later one
    may take the first off again), else where parts that are switched off left an empty choice"""
    at = {f[0]: f[1] for f in z.schemas[RECIPE][1]}; a = next(a for _, t, a in z.structs() if t == RECIPE and U('<I', d, a + at[KEY])[0] == recipe); n, _, q = U('<IIQ', d, a + at[0xe89b8540]); b, x = z.loc(q); o = z.rows[b][2] + x
    P = {f[0]: f[1] for f in z.schemas[PART][1]}; slot = {U('<I', d, a + P[KEY])[0]: U('<I', d, a + P[0x37a6f9ef])[0] for _, t, a in z.structs() if t == PART}
    free = [o + 4 * i for i in range(n) if U('<I', d, o + 4 * i)[0] == NOTHING]; room = len(free)
    for p in parts:
        same = [o + 4 * i for i in range(n) if slot.get(U('<I', d, o + 4 * i)[0]) == slot[p]]; assert len(same) < 2 and (same or free), 'no room in the preset'
        struct.pack_into('<I', d, same[0] if same else free.pop(0), p)
    return room

SET = 0xf5e9d7df
def pages(d, z, at, have, more, most):
    """pages of the shop the donor hasn't, in the places of those that went"""
    L = have + more; assert len(L) <= most, 'no room for a page'; b, x = z.loc(U('<IIQ', d, at)[2]); struct.pack_into('<%dI' % len(L), d, z.rows[b][2] + x, *L); struct.pack_into('<II', d, at, len(L), len(L)); return L
def lean(d, z, J):
    """take out what the donor's shop offers and our car can't use (the list comes from r8_lean.py), and every empty entry: none of the game's
    367 kits and 3879 presets has one. Lists get shorter in place, so nothing changes size"""
    code = lambda k: {int(x, 16) for x in J[k]}; groups, items, stay = code('groups'), code('items'), code('categories'); at = lambda t: {f[0]: f[1] for f in z.schemas[t][1]}; done = {}; count = collections.Counter()
    slot = {U('<I', d, a + at(PART)[KEY])[0]: U('<I', d, a + at(PART)[0x37a6f9ef])[0] for _, t, a in z.structs() if t == PART}
    def cut(o, keep, what):
        n, m, q = U('<IIQ', d, o)
        if not n: return []
        b, x = z.loc(q); p = z.rows[b][2] + x; assert z.rows[b][0] == 0x4a and n == m
        if q not in done: L = U('<%dI' % n, d, p); done[q] = (n, [v for v in L if keep(v)]); struct.pack_into('<%dI' % n, d, p, *done[q][1], *[0] * (n - len(done[q][1]))); count[what] += n - len(done[q][1])
        was, L = done[q]; assert was == n, 'a list used at two lengths'; struct.pack_into('<IIQ', d, o, len(L), len(L), q if L else 0); return L
    good = lambda v: v != NOTHING and v not in items
    for t, f, what in ((MAIN, 0x381baf1b, 'single parts'), (RECIPE, 0xe89b8540, 'entries of presets'), (SET, 0xbf340aab, 'entries of sets')):
        for _, u, a in z.structs():
            if u == t: L = cut(a + at(t)[f], good, what); assert L, 'an empty list'
            if u == t == MAIN: shown = {slot[v] for v in L if v in slot} | stay
    for _, u, a in z.structs():
        if u == MAIN: g = cut(a + at(MAIN)[0xab8e6e7d], lambda v: v not in groups, 'groups of parts'); c = cut(a + at(MAIN)[0xb6bdf2c1], lambda v: v in shown, 'shop categories'); c = pages(d, z, a + at(MAIN)[0xb6bdf2c1], c, [v for v in (FENDERS, SKIRTS) if v in shown and v not in c], len(done[q_ := U('<IIQ', d, a + at(MAIN)[0xb6bdf2c1])[2]][1]) and done[q_][0]) if c else c; print(f'lean: {len(g)} groups and {len(c)} categories stay; taken out:', dict(count)); n, _, q = U('<IIQ', d, a + at(MAIN)[0xab8e6e7d]); b, x = z.loc(q); room = (b, x + 4 * n, x + 4 * done[q][0])
    return room

HOOD, LIP, CAGE, ROOF = 0x659da09b, 0x473ddc0c, 0x75705483, 0xbc96a7e5
TRACK_6 = 0xa588c9a6          # the game's own "Track 6", slot wheel_spacing_front: the front wheels 3 + 3 cm further out. The widebody's front wings stand 9.4 cm further out than the car's own; with 9 cm the tyres were flush with them, too much for the author
TRACK_3, REAR_6 = 0x7d32f8fb, 0x5212a653          # the same slot, 3 cm; and 6 cm at the rear (slot 7c20a488). The Alpil's wings stand out 5 cm further at the front, 6.6 cm at the rear
# ride height (slot e6de018f). The game's handling file says by how much each part moves the car: 5aac579b, which five of the donor's presets wear, 1 cm down; these 1 and 2 cm up. With none the wheels stand 0.7 cm (front) and
# 1.0 cm (rear) higher in the arches than the joints at rest, and the tyres (34.5 cm) fill the arches. The Alpil's and the widebody's front arches are 1 cm lower. The Le Mans keeps its low one, its arches are made for it
SUSPENSION, UP_1, UP_2 = 0xe6de018f, 0xa43dc78e, 0x96b2ac78; HEIGHT = {'Spyder': UP_1, '2023 GT': UP_1, '2020 Coupe': UP_1, '2016': UP_1, 'Vorsteiner': UP_1, 'ABT': UP_1, 'Alpil RSR': UP_2, 'Widebody': UP_2, '2020 Coupe No Wing': UP_1, '2016 Custom': UP_1, 'Alpil Drag': UP_2}
# a look that takes all its wheels from another preset, and what is different then: {slot: the game's part, or None}. The Le Mans had the Comet's old muscle rims, small, on street tyres. The GT's preset has
# race tyres, race brakes, black rims and a low stance; its rear wheels are pulled in, but the Le Mans' rear arches are 4 cm wider and 6 cm higher
WHEELS = {'Le Mans': (0x4b45d516, {0x5fbd8e4d: 0xc6b1c0ce, 0x3db98196: None, 0x7c20a488: 0x447d8b29, 0xf58f0e57: 0x12cf46aa, 0x45331854: 0x7d32f8fb}),
    '2020 Coupe No Wing': (0xd2f83f52, {}), '2016 Custom': (0x9a7376a6, {}), 'Alpil Drag': (0xf20444f2, {})}          # rim_race_021, no rim offset at the rear, rear wheels 1 + 2 cm out and 2.5 cm bigger; "Track 3" at the front: its arches there are 5 cm wider
# three more parts, in records of the Comet's cabin ornaments (no pieces, never offered on the R8). Two take the second piece of one of our parts that needs only its first: {record: (that part, which of its pieces)}, one gets a list of
# its own (hidden()), as every part does whose pieces are not the first of its record's. There are 43 pieces, all in use
SPARE = {0x5c7372bb: (0x342c0a07, 1), 0x73d1c392: (0xc92dc304, 1), 0xe0779061: None}
# what the mod shop colours by the numbers r8_surfaces.py gave our trim. Every version starts with one of each: (body trim, mirror caps, wing, exhaust tips)
HOOD_CARBON = 0xf73ed528; BLACK, CARBON = 0x0d11951a, 0x044a5c6d; WING_BLACK, WING_CARBON = 0x09c09a65, 0x6e9ee3b3; TIPS_CHROME, TIPS_CARBON, TIPS_BLACK = 0x81c0c69b, 0xbc02fb93, 0x32b5cfc8; CAPS = 0xec94531e          # shiny black plastic; glossy twill carbon. The hood: carbon for the Alpils, the other presets have Painted (8f6c99f0) or nothing, which looks the same
FINISH = {'Spyder': (BLACK, CAPS, WING_CARBON, TIPS_CHROME), '2020 Coupe': (BLACK, CAPS, WING_CARBON, TIPS_CHROME), '2020 Coupe No Wing': (BLACK, CAPS, WING_CARBON, TIPS_CHROME), '2016': (BLACK, CAPS, WING_CARBON, TIPS_BLACK), '2016 Custom': (CARBON, CAPS, WING_CARBON, TIPS_BLACK),
    '2023 GT': (BLACK, CAPS, WING_BLACK, TIPS_CARBON), 'Alpil RSR': (CARBON, CAPS, WING_CARBON, TIPS_BLACK), 'Alpil Drag': (CARBON, CAPS, WING_CARBON, TIPS_BLACK), 'Vorsteiner': (CARBON, CAPS, WING_CARBON, TIPS_BLACK), 'ABT': (CARBON, CAPS, WING_CARBON, TIPS_CHROME), 'Widebody': (CARBON, CAPS, WING_BLACK, TIPS_CARBON), 'Le Mans': (CARBON, CAPS, WING_CARBON, TIPS_BLACK)}
# the donor's presets come with a cabin in their own colours, which now reach all of our leather. These two would be orange and yellow all over: black, with that colour as the accent. (The parts that hold the main colour, the accent, the headliner's and a fourth, which that preset has on the seat inserts)
CABIN = {'Alpil Drag': (0xaf1f7f10, 0x958cbca3, 0x2e64f7b5, 0xbbcb332c), 'Le Mans': (0xaf1f7f10, 0x22135ffc, 0x2e64f7b5, 0xccaee7a6)}
def versions(new):
    """the other looks of the BeamNG mod (r8_kits.py), all with the hard top: the shop parts, made of parts of the Comet that are switched off, and one spawn preset for each look.
    Flags say which mod shops sell a part, one bit for each style: bits 0 to 10 are the nine kinds of builds, 11 is what Euroform sells next to 2, 7 and 10; the game's bumpers have only bit 41, and no part with that alone ever showed there.
    A part: (its code, slot, part whose name it takes, flags, pieces). A piece: (its code, joint it hangs on, joints it hides, model, how far it is seen, 0 or 2)"""
    m = lambda n: f'{new}_{n}'; B = 0x20000000800; front = lambda part, piece, n: (part, FRONT, None, B, [(piece, 'bumper_f', ('bumper_f',), m(n + '_front'), 1500, 0)]); rear = lambda part, piece, n: (part, REAR, None, B, [(piece, 'bumper_r', OWN_REAR, m(n + '_rearb'), 1500, 0)])
    wing = lambda part, piece, n, like: (part, WING, like, 0x484, [(piece, 'chassis', (), m(n + '_wings'), 1000, 0)]); hood = lambda part, piece, n, like: (part, HOOD, like, 0x484, [(piece, 'boot', ('boot_mesh',), m(n + '_hoodf'), 1500, 2)])
    fender = lambda part, n, a, b, c=None: (part, FENDERS, None, 0x800, [(a, 'boot', (), m(n + '_fendf'), 1500, 2), (b, 'chassis', (), m(n + '_fendr'), 1500, 0)] + ([(c, 'bumper_f', (), m(n + '_fendb'), 1000, 0)] if c else []))
    skirt = lambda part, a, b, n: (part, SKIRTS, 0x4b78b8b3, 0x800, [(a, 'skirt_l', ('skirt_l',), m(n + '_skrtl'), 600, 0), (b, 'skirt_r', ('skirt_r',), m(n + '_skrtr'), 600, 0)])
    P = dict(y16_front=front(0x6a292f05, 0xab3f8144, 'y16'), alp_front=front(0xb83e0b7b, 0x9f2acde2, 'alp'), vor_front=front(0x493fbd40, 0xdf52ad7b, 'vor'), abt_front=front(0xe608f6d4, 0xdfbc5588, 'abt'), lmh_front=front(0x342c0a07, 0xad2db652, 'lmh'),
        y16_rear=rear(0x983840b2, 0xb4d26b56, 'y16'), alp_rear=rear(0xfaeb0d88, 0x4c65bc54, 'alp'), vor_rear=rear(0x8fa2b4a9, 0xe8d77b66, 'vor'), abt_rear=rear(0xa9d0e905, 0x175db346, 'abt'), wid_rear=rear(0x68e057fa, 0xdf7960c3, 'wid'), lmh_rear=rear(0x2205e453, 0xf90f9486, 'lmh'),
        y16_skirts=skirt(0x9f074fbc, 0xc6a2595d, 0x76550cf9, 'y16'), lmh_skirts=skirt(0x099024cc, 0x42f75cf4, 0x2574cc60, 'lmh'), lmh_hood=hood(0x00b3948f, 0x4383849d, 'lmh', 0x3855d9d4),
        alp_wing=wing(0x31ba3175, 0x1a24b16d, 'alp', 0x8eadc7cd), vor_wing=wing(0x3e084a11, 0x94b6a7a4, 'vor', 0x017832a4), abt_wing=wing(0x8eadc7cd, 0xe33a8ca5, 'abt', 0x017832a4), wid_wing=wing(0x017832a4, 0x8473f5b2, 'wid', 0x8eadc7cd), lmh_wing=wing(0x60095579, 0xddc4a186, 'lmh', 0x8eadc7cd),
        wid_cage=(0x43fd92b4, CAGE, 0x43fd92b4, 0x484, [(0x15480f26, 'chassis', (), m('wid_rcage'), 322, 0)]), spl_lip=(0x73d1c392, LIP, 0x493fbd40, 0x484, [(0x09cd128b, 'bumper_f', (), m('spl_lipfr'), 1000, 0)]), abt_hood=hood(0x5c7372bb, 0x31c572f8, 'abt', 0x3855d9d4),
        lmh_body=(0xf2618d5e, ROOF, 0xcd4dc89f, 0x800, [(0xe3e373a5, 'chassis', SOFT_TOP + ('splitter_r', 'bonnet_mesh'), m('lemans_body'), 6000, 0)]),
        alp_fenders=fender(0x49c07ca9, 'alp', 0x730a4b26, 0x3d8e0f82, 0x8943c552), wid_fenders=fender(0xe258d8be, 'wid', 0x3d583a03, 0x69552032, 0x8c4d22ef), lmh_fenders=fender(0xe0779061, 'lmh', 0x1f93c1f4, 0x096c4d0b))
    top, gts = hard_top(new)[0]['part'], 0x4b78b8b3           # the plain hard top, the 2023 GT's skirts
    V = [('2020 Coupe', 0xd2f83f52, (0x28fca27b, (191, 6, 6)), top, ('abt_wing',)), ('Widebody', 0xddacad08, (0x7d045893, (255, 218, 4)), top, ('wid_fenders', 'spl_lip', 'wid_rear', gts, 'wid_wing', 'wid_cage', TRACK_6, REAR_6)), ('2016', 0x9a7376a6, (0x0ea55bbc, (179, 185, 201)), top, ('y16_front', 'y16_rear', 'y16_skirts')),
        ('Alpil RSR', 0xf20444f2, (0x8c52d264, (75, 196, 21)), top, ('alp_front', 'alp_rear', gts, 'alp_wing', 'alp_fenders', TRACK_3, REAR_6)), ('Vorsteiner', 0x0bc7f735, (0x6845cde6, (16, 125, 240)), top, ('vor_front', 'vor_rear', 'y16_skirts', 'vor_wing')), ('ABT', 0x1ee61d71, (0xca75f9ea, (245, 106, 42)), top, ('abt_front', 'abt_rear', gts, 'abt_hood', 'abt_wing')),
        ('Le Mans', 0x9c1ed749, (0xbf536a49, (255, 255, 255)), None, ('lmh_front', 'lmh_rear', 'lmh_skirts', 'lmh_hood', 'lmh_wing', 'lmh_body', 'lmh_fenders', 'wid_cage')),
        # paint None: the preset's own
        ('2020 Coupe No Wing', 0xeac1e2fc, (0xca75f9ea, (245, 106, 42)), top, ()),
        ('2016 Custom', 0x01ab9cd4, None, top, ('y16_front', 'y16_rear', 'spl_lip', 'vor_wing')), ('Alpil Drag', 0xc2e345d2, None, top, ('alp_front', 'alp_rear', gts, 'alp_wing', 'alp_fenders', 'wid_cage', TRACK_3, REAR_6))]
    return P, V
WING_SAYS = 0x86fb935f          # the record "my surface 71 is the wing's". Without it no wing finish reaches the wing (as with trim, see r8_lean.py). The Comet's own wings list it with other things we don't want
def says(d, z, A, part, codes):
    """wings: of the donor's list on a wing only that record"""
    at = {U('<I', d, a + A[KEY])[0]: a for _, t, a in z.structs() if t == PART}; where = None
    for a in at.values():
        n, _, q = U('<IIQ', part, a + A[0x61e1e572])
        if n and where is None: b, x = z.loc(q); L = U('<%dI' % n, part, z.rows[b][2] + x); where = q + (4 * L.index(WING_SAYS) << 20) if WING_SAYS in L else None
    assert where; [struct.pack_into('<IIQ', d, at[c] + A[0x61e1e572], 1, 1, where) for c in codes]; return len(codes)
def shop_parts(d, z, P):
    """turn switched-off parts of the donor into P's. The hidden joints come later (hidden), when there is room for their lists. Gives back the places where the parts stay on offer"""
    at = lambda t: {f[0]: f[1] for f in z.schemas[t][1]}; A, Q, K = at(PART), at(PIECE), at(MAIN); key = {U('<I', d, a + at(t)[KEY])[0]: a for _, t, a in z.structs() if t in (PART, PIECE)}; label = {k: U('<I', d, a + A[0x73b59518])[0] for k, a in key.items() if U('<I', d, a + A[KEY])[0] == k}; codes = [x[0] for x in P.values()]; pcs = [q[0] for x in P.values() for q in x[4]]
    assert len(set(codes)) == len(codes) and len(set(pcs)) == len(pcs), 'a part used twice'
    for code, slot, like, flags, pieces in P.values():
        if code in SPARE:
            assert U('<IIQ', d, key[code] + A[0x7e5d1612])[0] == 0
            if SPARE[code]: o = key[SPARE[code][0]]; struct.pack_into('<IIQ', d, key[code] + A[0x7e5d1612], 1, 1, U('<Q', d, o + A[0x7e5d1612] + 8)[0] + (4 * SPARE[code][1] << 20))
            for f in (0x756cb465, 0x7a5c560d): d[key[code] + A[f]:key[code] + A[f] + 4] = d[key[0x493fbd40] + A[f]:key[0x493fbd40] + A[f] + 4]
        a = key[code]; n, _, q = U('<IIQ', d, a + A[0x7e5d1612]); b, x = z.loc(q) if n else (0, 0); own = U('<%dI' % n, d, z.rows[b][2] + x) if n else (); same = own[:len(pieces)] == tuple(q[0] for q in pieces); assert same or slot == FENDERS, f'{code:08x}: other pieces'
        struct.pack_into('<II', d, a + A[0x7e5d1612], len(pieces), len(pieces)) if same else struct.pack_into('<IIQ', d, a + A[0x7e5d1612], 0, 0, 0); struct.pack_into('<IIQ', d, a + A[0x61e1e572], 0, 0, 0); struct.pack_into('<I', d, a + A[0x37a6f9ef], slot); struct.pack_into('<I', d, a + A[0x73b59518], 0x14a5c205 if like is None else label[like]); struct.pack_into('<Q', d, a + A[0x5f648f4f], flags)
        for c, bone, _, model, far, mark in pieces: a = key[c]; struct.pack_into('<IIQ', d, a + Q[0x2b490ab7], 0, 0, 0); struct.pack_into('<I', d, a + Q[0x079baba7], joaat(bone)); struct.pack_into('<Q', d, a + Q[0x8605bf0e], mm3(model)); struct.pack_into('<H', d, a + Q[0x8dcff55d], far); struct.pack_into('<I', d, a + Q[0x67d26872], mark)
    m = [a for _, t, a in z.structs() if t == MAIN]; assert len(m) == 1; n, _, q = U('<IIQ', d, m[0] + K[0x381baf1b]); b, x = z.loc(q); o = z.rows[b][2] + x; keep = [o + 4 * i for i in range(n) if U('<I', d, o + 4 * i)[0] in codes]; assert len(keep) == len(codes); return keep
RETIRED = (0x3855d9d4,)          # the carbon hood of versions 8 to 19, now a material. A saved car may still wear the part: it stays in the sheet, empty
def retire(d, z):
    A = {f[0]: f[1] for f in z.schemas[PART][1]}
    for _, t, a in z.structs():
        if t == PART and U('<I', d, a + A[KEY])[0] in RETIRED: struct.pack_into('<IIQ', d, a + A[0x7e5d1612], 0, 0, 0); struct.pack_into('<IIQ', d, a + A[0x61e1e572], 0, 0, 0); struct.pack_into('<I', d, a + A[0x73b59518], 0); struct.pack_into('<I', d, a + A[0x37a6f9ef], HOOD)
# The game's own mod shops (Euroform ...) sell items of the item catalogue (story000.rpf, catalog_sp). A part's field 73b59518 is the code of its item, and a part without a real one is not on offer there.
# The shop lists by that code, but fits the part the item itself names. So each of our parts has an item of the same class, with a price: (the item, the code of its name, the part it is for in the game).
# r8anim.dll gives that name our words, and the item our part, while you are in the R8 (versions.h)
ITEM = dict(y16_front=(0x23cde393, 0x85b2c0a5, 0x6a292f05), alp_front=(0x5e3bf4a0, 0x62cc7ad5, 0x7ac793b4), vor_front=(0x029bdd06, 0x1b1afc13, 0xae996fa5), abt_front=(0x04aa7e54, 0x59d323c6, 0x63311e3f),
    lmh_front=(0x07abff0d, 0x7acd2fe1, 0x8230fbb3), gt23_front=(0x08042c26, 0x681d8a82, 0xf97e0eef), y16_rear=(0x7e949e64, 0x323199a0, 0x6520da88), alp_rear=(0xa3646803, 0xff6033fe, 0x983840b2), vor_rear=(0x021b26a9, 0x72c675fc, 0x78c017cb),
    abt_rear=(0x0850f148, 0xc625cf3d, 0xea9b9e41), wid_rear=(0x08f54002, 0xd1b2ddc3, 0x9ddf1f73), lmh_rear=(0x0d05f431, 0xc30698b3, 0xdc9b79d3), gt23_rear=(0x0eea7b9b, 0x477aff12, 0xd3be709e),
    lmh_hood=(0x07061780, 0xba45a038, 0x6d71f89a), abt_hood=(0x0a3a5ff8, 0x211df87d, 0xaddf10d3),
    coupe=(0xa790d44b, 0xad1c8832, 0x6942d316), soft=(0xad063b99, 0xb56d32e5, 0x0d21b93b),
    y16_skirts=(0x8be45501, 0x1d888aab, 0x60095579), lmh_skirts=(0xa6b0928d, 0xdc5ce3fe, 0xe258d8be), gt23_skirts=(0xb034a36d, 0xfb8f3393, 0x099024cc), alp_wing=(0x1f26babf, 0xcec5e5bf, 0x3e084a11), vor_wing=(0x4301c9d8, 0x79288976, 0x017832a4),
    abt_wing=(0x8cb4dd3d, 0xab6d1f0e, 0x63eb7789), wid_wing=(0xedf920c0, 0xbf71160a, 0x8eadc7cd), lmh_wing=(0xf297619d, 0x98fc6944, 0x31ba3175), gt23_wing=(0x01691d74, 0xfb140b13, 0xf83a961d),
    spl_lip=(0x316c2a53, 0x486a4a6d, 0x493fbd40), wid_cage=(0x20b8fbbb, 0x3b7e5255, 0x43fd92b4),
    alp_fenders=(0x4f90df02, 0x4a3d2722, 0xea65c12c), wid_fenders=(0x35b4a382, 0x76212579, 0x3b1cc005), lmh_fenders=(0x53463fe3, 0xd6ede711, 0x328add7b))          # side steps of three trucks
NAMES = dict(coupe='Hard Top', soft='Soft Top', lmh_body='Le Mans Hard Top', gt23_front='2023 GT Front Bumper', gt23_rear='2023 GT Rear Bumper', gt23_skirts='2023 GT Side Skirts', gt23_wing='2023 GT Wing',
    y16_front='2016 Front Bumper', y16_rear='2016 Rear Bumper', y16_skirts='2016 Side Skirts', alp_front='Alpil Front Bumper', alp_rear='Alpil Rear Bumper', alp_wing='Alpil Wing', vor_front='Vorsteiner Front Bumper', vor_rear='Vorsteiner Rear Bumper', vor_wing='Vorsteiner Wing',
    abt_front='ABT Front Bumper', abt_rear='ABT Rear Bumper', abt_wing='R8 Rear Wing', abt_hood='Hood Without Rings', wid_rear='Widebody Rear Bumper', wid_wing='Widebody Wing', wid_cage='Roll Cage', spl_lip='Front Splitter',
    lmh_front='Le Mans Front Bumper (Wide)', lmh_rear='Le Mans Rear Bumper (Wide)', lmh_skirts='Le Mans Side Skirts', lmh_hood='Le Mans Hood', lmh_wing='Le Mans Wing', alp_fenders='Alpil Wide Fenders', wid_fenders='Widebody Fenders', lmh_fenders='Le Mans Fenders')
HIDDEN = {'lmh_body'}          # no shop item: the game's shop doesn't show it (the author: it changes too little), but the Le Mans wears it, for its wider rear arches. No preset of 25 cars wears a part that isn't in the car's list, so it stays in the list
PAGES = {'47F5FA25': 'Fenders', '8060F939': 'Fenders', 'C1D29367': 'Fenders'}          # headings of the shop's menu. The game has the words Side Steps under three codes: the slot, the line in the menu, the page's title
# The car's own name. The game takes it from three text codes in the car's sheet: the maker, the model ("Jason's ~1~") and both in one. The donor's say Pfister and Comet S2, and its model code becomes the add-on's name, for which there is
# no text: the game showed "Jason's" and nothing. So they point to two texts that are in the table the game always has (VISE can only replace texts that are there) and that no script and no data uses. The plugin puts Audi and R8 there for good.
# Without a hook that replaces texts the car is a "Custom Vehicle", "Supercar"
BRAND, MODEL, MODEL_2 = 0xf9b9ccb4, 0x37704fa0, 0x06986915          # the second one ("Custom vehicle") is for the plugin: the game's info view only takes a new name over with a new code
# Its own item in the game's catalogue too. A car's kit names an item, the item names the kit, and the game finds an owned car that way (Scooter Bros, garages): with the donor's item an owned R8 was a Comet S2 there. An add-on can't add an
# item, but the catalogue has 25 vehicle items whose kit no car has. "Fire Truck" (not the fire truck you see, that is another one) has every price a car needs, close to the Comet's: worth $270,000, to register $31,750 (250,000 and 31,250).
# No script and no data sheet uses it. So our kit takes the code that this item names, and names the item. The plugin puts R8 over its name
OWN_ITEM, OWN_KIT = 0xf6e35ff6, 0x9a1942aa
TRACKERS = (0x3a402c7e, 0xbcd8a25f, 0x6cfddd3e)          # what the common sheet has for slot 8c570222
def own_item(d, z, item, new=OWN_ITEM):
    A = {f[0]: f[1] for f in z.schemas[MAIN][1]}; a = [a for _, t, a in z.structs() if t == MAIN]; assert len(a) == 1 and U('<I', d, a[0] + A[0x73b59518])[0] == item; struct.pack_into('<I', d, a[0] + A[0x73b59518], new)
def own_name(d, z, brand=BRAND, model=MODEL):
    T = 0xe59aa857; A = {f[0]: f[1] for f in z.schemas[T][1]}; a = [a for _, t, a in z.structs() if t == T]; assert len(a) == 1
    for f, c in ((0x3db8df3e, brand), (0x120e5836, model), (0x27b00dc1, model)): struct.pack_into('<I', d, a[0] + A[f], c)
def rename(d, z, new, codes):
    """every part of ours gets a shop item of its own. codes: {name in NAMES: the part's code in the donor's sheet}. Gives back {the code of the item's name: our words}"""
    A = {f[0]: f[1] for f in z.schemas[PART][1]}; at = {U('<I', d, a + A[KEY])[0]: a for _, t, a in z.structs() if t == PART}; assert set(codes) == set(NAMES) == set(ITEM) | HIDDEN, set(codes) ^ set(NAMES) | set(NAMES) ^ set(ITEM); assert len({x[0] for x in ITEM.values()}) == len({x[1] for x in ITEM.values()}) == len(ITEM)
    for k, c in codes.items(): struct.pack_into('<I', d, at[c] + A[0x73b59518], ITEM[k][0] if k in ITEM else 0)
    return {'%08X' % ITEM[k][1]: NAMES[k] for k in codes if k in ITEM}

RELATION = 0x51aab7c1          # "with this part ...": kind 5: this finish is on it to begin with, 4: that group of finishes is not on offer, 3 and 2: that slot is (read off the game's own parts, 30 December 2026)
def shop_finishes(d, z, SHOP, room, common):
    """finishes for the shop parts. A part's list 61e1e572 ('says') names records: which surfaces are its own (without the right one some finishes never reach it) and what it wears to begin with. The lists go into the room lean() left.
    relations: {a relation record of the car's own sheet nobody needs: [kind, finish]}; finishes: {slot: finish} for all presets"""
    at = lambda t, q=z: {f[0]: f[1] for f in q.schemas[t][1]}; A, R = at(PART), at(RELATION); b, o, end = room; have = {}; n = 0
    rec = {U('<I', d, a + R[KEY])[0]: a for _, t, a in z.structs() if t == RELATION}; part = {U('<I', d, a + A[KEY])[0]: a for _, t, a in z.structs() if t == PART}
    for k, (kind, code) in SHOP.get('relations', {}).items(): a = rec[int(k, 16)]; d[a + R[0x3165b05d]] = kind; struct.pack_into('<I', d, a + R[0x5eb5e655], int(code, 16))
    for x in SHOP['parts']:
        L = tuple(int(v, 16) for v in x.get('says', ()))
        if not L: continue
        if L not in have: assert o + 4 * len(L) <= end, 'no room for what the parts say'; struct.pack_into('<%dI' % len(L), d, z.rows[b][2] + o, *L); have[L] = o; o += 4 * len(L)
        struct.pack_into('<IIQ', d, part[int(x['part'], 16)] + A[0x61e1e572], len(L), len(L), (b + 1) | have[L] << 20)
    want = {int(k, 16): int(v, 16) for k, v in SHOP.get('finishes', {}).items()}; slot = {}
    for q in (Sheet(common), z): B = at(PART, q); slot.update({U('<I', q.d, a + B[KEY])[0]: U('<I', q.d, a + B[0x37a6f9ef])[0] for _, t, a in q.structs() if t == PART})
    assert all(slot.get(v) == k for k, v in want.items()), 'a finish of another slot'
    for _, t, a in z.structs():
        if t != RECIPE: continue
        m, _, q = U('<IIQ', d, a + at(RECIPE)[0xe89b8540]); y, x = z.loc(q)
        for i in range(m):
            p = z.rows[y][2] + x + 4 * i; v = U('<I', d, p)[0]
            if slot.get(v) in want and v != want[slot[v]]: struct.pack_into('<I', d, p, want[slot[v]]); n += 1
    print(f'finishes: {len(have)} lists for the shop parts, {len(SHOP.get("relations", {}))} records say what a part wears to begin with, {n} choices of the presets changed, {(end - o) // 4} places left')
def hidden(d, z, P, room):
    """the lists of joints the pieces hide, in the room lean() left. Lists that say the same are one"""
    Q = {f[0]: f[1] for f in z.schemas[PIECE][1]}; A = {f[0]: f[1] for f in z.schemas[PART][1]}; key = {U('<I', d, a + Q[KEY])[0]: a for _, t, a in z.structs() if t == PIECE}; part = {U('<I', d, a + A[KEY])[0]: a for _, t, a in z.structs() if t == PART}; b, o, end = room; have = {}
    for x in P.values():
        for c, _, hide, *_ in x[4]:
            if not hide: continue
            if hide not in have: assert o + 4 * len(hide) <= end, 'no room for the hidden joints'; struct.pack_into('<%dI' % len(hide), d, z.rows[b][2] + o, *map(joaat, hide)); have[hide] = o; o += 4 * len(hide)
            struct.pack_into('<IIQ', d, key[c] + Q[0x2b490ab7], len(hide), len(hide), (b + 1) | have[hide] << 20)
    for x in P.values():          # the parts that have none of their own pieces: a list for them too
        if U('<I', d, part[x[0]] + A[0x7e5d1612])[0] == 0: n = len(x[4]); assert o + 4 * n <= end, 'no room for a list of pieces'; struct.pack_into('<%dI' % n, d, z.rows[b][2] + o, *(q[0] for q in x[4])); struct.pack_into('<IIQ', d, part[x[0]] + A[0x7e5d1612], n, n, (b + 1) | o << 20); o += 4 * n
    print(f'hidden joints: {len(have)} lists, {(end - o) // 4} places of the room left')
def dress(d, z, recipe, parts, paint, J):
    """a whole look in one of the donor's spawn presets: our parts, a paint, no wrap. A part goes in the place of the one in its slot, else of an empty choice, a wrap, or something that does nothing on our car"""
    at = {f[0]: f[1] for f in z.schemas[RECIPE][1]}; P = {f[0]: f[1] for f in z.schemas[PART][1]}; slot = {U('<I', d, a + P[KEY])[0]: U('<I', d, a + P[0x37a6f9ef])[0] for _, t, a in z.structs() if t == PART}; code = lambda k: {int(x, 16) for x in J[k]}; paints, wraps, idle, off = code('paints'), code('wraps'), code('idle'), code('items')
    a = next(a for _, t, a in z.structs() if t == RECIPE and U('<I', d, a + at[KEY])[0] == recipe); n, _, q = U('<IIQ', d, a + at[0xe89b8540]); b, x = z.loc(q); o = z.rows[b][2] + x; get = lambda i: U('<I', d, o + 4 * i)[0]; put = lambda i, v: struct.pack_into('<I', d, o + 4 * i, v); gone = 0
    p = [i for i in range(n) if get(i) in paints]; assert len(p) == 1, 'no paint to change'
    if paint: put(p[0], paint[0]); struct.pack_into('<4B', d, a + at[0x5bdc13e3], *paint[1], 255)
    for i in range(n):
        if get(i) in wraps: put(i, NOTHING)
    free = [i for i in range(n) if get(i) == NOTHING] + [i for i in range(n) if get(i) in off]; last = [i for i in range(n) if get(i) in idle]
    for v in parts:
        same = [i for i in range(n) if slot.get(get(i)) == slot[v]] if v in slot else []; assert len(same) < 2          # a part of the game's own: the presets have none of its slot (seen)
        if not same and not free: gone += 1
        put(same[0] if same else free.pop(0) if free else last.pop(), v)
    return gone

def wheels(d, z, recipe, source, other, J):
    """all wheel parts of preset `source` in preset `recipe` in place of its own, with the changes `other`"""
    kind = {int(k, 16): int(v, 16) for k, v in J['wheel'].items()}; idle = {int(x, 16) for x in J['idle']}; at = {f[0]: f[1] for f in z.schemas[RECIPE][1]}; W = {U('<I', d, a + at[KEY])[0]: a for _, t, a in z.structs() if t == RECIPE}
    def place(r): n, _, q = U('<IIQ', d, W[r] + at[0xe89b8540]); b, x = z.loc(q); return n, z.rows[b][2] + x
    n, o = place(source); have = {kind[v]: v for v in U('<%dI' % n, d, o) if v in kind}; have.update(other); new = [v for v in have.values() if v]; n, o = place(recipe); L = list(U('<%dI' % n, d, o)); gone = sum(v in kind for v in L); L = [NOTHING if v in kind else v for v in L]
    free = [i for i, v in enumerate(L) if v == NOTHING] + [i for i, v in enumerate(L) if v in idle][::-1]; assert len(free) >= len(new), 'no room for the wheels'
    for i, v in zip(free, new): L[i] = v
    struct.pack_into('<%dI' % n, d, o, *L); return gone, len(new)

def height(d, z, recipe, part, J):
    """one ride height part in a preset, in place of the one it has"""
    kind = {int(k, 16): int(v, 16) for k, v in J['wheel'].items()}; idle = {int(x, 16) for x in J['idle']}; at = {f[0]: f[1] for f in z.schemas[RECIPE][1]}; a = next(a for _, t, a in z.structs() if t == RECIPE and U('<I', d, a + at[KEY])[0] == recipe); n, _, q = U('<IIQ', d, a + at[0xe89b8540]); b, x = z.loc(q); o = z.rows[b][2] + x; L = U('<%dI' % n, d, o)
    old = [i for i, v in enumerate(L) if kind.get(v) == SUSPENSION]; assert len(old) < 2; free = old or [i for i, v in enumerate(L) if v == NOTHING] or [i for i, v in enumerate(L) if v in idle][::-1]; struct.pack_into('<I', d, o + 4 * free[0], part); return f'{L[free[0]]:08x}'

def exchange(d, z, recipe, new, J):
    """finishes and colours of the game's own in a preset, each in place of the one of its slot. new: {its code}, slots from r8_lean.py"""
    slots = {int(k, 16): int(v, 16) for k, v in J['slots'].items()}; idle = {int(x, 16) for x in J['idle']}; at = {f[0]: f[1] for f in z.schemas[RECIPE][1]}; a = next(a for _, t, a in z.structs() if t == RECIPE and U('<I', d, a + at[KEY])[0] == recipe); n, _, q = U('<IIQ', d, a + at[0xe89b8540]); b, x = z.loc(q); o = z.rows[b][2] + x; L = list(U('<%dI' % n, d, o)); put = 0
    for v in new:
        same = [i for i, w in enumerate(L) if slots.get(w) == slots[v]]; assert len(same) < 2, 'two of one slot'; free = same or [i for i, w in enumerate(L) if w == NOTHING] or [i for i, w in enumerate(L) if w in idle and w not in new][::-1]; assert free, 'no place for a finish'; put += not same; L[free[0]] = v
    struct.pack_into('<%dI' % n, d, o, *L); return put

def diff(old, new):
    assert len(old) == len(new); L = []; i = 0
    if old != new:
        w = [k for k in range(0, len(old), 65536) if old[k:k + 65536] != new[k:k + 65536]]
        for k in w:
            for i in range(k, min(k + 65536, len(old))):
                if old[i] != new[i]:
                    if L and i - L[-1][1] <= 8: L[-1][1] = i + 1
                    else: L.append([i, i + 1])
    return b'S21DIFF1' + struct.pack('<QQII', len(old), fnv(old), len(L), 0) + b''.join(struct.pack('<II', a, b - a) + new[a:b] for a, b in L)

def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('s21build', 'game', 'donor', 'archive', 'name', 'out')]; p.add_argument('--shop', help='mod shop parts of our own in the place of ones the donor has switched off: a .json, see mods/sl63/src/mansory_shop.py'); p.add_argument('--models'); p.add_argument('--point-names', nargs='*', default=[]); p.add_argument('--hide-points', nargs='*', default=[]); p.add_argument('--wear', nargs='*', default=[], help='old=new: light parts to change'); p.add_argument('--rim-share', type=float, help='how much of the wheel is rim, .82 for one: the same on every version of the car'); p.add_argument('--common', help='the sheet all cars share, for --rim-share'); p.add_argument('--own-lights', help='a .json with the lights of a fixture of its own: name, instead (the fixture of the donor it takes the place of), rows'); p.add_argument('--gauges', help='the film the game draws on the live display, by its name, vit_schutzen for one (data.rpf, 69f88677df5f5a54.rpf)'); p.add_argument('--own-name', help='a .json with the catalogue item, kit code and names that are this car\'s alone (mods/amg-gt63/src/own_name.json): it can be registered, owned and stored. Writes own_name.h beside the models for car_plugin.c -DNAME'); p.add_argument('--tune', help='a .json with the handling to start from and the numbers to change'); p.add_argument('--complete', action='store_true', help='the five sheets whole and the handling with its own settings, so that mods which change the donor or the shared handling list do no harm. The package then holds game data'); p.add_argument('--pieces', help='what the kit pieces\' models are called before the _, and what the codes of the parts are made from: stays when the car gets another name'); p.add_argument('--lamp-points', type=int, default=24); p.add_argument('--lamp-divisor', nargs='*', default=[], metavar='JOINT=N', help='the lights sheet divides a lamp\'s brightness by this: 15 for the Drafter\'s brake bulbs in their reflectors, .05 for the Comet\'s glowing bars'); p.add_argument('--lamps', help='.json with new points of light per lamp bone'); p.add_argument('--roof-anim', help='.zcd from roof_anim.py: the car\'s own roof animation in place of the donor\'s'); p.add_argument('--kit', action='append', default=[], help='a body kit from kits(), its models in the models folder; needs --hard-top'); p.add_argument('--versions', help='.json to write: all of versions(), the other looks, each with a preset. Its models in the models folder; needs --hard-top, --kit gt23 and --lean'); p.add_argument('--lean', help='.json from r8_lean.py: what to take out of the donor\'s shop'); p.add_argument('--hard-top', action='store_true', help='<new name>_coupe*.zft and _panel*.zft from r8_part.py in the models folder: a hard top in the mod shop'); p.add_argument('--own-body', action='store_true', help='the models are another car: none of the donor\'s optional parts may appear on it'); p.add_argument('--virt', type=int, nargs=3, required=True, metavar=('FAR', 'HI', 'MID')); p.add_argument('--model-virt', type=int, nargs=3, metavar=('FAR', 'HI', 'MID'), help='the virtual sizes of the models in --models, where the writer had to make one bigger (default: the donor\'s)'); a = p.parse_args()
    HIDE_POINTS.update((k, [float(c) for c in v.split(',')]) for k, v in (x.split('=') for x in a.hide_points)); POINT_NAMES.extend(tuple(x.split('=')) for x in a.point_names)
    a.s21build = os.path.abspath(a.s21build); donor, new = a.donor, a.name; pre = a.pieces or new; V = 'levels/americas/vehicles/'; META = mm3('packs/base/data/vehicles/vehicle_metadata'); BVH = 'pack/core_bvh4/core_bvh4.rpf'; arch = mm3(V + a.archive)
    want = {s: ('packs.rpf', META, mm3(f'{donor}/{s}')) for s in SHEETS}
    want.update({'model' + s: ('levels.rpf', arch, mm3(donor + s)) for s in LODS}); want.update({'rt' + s: (BVH, mm3(V + a.archive + '_bvh'), mm3(donor + s)) for s in LODS})
    want.update(register=('packs.rpf', META, mm3('lights_and_vehicleinfo')), src=('levels.rpf', arch, mm3(a.archive)), dst=('levels.rpf', mm3(V + 'vehicles_cars_compact'), mm3('vehicles_cars_compact')), walk=('navmeshes.rpf', 0xf657f29853e656af, 0x9cb6b7b081fcd2d2), handling=('data.rpf', 0, 0xffa84d3f6db63be3))
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(5) as ex:
        def get(k):
            f, ar, e = want[k]; o = os.path.join(tmp, k); r = subprocess.run([a.s21build, '--get', a.game, f, '%x' % ar, '%x' % e, o], capture_output=True, text=True)
            if r.returncode: sys.exit(f'{k}: {r.stderr.strip()}')
            return k, open(o, 'rb').read()
        G = dict(ex.map(get, want))
    out = os.path.join(a.out, new); os.makedirs(out, exist_ok=True); new4, new8, don8 = joaat(new), mm3(new).to_bytes(8, 'little'), mm3(donor).to_bytes(8, 'little'); grafts = []
    reg = Sheet(G['register']); taken = {U('<I', reg.d, o)[0] for o in reg.hashes()[2]}
    if any(U('<Q', reg.d, o)[0] == mm3(new) for o in reg.hashes()[1]) or new4 in taken: sys.exit(f'{new}: the game already has that name')
    lit = own_lights(reg, OL := json.load(open(a.own_lights))) if a.own_lights else None
    if lit: a.wear = a.wear + ['%s=%08x' % w for w in lit[0]]
    # every record of the donor gets a key of its own, everywhere it is used
    H = {s: Sheet(G[s]).hashes() for s in SHEETS}; keys = sorted({U('<I', G[s], o)[0] for s in ('vehicleinfo', 'lights') for o in H[s][2]}); missing = [k for k in keys if k not in taken]; ids = {joaat(donor): new4}
    # the car's sheet also lists its other sheets by name. If these keep the donor's names, the game never opens the new
    # car's own and draws only the outline it has for far away
    ids.update({joaat(f'{donor}/{s}'): joaat(f'{new}/{s}') for s in SHEETS}); own = {joaat(f'{new}/{s}') for s in ('vehicleinfostr', 'hullinfo', 'handlinginfo')}
    # the wraps too: with the donor's IDs, the game mixes the two cars' wraps up and crashes once one of the cars is unloaded
    z = Sheet(G['vehicleinfostr']); wraps = sorted({U('<I', z.d, a + f[1])[0] for _, t, a in z.structs() if t == WRAP for f in z.schemas[t][1] if f[0] == KEY}); assert not set(wraps) & set(keys)
    for k in keys + wraps:
        n = fnv(f'{pre}/{k:08x}'.encode()) & 0xffffffff
        while n in taken or n < 0x10000: n = (n * 16777619 + 1) & 0xffffffff
        taken.add(n); ids[k] = n
    if a.versions: z = Sheet(G['vehicleinfo']); kit = [U('<I', z.d, x + dict((f[0], f[1]) for f in z.schemas[MAIN][1])[KEY])[0] for _, t, x in z.structs() if t == MAIN]; assert len(kit) == 1 and kit[0] in ids and OWN_KIT not in taken; ids[kit[0]] = OWN_KIT; taken.add(OWN_KIT)
    if a.own_name:
        assert not a.versions; NAME = json.load(open(a.own_name, encoding='utf8')); n_item, n_kit, n_like, n_brand, n_model = (int(x, 16) for x in (NAME['item'], NAME['kit'], NAME['like'], NAME['brand'][0], NAME['model'][0])); z = Sheet(G['vehicleinfo']); kit = [U('<I', z.d, x + dict((f[0], f[1]) for f in z.schemas[MAIN][1])[KEY])[0] for _, t, x in z.structs() if t == MAIN]
        assert len(kit) == 1 and kit[0] in ids and n_kit not in taken, 'that kit code is taken'; assert not any(U('<I', reg.d, x + dict((f[0], f[1]) for f in reg.schemas[MAIN][1])[0x73b59518])[0] == n_item for _, t, x in reg.structs() if t == MAIN), 'a car of the game has that item'; ids[kit[0]] = n_kit; taken.add(n_kit)
    if a.roof_anim:           # the sheet names the animation's dictionary, which lies in the same archive as the car's models
        clip = open(a.roof_anim, 'rb').read(); va = clip[0x38:0x38 + (clip[0x47] & 0x7f)].decode(); vo = 'va_' + donor; assert va != vo and U('<I', clip, 0x68)[0] == joaat(va); old4 = struct.pack('<I', joaat(vo)); assert sum(U('<I', G['vehicleinfo'], o)[0] == joaat(vo) for o in H['vehicleinfo'][0]) == 1, 'the donor has no roof animation of its own'; ids[joaat(vo)] = joaat(va)
    print(f'{len(keys)} record keys renamed ({len(missing)} of them not in the register)'); done = {}
    def add(file, ar, name, ty, virt, path, data, h32=True):
        g = dict(file=file, archive='%016x' % ar, name='%016x' % mm3(new + name), ty=ty, like='%016x' % mm3(donor + name), virt=virt, path=path)
        if h32: g['h32'] = joaat(new + name)
        open(os.path.join(out, path), 'wb').write(data); grafts.append(g)
    for s in SHEETS:
        d = bytearray(G[s]); a4, a8, _ = H[s]; n = 0; keep = []
        if s == 'vehicleinfo' and a.hard_top: assert donor == 'comet7' and a.own_body; keep = roof_part(d, Sheet(G[s]), hard_top(pre)[0]); keep += [o for k in a.kit for x in kits(pre)[k][0] for o in roof_part(d, Sheet(G[s]), x)]; keep += shop_parts(d, Sheet(G[s]), versions(pre)[0]) if a.versions else []; retire(d, Sheet(G[s])) if a.versions else None
        if s == 'vehicleinfo' and a.shop:
            assert a.own_body and not a.hard_top; SHOP = json.load(open(a.shop)); hx = lambda v: int(v, 16)
            for x in SHOP['parts']: keep += roof_part(d, Sheet(G[s]), {**{k: hx(x[k]) for k in ('part', 'slot', 'label', 'long', 'flags') if k in x}, 'pieces': [(hx(q['piece']), q['bone'], tuple(q['hide']), q['model'], q['seen'], 0) for q in x['pieces']]})
        if s == 'vehicleinfo' and a.own_body:         # as the Opel's author did: the parts stay in the sheet, but every place that offers one offers nothing
            off, extra = donor_parts(G[s], donor); w = donor_wraps(G[s]); off = set(off) | w | (set(SPARE) if a.versions else set()); places = set(H[s][2]) | set(keep); hits = [o for o in a4 if o not in places and U('<I', d, o)[0] in off]
            for o in hits: struct.pack_into('<I', d, o, NOTHING)
            if a.own_name:          # five of the Drafter's presets have a police tracker: with one, a Pay 'n' Spray says "Tracker can't be removed" early in the story
                t = [o for o in a4 if o not in places and U('<I', d, o)[0] in TRACKERS]; [struct.pack_into('<I', d, o, NOTHING) for o in t]; print(f'police trackers taken out of the presets: {len(t)}')
            print(f'{len(off)} optional parts of the donor switched off in {len(hits)} places, {len(w)} of them wraps; fixed extra pieces that stay on the car: {extra}')
            at = next({f[0]: f[1] for f in Sheet(G[s]).schemas[t][1]} for _, t, _ in Sheet(G[s]).structs() if t == RECIPE); shown = sorted(ids[U('<I', d, x + at[KEY])[0]] for _, t, x in Sheet(G[s]).structs() if t == RECIPE)[:4]          # the game's list of a car's presets, and so Kerosene's Next Preset, stops after the four lowest codes
            for k in a.kit: r = kits(pre)[k]; assert ids[r[1]] in shown, 'the game would never list that preset'; n_ = preset(d, Sheet(G[s]), r[1], [hard_top(pre)[0]['part']] + [x['part'] for x in r[0]]); print(f'kit {k}: preset {ids[r[1]]:08X} ({n_} free places in it), parts', ', '.join('%08X' % ids[x['part']] for x in r[0]), 'with the hard top', '%08X' % ids[hard_top(pre)[0]['part']])
        if s == 'vehicleinfo' and a.versions:
            J = json.load(open(a.lean)); J.update({k: [x for x in J[k] if int(x, 16) not in SPARE] for k in ('items', 'idle')}); VP, VL = versions(pre); say = {}; top_ = hard_top(pre)[0]['part']
            for name, rec, paint, top, parts in VL: LP = ([top] if top else []) + [VP[x][0] if x in VP else x for x in parts]; k = dress(d, Sheet(G[s]), rec, LP, paint, J); say[name] = dict(preset='%08X' % ids[rec], parts=['%08X' % ids[x] for x in LP if x in ids], listed=ids[rec] in shown); print(f'{name}: preset {ids[rec]:08X}{" (in Next Preset)" if ids[rec] in shown else ""}, {len(LP)} parts, {k} idle finishes gave their place')
            for name, rec, *_ in VL:
                if name in WHEELS: print(f'{name}: %d wheel parts out, %d in' % wheels(d, Sheet(G[s]), rec, *WHEELS[name], J))
            for name, rec in [(x[0], x[1]) for x in VL] + [('Spyder', 0xcc720a93), ('2023 GT', kits(pre)['gt23'][1])]:
                if name in HEIGHT: print(f'{name}: ride height part {HEIGHT[name]:08x} in place of', height(d, Sheet(G[s]), rec, HEIGHT[name], J))
            for rec in sorted(U('<I', d, x + at[KEY])[0] for _, t, x in Sheet(G[s]).structs() if t == RECIPE):          # also those nobody uses: a car the game itself puts on the road
                name = next((x[0] for x in VL if x[1] == rec), {0xcc720a93: 'Spyder', kits(pre)['gt23'][1]: '2023 GT'}.get(rec, '')); k = exchange(d, Sheet(G[s]), rec, FINISH[name or 'Spyder'] + ((HOOD_CARBON,) if (name or '').startswith('Alpil') else ()) + CABIN.get(name, ()), J); print(f'{name or "a preset of nobody"}: finishes in, {k} of them in new places')
            say['Spyder'] = dict(preset='%08X' % ids[0xcc720a93], parts=[], listed=ids[0xcc720a93] in shown); g = kits(pre)['gt23']; say['2023 GT'] = dict(preset='%08X' % ids[g[1]], parts=['%08X' % ids[x] for x in [hard_top(pre)[0]['part']] + [y['part'] for y in g[0]]], listed=ids[g[1]] in shown)
            codes = {k: x[0] for k, x in VP.items()}; codes.update(coupe=top_, soft=0x9fb1a796, **{'gt23_' + k: y['part'] for k, y in zip(('front', 'rear', 'skirts', 'wing'), g[0])}); words = rename(d, Sheet(G[s]), new, codes); print('wings with a surface of their own:', says(d, Sheet(G[s]), {f[0]: f[1] for f in Sheet(G[s]).schemas[PART][1]}, G[s], [c for k, c in codes.items() if k.endswith('_wing')])); words.update(PAGES)
            assert not {x[0] for x in ITEM.values()} & (set(ids) | set(ids.values()))
            json.dump(dict(brand='%08X' % BRAND, model='%08X' % MODEL, model2='%08X' % MODEL_2, item='%08X' % OWN_ITEM, names=words, items=[['%08X' % ITEM[k][0], '%08X' % ITEM[k][2], '%08X' % ids[c]] for k, c in codes.items() if k in ITEM], codes={'%08X' % ids[c]: NAMES[k] for k, c in codes.items()}, versions=say, parts={k: '%08X' % ids[x[0]] for k, x in VP.items()}), open(a.versions, 'w'), indent=1)
        if s == 'lights' and a.lamp_divisor: lamp_divisor(d, Sheet(G[s]), a.lamp_divisor)
        if s == 'vehicleinfo' and a.gauges:
            F = [x + f[1] for _, t, x in Sheet(G[s]).structs() for f in Sheet(G[s]).schemas[t][1] if f[0] == 0x13b8309f]; assert len(F) == 1 and any(U('<I', reg.d, x + f[1])[0] == joaat(a.gauges) for _, t, x in reg.structs() for f in reg.schemas[t][1] if f[0] == 0x13b8309f), 'no car of the game has that film'
            print('gauges: film %08x -> %08x (%s)' % (U('<I', d, F[0])[0], joaat(a.gauges), a.gauges)); struct.pack_into('<I', d, F[0], joaat(a.gauges))
        if s == 'vehicleinfo' and a.wear: wear(d, Sheet(G[s]), a.wear)
        if s == 'vehicleinfo' and a.rim_share: rim_share(d, Sheet(G[s]), Sheet(open(a.common, 'rb').read()), a.rim_share)
        if s == 'vehicleinfo' and a.lamps: distant_lamps(d, Sheet(G[s]), json.load(open(a.lamps))); donor == 'comet7' and blinkers(d, Sheet(G[s]))          # the blinker jobs are the Comet's own
        if s == 'vehicleinfo' and a.lean:
            room = lean(d, Sheet(bytes(d)), J if a.versions else json.load(open(a.lean)))
            if a.versions: hidden(d, Sheet(bytes(d)), versions(pre)[0], room)
            if a.shop: shop_finishes(d, Sheet(bytes(d)), SHOP, room, open(a.common, 'rb').read())
            a4, a8, _ = Sheet(bytes(d)).hashes()
        if s == 'vehicleinfo' and a.versions: own_name(d, Sheet(G[s])); own_item(d, Sheet(G[s]), 0x2c9fe006)
        if s == 'vehicleinfo' and a.own_name:
            z = Sheet(G[s]); A = {f[0]: f[1] for f in z.schemas[MAIN][1]}; x, = (x for _, t, x in z.structs() if t == MAIN); was = U('<I', d, x + A[0x73b59518])[0]; own_name(d, z, n_brand, n_model); own_item(d, z, was, n_item); print('its own: item %08x (was %08x), kit %08x, name texts %08x %08x' % (n_item, was, n_kit, n_brand, n_model))
            q = lambda t: '"' + t.replace('\\', '\\\\').replace('"', '\\"') + '"'; open(os.path.join(a.models or a.out, 'own_name.h'), 'w', encoding='utf8').write('/* written by make_addon.py --own-name: do not edit */\nenum { ITEM = 0x%08x, LIKE = 0x%08x, FROM = 0x%08x };\nstatic const Word WORDS[] = {{0x%08x, %s}, {0x%08x, %s}, {0x%08x, %s}};\n' % (n_item, n_like, was, n_brand, q(NAME['brand'][1]), n_model, q(NAME['model'][1]), n_item, q(NAME['item name'])))
        if s in ('vehicleinfo', 'lights', 'vehicleinfostr'):
            for o in a4:
                v = ids.get(U('<I', d, o)[0])
                if v is not None: struct.pack_into('<I', d, o, v); n += 1
        for o in a8:
            if d[o:o + 8] == don8: d[o:o + 8] = new8; n += 1
        z = Sheet(G[s])
        if s == 'vehicleinfo':
            t = [r for r in z.rows if r[0] == 0x10]; assert len(t) == 1; txt = bytes(d[t[0][2]:t[0][2] + t[0][1]]); w = txt.split(b'\0')[0]; assert w == donor.encode(), txt
            room = len(txt) if not txt.strip(b'\0')[len(w):] else len(w) + 1; used = {U('<Q', d, o)[0] >> 20 for o in z.refs() if z.loc(U('<Q', d, o)[0])[0] == z.rows.index(t[0])} - {0}
            if len(new) + 1 > room or any(u < len(new) for u in used): sys.exit(f'{new}: the name is too long, {min([room - 1] + [u for u in used])} characters at most with this donor')
            d[t[0][2]:t[0][2] + len(new) + 1] = new.encode() + b'\0'
        if s == 'handlinginfo':                    # a table by name code: 16 control bytes, then 16 entries of 32 bytes, per group
            t = next(r for r in z.rows if r[0] == 0x101); ng = t[1] // 528; hit = [(g, e) for g in range(ng) for e in range(16) if d[t[2] + 528 * g + e] < 0x80 and U('<I', d, t[2] + 528 * g + 16 + 32 * e)[0] == joaat(donor)]
            assert len(hit) == 1; g, e = hit[0]; c = t[2] + 528 * g + e; assert d[c] == joaat(donor) & 0x7f and g == (joaat(donor) >> 7) % ng
            if (new4 >> 7) % ng != g: sys.exit(f'{new}: pick another name, this one belongs in another group of the handling table')
            d[c] = new4 & 0x7f; struct.pack_into('<I', d, t[2] + 528 * g + 16 + 32 * e, new4); n += 1
        assert d.count(don8) == 0, s; done[s] = bytes(d); assert not any(U('<I', d, o)[0] in wraps for o in a4), 'a wrap still has the donor\'s ID'; have = {U('<I', d, o)[0] for o in a4}
        assert s != 'vehicleinfo' or own <= have and joaat(donor) not in have and not any(joaat(f'{donor}/{x}') in have for x in SHEETS), 'a link to the donor is left'; print(f'{s}: {n} name codes changed'); add('packs.rpf', META, '/' + s, 11, len(d), *((s + '.zmt', done[s]) if a.complete else (s + '.s21diff', diff(G[s], done[s]))))
    for s in LODS:
        old = G['model' + s]; virt = a.virt[LODS.index(s)]; check_virtual(old, virt, donor + s); f = [os.path.join(a.models, n + s + '.zft') for n in (new, donor)] if a.models else []; mine = open(next(x for x in f if os.path.exists(x)), 'rb').read() if f else old
        same, virt = virt == (a.model_virt or a.virt)[LODS.index(s)], (a.model_virt or a.virt)[LODS.index(s)]
        if len(mine) == len(old) and same: add('levels.rpf', arch, s, 3, virt, new + s + '.s21diff', diff(old, mine))
        else: check_virtual(mine, virt, new + s, old); add('levels.rpf', arch, s, 3, virt, new + s + '.zft', mine)
        r = G['rt' + s]; add(BVH, mm3(V + a.archive + '_bvh'), s, 17, len(r) % 65536, 'rt' + s + '.s21diff', diff(r, r), False)
    if a.roof_anim:
        assert old4 not in done['vehicleinfo'], 'the donor\'s roof animation is still named'; open(os.path.join(out, va + '.zcd'), 'wb').write(clip); grafts.append(dict(file='levels.rpf', archive='%016x' % arch, name='%016x' % mm3(va), ty=0x43, like='%016x' % mm3(vo), virt=len(clip), path=va + '.zcd', h32=joaat(va))); print(f'roof animation: {vo} -> {va}, {len(clip)} bytes')
    more = []
    if a.hard_top:
        for like, name in dict.fromkeys(hard_top(pre)[1] + [('comet7_bonnet_01', p[3]) for k in a.kit for x in kits(pre)[k][0] for p in x['pieces']] + [('banshee_roof_stock' if p[3].endswith('_body') else 'comet7_bonnet_01', p[3]) for x in (versions(pre)[0].values() if a.versions else ()) for p in x[4]]):          # a model that two parts use goes in once
            virt = json.load(open(os.path.join(a.models, name + '.sizes.json')))      # from r8_part.py
            for s, v in zip(LODS, virt):
                mine = open(os.path.join(a.models, name + s + '.zft'), 'rb').read(); check_virtual(mine, v, name + s); open(os.path.join(out, name + s + '.zft'), 'wb').write(mine); grafts.append(dict(file='levels.rpf', archive='%016x' % arch, name='%016x' % mm3(name + s), ty=3, like='%016x' % mm3(like + s), virt=v, path=name + s + '.zft', h32=joaat(name + s)))
                if s == '_hi': b = U('<Q', mine, 0x18)[0] - BASE; more.append((like, name, (U('<3f', mine, b + 0x30), U('<3f', mine, b + 0x40))))
        print('hard top:', [(m[1], [[round(x, 2) for x in e] for e in m[2]]) for m in more])
    if a.shop:          # their models lie where the template lies, which need not be the car's archive (that one is full); the list of models is the same for all add-on cars
        there = mm3(V + SHOP['archive'])
        for name in dict.fromkeys(q['model'] for x in SHOP['parts'] for q in x['pieces']):
            virt = json.load(open(os.path.join(a.models, name + '.sizes.json')))
            for s, v in zip(LODS, virt):
                mine = open(os.path.join(a.models, name + s + '.zft'), 'rb').read(); check_virtual(mine, v, name + s); open(os.path.join(out, name + s + '.zft'), 'wb').write(mine); grafts.append(dict(file='levels.rpf', archive='%016x' % there, name='%016x' % mm3(name + s), ty=3, like='%016x' % mm3(SHOP['template'] + s), virt=v, path=name + s + '.zft', h32=joaat(name + s)))
                if s == '_hi': b = U('<Q', mine, 0x18)[0] - BASE; more.append((SHOP['listed_like'], name, (U('<3f', mine, b + 0x30), U('<3f', mine, b + 0x40))))
        json.dump({x['name']: dict(part='%08x' % ids[int(x['part'], 16)], item=x['label'], like=x['like'], id=x['id'], words=x['words']) for x in SHOP['parts']}, open(os.path.join(a.models, 'shop_ids.json'), 'w'), indent=1); print('shop parts of our own:', ', '.join('%s %08x' % (x['name'], ids[int(x['part'], 16)]) for x in SHOP['parts']))
    w = lambda f, d: open(os.path.join(out, f), 'wb').write(d); W = G['walk']; q = W.find(don8); assert q >= 0
    w(new + '.s21reg', register_fragment([done['vehicleinfo'], done['lights']], reg, lit)); w(new + '.s21models', model_fragment(G['src'], G['dst'], donor, new, a.lamp_points, json.load(open(a.lamps)) if a.lamps else None, more)); w(new + '.s21walk', new8 + W[q + 8:q + 16]); w(new + '.s21handling', handling_own(G['handling'], T['base'], new, {k: v[0] for k, v in T['set'].items()}) if a.complete and (T := json.load(open(a.tune, encoding='utf8')) if a.tune else None) else (handling_own if a.complete else handling_fragment)(G['handling'], donor, new))
    json.dump(dict(name=new, grafts=grafts, register=new + '.s21reg', parts=[dict(kind=k, path=f'{new}.s21{k}') for k in ('models', 'walk', 'handling')]), open(os.path.join(out, 's21car.json'), 'w'), indent=1)
    print(f'{new}: {len(grafts)} files, code 0x{mm3(new):016X}, in {out}')
def check_virtual(d, v, what, donor=None):
    """a wrong section size would crash the game, so make sure every pointer fits it. donor: the game's file it was made from. A number that stands there unchanged and points past that file's end is no pointer"""
    w = struct.unpack_from('<%dQ' % (v // 8), donor) if donor and len(donor) > v else (); q = [x for i, x in enumerate(struct.unpack_from('<%dQ' % (min(v, len(d)) // 8), d)) if x >> 28 in (5, 6) and not (w and w[i] == x and x >> 28 == 6 and x - 0x60000000 >= len(donor) - v)]          # links are in the first section only; among the shapes a number can look like one by chance
    head = [U('<Q', d, o)[0] for o in range(0, 0x40, 8)]
    ok = 0 < v < len(d) and v % 16 == 0 and all(x - BASE < v for x in head if x >> 28 == 5) and max((x - 0x60000000 for x in q if 0x60000000 <= x < 0x60000000 + len(d)), default=0) < len(d) - v
    if not ok: sys.exit(f'{what}: {v} is not its virtual size')
    # act out the loader: it writes one entry of 8 bytes per block of the file into a list the file keeps room for
    n = lambda k: (k >= 65536) + (k % 65536 > 0); need = n(v), n(len(d) - v); a = U('<Q', d, 8)[0] - BASE; end = a + 16 + 8 * sum(need)
    if (d[a + 8], d[a + 9]) != need or end > v or any(d[a + 16:end]) or any(a < x - BASE < end for x in q if x >> 28 == 5): sys.exit(f'{what}: no room for the list of its {need[0]} + {need[1]} blocks, the game would crash')
if __name__ == '__main__': main()
