"""The Comet's joints and lamps made fit for the R8's.

How the game lights a lamp (read in its program, 25 December 2026):
1. The car wears one part for each job ("Daytime", "Left Indicator", "Braking" ...) that names lamps, and "fixture" parts that say which joint a lamp hangs on and which light it gets. Both are in the sheet all
   cars share. Only a lamp named in a fixture the car wears gets a light. The Comet's fixture for brake lights has brakelight_l, _r, _m1, _m2, _m3, but not _m, which has a slot of its own that the Comet leaves empty.
2. The joint is found by its name, in a table of the skeleton (+0x20, 1024 places, by checksum or by a 16 bit number that comes from the name too).
3. Only joints on a list in the near and the middle model (skeleton +0x50) can shine. With each comes the area of its shapes: brightness = lumens / (area x a strength from the car's own sheet "lights").

So here:
- The front indicators: in the R8 the whole light strip is daytime light and indicator. Their names lead to the joint of the daytime light. The Comet's own joints for them stay on the bumper, without a shape.
  Who has a joint (500dc40): the jobs that are on, in the order of one ranking for all cars (shared sheet, 48 names: hazard, left, right ... brakes ... parking, high beam ... day, night); the first that names a JOINT has it,
  the others leave it out, also when the first one keeps it dark (mode 0). Two NAMES of one joint are two lamps to it: both burn, and the last one written, the lowest in the ranking, gives the shape its colour (4fb4e00).
  So the job for the blinkers has to name the daytime light too: `blinkers` in make_addon.py.
- The third brake light: the lamp in the Comet's boot, which the R8 doesn't use, becomes brakelight_m1.
"""
import struct
ALIAS = (('indicator_lf', 'drlight_lf'), ('indicator_rf', 'drlight_rf'))          # (a lamp's name, the joint it leads to)
RENAME = (('bootlight_ls', 'brakelight_m1'), ('bootlight_ls_glass', 'brake_m1_gls')); U = struct.unpack_from          # the longer text takes the place of the longer one
AREA = {'drlight_lf': .0750, 'drlight_rf': .0750, 'brakelight_m1': .00066, 'indicator_lm': .0061364, 'indicator_rm': .0061364, 'indicator_lr': .0081767, 'indicator_rr': .0091102}          # square metres in the near model. In lumens a cm2: the strip 2.1 as daytime light and 3.6 as indicator (155 and 30 x 9 lumens, strength .1; with
#          the Comet's area it was 11.3, on a strip 2.3 times as big as the Comet's), the middle brake light 2.3 like the other two (15 lumens, 133 cm2 x .05), the strips in the mirrors 7.3 (it was 24.5, on 3.3 times the Comet's 7.8 cm2). The blinkers' job has strength 9 here and 11 on the Comet: the mirrors' and the rear ones' areas are smaller by as much, they look as before
NEAR = {'drlight_lf': 0.01368752, 'drlight_rf': 0.01368752, 'brakelight_m1': 0.00184796, 'indicator_lm': 0.00224497, 'indicator_rm': 0.00224497, 'indicator_lr': 0.0099938, 'indicator_rr': 0.01113463}          # the same in the Comet
def joaat(s):
    h = 0
    for c in s.lower().encode(): h = (h + c) & 0xffffffff; h = (h + (h << 10)) & 0xffffffff; h ^= h >> 6
    h = (h + (h << 3)) & 0xffffffff; h ^= h >> 11; return (h + (h << 15)) & 0xffffffff
def short(s):
    h = 0
    for c in s.upper().encode():
        h = ((h << 4) + c) & 0xffffffff; t = h & 0xf0000000; h ^= t >> 24 if t else 0; h &= ~t & 0xffffffff
    return h % 0xfe8f + 0x170
def table(z, d=None):
    """place of the table that finds joints, its size, its entries"""
    d = z.d if d is None else d; at = z.p(z.u64(z.skel + 0x20)); n = z.u32(z.skel + 0x18); return at, n, [U('<II', d, at + 8 * i) for i in range(n)]
def find(T, key):
    i = key & (len(T) - 1)
    while T[i][0] != 0xffffffff:
        if T[i][0] == key: return T[i][1]
        i = (i + 1) & (len(T) - 1)
def lamps(z):
    """the list of joints that can shine: (place of the numbers, place of the areas, how many). None in the far model"""
    a = z.u64(z.skel + 0x50)
    if not a: return None
    a = z.p(a); n = z.u32(a + 0x88); assert z.u32(a + 0x68) == z.u32(a + 0x78) == 0xdb82b1cc and z.u32(a + 0x98) == 0xfae1878f and n == z.u32(a + 0xa8) == 21, 'not the list of lamps'; return a + 0xb8, a + 0xb8 + 4 * n, n
def rejoint(z):
    """new names in a model that was just read. All that follows sees a car whose joints were always named so"""
    d = bytearray(z.d); bone, lst = z.p(z.u64(z.skel + 0x28)), z.p(z.u64(z.skel + 0x38)); ix = {b['name']: b['i'] for b in z.bones}; at, size, T = table(z); full = [t for t in T if t[0] != 0xffffffff]; assert all(find(T, joaat(n)) == i and U('<I', d, bone + 80 * i + 0x1c)[0] == joaat(n) == U('<I', d, lst + 64 * i + 60)[0] for n, i in ix.items())
    text = {i: z.p(z.u64(bone + 80 * i + 0x30)) for i in range(z.nb)}; new = {}; place = sorted((text[ix[a]] for a, _ in RENAME), key=lambda p: len(z.cstr(p))); room = {p: len(z.cstr(p)) for p in place}; assert not any(p <= q < p + room[p] + 1 for p in place for q in text.values() if q not in place)
    for (a, b), p in zip(sorted(RENAME, key=lambda x: len(x[1])), place):          # the texts change places when the longer name is the shorter one's
        i = ix[a]; assert b not in ix and len(b) <= room[p] and z.u16(bone + 80 * i + 0x4a) == short(a); d[p:p + room[p] + 1] = b.encode() + bytes(room[p] + 1 - len(b)); struct.pack_into('<Q', d, bone + 80 * i + 0x30, 0x50000000 + p); new[i] = b
    for i, n in new.items(): struct.pack_into('<I', d, bone + 80 * i + 0x1c, joaat(n)); struct.pack_into('<I', d, lst + 64 * i + 60, joaat(n)); struct.pack_into('<H', d, bone + 80 * i + 0x4a, short(n))
    # the table once more, every key as near to its place as there is room
    old = {k for i in new for k in (joaat(z.bones[i]['name']), short(z.bones[i]['name']))}; to = {k: ix[b] for a, b in ALIAS for k in (joaat(a), short(a))}; keep = [(k, to.get(k, i)) for k, i in full if k not in old] + [t for i, n in new.items() for t in ((joaat(n), i), (short(n), i))]; have = {k for k, _ in keep}
    ids = {i: U('<H', d, bone + 80 * i + 0x4a)[0] for i in range(1, z.nb)}; keep += [(k, i) for i, k in ids.items() if k not in have]          # the glass of the boot lamp and that of the right reversing lamp have the same number, and the table held it once
    assert len(keep) == len({k for k, _ in keep}) and len(keep) - len(full) in (0, 1); struct.pack_into('<I', d, z.skel + 0x1c, len(keep)); N = [(0xffffffff, 0)] * size
    for k, i in keep:
        s = k & (size - 1)
        while N[s][0] != 0xffffffff: s = (s + 1) & (size - 1)
        N[s] = (k, i)
    struct.pack_into('<%dI' % (2 * size), d, at, *[x for t in N for x in t]); assert all(find(N, k) == i for k, i in keep); L = lamps(z); names = {**{n: i for n, i in ix.items()}, **{n: i for i, n in new.items()}}
    if L:          # the middle model's areas are those of two models together: changed by as much as the near one's
        J = U('<%dI' % L[2], d, L[0]); assert len(set(J)) == L[2]
        for n, a in AREA.items(): k = J.index(names[n]); was = U('<f', d, L[1] + 4 * k)[0]; struct.pack_into('<f', d, L[1] + 4 * k, was * a / NEAR[n])
    z.d = bytes(d); was = [b['name'] for b in z.bones]
    for i, n in new.items(): z.bones[i]['name'] = n; assert z.cstr(z.p(z.u64(bone + 80 * i + 0x30))) == n
    return {was[i]: n for i, n in new.items()}
