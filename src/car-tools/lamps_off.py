"""Takes lamps of the donor off a car that has nothing there to light.

A lamp the car wears hangs a real light on a joint, found by its name. Without a shape of ours it still shines: a red spot in the middle of the GT63's
tail, the Drafter's fog lights inside its bumper. The jobs and fixtures are in the sheet all cars share, so the joint gets another name instead: a
fixture names many joints a car doesn't have, the game passes over those. Name text, both numbers and the finding table are changed together.

  forget(z, ['taillight_m', ...])          on a model that was just read (Zft), before anything else is done with it
  forget(z, {'doorlight_lf': 'int_acc1'})  the joint becomes another lamp: here the ambient light of the game's own cars, which a fixture of the
                                           Schutzen's looks for (make_addon.py --wear). The new name can't be longer than the old one
  area(z, {'int_acc1': .0043}, near)       the lamp's area on the list of lamps: brightness = lumens / area. near: what it was in the near model
"""
import struct
from r8_joints import joaat, short, table, find
U = struct.unpack_from
def forget(z, names):
    d = bytearray(z.d); bone, lst = z.p(z.u64(z.skel + 0x28)), z.p(z.u64(z.skel + 0x38)); ix = {b['name']: b['i'] for b in z.bones}; at, size, T = table(z); full = [t for t in T if t[0] != 0xffffffff]; new = {}
    for a in names:
        i = ix[a]; b = names[a] if isinstance(names, dict) else 'x' + a[1:]; assert len(b) <= len(a) and b not in ix and find(T, joaat(a)) == i and U('<I', d, bone + 80 * i + 0x1c)[0] == joaat(a) == U('<I', d, lst + 64 * i + 60)[0] and U('<H', d, bone + 80 * i + 0x4a)[0] == short(a)
        p = z.p(z.u64(bone + 80 * i + 0x30)); assert z.cstr(p) == a and sum(z.p(z.u64(bone + 80 * k + 0x30)) == p for k in range(z.nb)) == 1; d[p:p + len(a)] = b.encode() + bytes(len(a) - len(b)); new[i] = (a, b)
        struct.pack_into('<I', d, bone + 80 * i + 0x1c, joaat(b)); struct.pack_into('<I', d, lst + 64 * i + 60, joaat(b)); struct.pack_into('<H', d, bone + 80 * i + 0x4a, short(b))
    old = {k for a, _ in new.values() for k in (joaat(a), short(a))}; keep = [t for t in full if t[0] not in old or t[1] not in new] + [(k, i) for i, (_, b) in new.items() for k in (joaat(b), short(b))]
    assert len(keep) == len({k for k, _ in keep}) == len(full), 'two joints with one number'; N = [(0xffffffff, 0)] * size
    for k, i in keep:          # every key as near to its place as there is room
        s = k & (size - 1)
        while N[s][0] != 0xffffffff: s = (s + 1) & (size - 1)
        N[s] = (k, i)
    struct.pack_into('<%dI' % (2 * size), d, at, *[x for t in N for x in t]); assert all(find(N, k) == i for k, i in keep) and all(find(N, joaat(a)) is None for a, _ in new.values()); z.d = bytes(d)
    for i, (_, b) in new.items(): z.bones[i]['name'] = b
    return z
def lamps(z):
    """the list of joints that can shine: (place of the numbers, place of the areas, how many). None in the far model. r8_joints.py has the same for the Comet's 21"""
    a = z.u64(z.skel + 0x50)
    if not a: return None
    a = z.p(a); n = z.u32(a + 0x88); assert z.u32(a + 0x68) == z.u32(a + 0x78) == 0xdb82b1cc and z.u32(a + 0x98) == 0xfae1878f and n == z.u32(a + 0xa8) and 0 < n < 100 and all(j < z.nb for j in U('<%dI' % n, z.d, a + 0xb8)), 'not the list of lamps'; return a + 0xb8, a + 0xb8 + 4 * n, n
def area(z, want, near=None):
    """-> what the areas were. The middle model's are those of two models together: changed by as much as the near one's"""
    L = lamps(z); was = {}
    if not L: return was
    d = bytearray(z.d); J = U('<%dI' % L[2], d, L[0]); ix = {b['name']: b['i'] for b in z.bones}
    for n, a in want.items(): k = L[1] + 4 * J.index(ix[n]); was[n] = U('<f', d, k)[0]; struct.pack_into('<f', d, k, a if near is None else was[n] * a / near[n])
    z.d = bytes(d); return was
def glow_picture(z, shader):
    """The glowing parts' light comes from a plain white picture on some cars (Drafter, e2a94fec5fcbceb5), on others (Schutzen, Cypher, Elegy) from the picture of the lamp itself, 1918f352de57c135, with an edge that goes
    from full to a fifth: then a shape can fade out. The spot all our lamps use (.624, .736) is white on both"""
    d = bytearray(z.d)
    for m in z.mats:
        if m['shader'] != shader: continue
        tex = z.p(z.u64(m['off'] + 0x10)); slot, = (v >> 2 & 0xff for k, v in m['params'] if k == 0x8e0d63ee and v & 3 == 0); r = z.p(z.u64(z.p(z.u64(tex + 8 * slot)) + 0x30)); assert m['tex'][0xc8e8c282][1] == 0x1918f352de57c135 and struct.unpack_from('<Q', d, r + 8)[0] in (0xe2a94fec5fcbceb5, 0x1918f352de57c135), 'another picture'
        struct.pack_into('<Q', d, r + 8, 0x1918f352de57c135)          # the picture's name stands there once for each place it is used, as on the Schutzen
    z.d = bytes(d); return z
def stand_in(z, seats, areas, near):
    """seats {joint on the list: (joint that takes its place there, area)}, areas {joint: area}: for joints that get a lamp the donor doesn't have. Areas for the near model near; the middle model's grow as they do on the donor's
    tail lamps. A joint that carries lamp shapes but no lamp can give up its place: shapes on joints that aren't on the list are drawn all the same (headlight casings)"""
    L = lamps(z)
    if not L: return 'no list'
    d = bytearray(z.d); J = list(U('<%dI' % L[2], d, L[0])); ix = {b['name']: b['i'] for b in z.bones}; N = lamps(near); nx = {b['name']: b['i'] for b in near.bones}; one = 'taillight_l'
    grow = U('<f', d, L[1] + 4 * J.index(ix[one]))[0] / U('<f', near.d, N[1] + 4 * list(U('<%dI' % N[2], near.d, N[0])).index(nx[one]))[0]; out = {}
    for a, (b, size) in seats.items(): k = J.index(ix[a]); assert ix[b] not in J; J[k] = ix[b]; struct.pack_into('<I', d, L[0] + 4 * k, ix[b]); areas = {**areas, b: size}
    for n, size in areas.items(): struct.pack_into('<f', d, L[1] + 4 * J.index(ix[n]), size * grow); out[n] = round(size * grow, 4)
    z.d = bytes(d); return out
