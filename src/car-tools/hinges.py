"""What hangs on a lid, and where the lid is solid. For cars whose lids differ from the donor's. Used by mods/amg-gt63/src/gt63_build.py.

rehang(z, 'boot', 'plate_r'): the lid's children from this one on hang on the body from now on (the Drafter's number plate, plate lamps, reversing
lamps and middle tail lamp ride on its boot lid; the GT63 has them on the body). To be called on a model that was just read, all three of them:
all that follows sees a car that was always so. Changed together, or the lists contradict each other:
  - skeleton: parent list (+0x40); each joint's record (80 bytes: +0x44 next one on the same parent, +0x46 parent, +0x4e where its family ends, the
    joints stand family by family, so only the LAST children of a lid can leave); place on the parent (record +0x10 and list +0x38);
  - breakable parts (header +0x20, from +0x10 on: 112 bytes each; +0 joint, +4 first child, +6 parent, +8 how many children, +10 and +12 its solid
    bodies from, to). Children stand in one row too: the rear plate is the Drafter's part 40, right after the body's own 1 to 39;
  - crash table of the far model: flags without 2 ('on a part that moves'), parent, part 0, a zone of the body.

solid(z, d, delta, names): the game's collision shapes are the donor's, each stored about its joint. Moving a lid's hinge takes the shape along: the
GT63's boot had nothing solid over it (the shape was 83 cm further forward), so one could take a hat out of the closed boot (28 December 2026).
This puts the shape back to where it was on the donor; it still swings about the new hinge. In the shape's header: +0x20 largest, +0x30 smallest,
+0x40 middle, +0x50 centre of mass, +0xa0 what the points (+0xb0, three 16 bit numbers, times +0x90) are counted from.
"""
import struct
import numpy as np
from crash_joints import table, families, solve, places
GROUP, BODY = 112, 80
def opens(d, virt, joint, degrees):
    """how far a lid or door opens. The skeleton has a list of turning limits (drawable +0x90 -> +0x28 how many, +0x30 the list, 48 bytes each: smallest x y z, largest x y z in radians, +32 the joint's name code): Coquette's
    boot 60 degrees, Drafter's 72, Vectre's 95. degrees: as it turns, a boot is negative, a hood positive. In all three models. -> what it was"""
    from make_addon import joaat
    p = lambda v: v - 0x50000000; q = lambda o: struct.unpack_from('<Q', d, o)[0]; a = p(q(p(q(0x18)) + 0x90)); n = struct.unpack_from('<H', d, a + 0x28)[0]; at, = (p(q(a + 0x30)) + 48 * i for i in range(n) if struct.unpack_from('<I', d, p(q(a + 0x30)) + 48 * i + 32)[0] == joaat(joint)); o = at + (0 if degrees < 0 else 16)
    was = np.degrees(struct.unpack_from('<f', d, o)[0]); assert was * degrees > 0; struct.pack_into('<f', d, o, np.radians(degrees)); return float(was)
def groups(z):
    """(place of the list of breakable parts, how many)"""
    g = z.p(z.u64(0x20)) + 0x10; n, bodies = z.u16(0x34), z.u16(0x36); last = 0
    for k in range(n): a, b = z.u16(g + GROUP * k + 10), z.u16(g + GROUP * k + 12); assert a == last and b > a and z.u16(g + GROUP * k) < z.nb, 'not the list of parts'; last = b
    assert last == bodies; return g, n
def rehang(z, lid, first):
    d = bytearray(z.d); ix = {b['name']: b['i'] for b in z.bones}; L, a = ix[lid], ix[first]; rec, par, loc = (z.p(z.u64(z.skel + o)) for o in (0x28, 0x40, 0x38)); R = lambda i, o: struct.unpack_from('<H', d, rec + 80 * i + o)[0]; put = lambda i, o, v: struct.pack_into('<H', d, rec + 80 * i + o, v)
    end = R(L, 0x4e); assert z.bones[L]['parent'] == 0 and L < a < end and R(a, 0x46) == L; kids = [i for i in range(L + 1, end) if z.bones[i]['parent'] == L]; go = [i for i in kids if i >= a]; stay = [i for i in kids if i < a]; W = places(z)
    turn = np.frombuffer(z.d, '<f4', 16, z.p(z.u64(z.skel + 0x30)) + 64 * L).reshape(4, 4)[:3, :3]; assert np.abs(turn - np.eye(3)).max() < 1e-5, 'the lid is turned: the children would need a new turn'
    for i in kids: assert R(i, 0x44) == (kids[kids.index(i) + 1] if i != kids[-1] else 0xffff)
    put(go[-1], 0x44, R(L, 0x44)); put(L, 0x44, a); put(L, 0x4e, a)
    if stay: put(stay[-1], 0x44, 0xffff)
    for i in go:
        put(i, 0x46, 0); struct.pack_into('<H', d, par + 2 * i, 0); z.bones[i]['parent'] = 0
        for o in (rec + 80 * i + 0x10, loc + 64 * i + 48): struct.pack_into('<3f', d, o, *W[i])
        z.bones[i]['t'] = tuple(W[i])
    # breakable parts
    g, n = groups(z); G = lambda k, o: struct.unpack_from('<H', d, g + GROUP * k + o)[0]; S = lambda k, o, v: struct.pack_into('<H', d, g + GROUP * k + o, v); moved = [k for k in range(n) if a <= G(k, 0) < end]; k0 = next(k for k in range(n) if G(k, 0) == L)
    if moved:
        assert all(G(k, 6) == k0 for k in moved) and moved == list(range(G(k0, 4), G(k0, 4) + G(k0, 8))) and moved[0] == G(0, 4) + G(0, 8), 'the parts would have to change places'
        for k in moved: S(k, 6, 0)
        S(0, 8, G(0, 8) + len(moved)); S(k0, 4, 0xffff); S(k0, 8, 0)
    # crash table
    z.d = bytes(d); t = table(z)
    if t:
        J, N, Z, nn, nz = t; N = np.frombuffer(z.d, '<f4', 3 * nn, N).reshape(-1, 3).astype(float); Z = np.frombuffer(z.d, '<u2', 16 * nz, Z).reshape(-1, 16)[:, :8].astype(int); body = families(Z)[0]
        for i in range(a, end):
            flags, parent, part, own, zone = struct.unpack_from('<Hhhhh', d, J + 48 * i)
            if zone < 0 and parent >= a: continue          # no place of its own in the crash table: it goes with its parent (the Zion's strut shapes)
            assert own == -1 and zone >= 0; (u, off), q = min(((solve(N[Z[q]], W[i]), q) for q in body), key=lambda x: x[0][1])
            struct.pack_into('<Hhhhh3H', d, J + 48 * i, flags & ~2, parent if parent >= a else 0, 0, own, q, *np.round(u * 65535).astype(int))
        z.d = bytes(d)
    return [z.bones[i]['name'] for i in range(a, end)]
def solid(z, d, delta, names, out=print):
    ix = {b['name']: b['i'] for b in z.bones}; g, n = groups(z); bodies = z.p(z.u64(0x28)); use = {}
    for k in range(z.u16(0x36)): use[z.u64(bodies + BODY * k + 0x30)] = use.get(z.u64(bodies + BODY * k + 0x30), 0) + 1
    for k in range(n):
        j = z.u16(g + GROUP * k)
        if z.bones[j]['name'] not in names or np.abs(delta[j]).max() < 1e-6: continue
        for b in range(z.u16(g + GROUP * k + 10), z.u16(g + GROUP * k + 12)):
            q = z.u64(bodies + BODY * b + 0x30); assert use[q] == 1; o = z.p(q); mx, mn, step, at = (np.array(z.f(o + x, 3)) for x in (0x20, 0x30, 0x90, 0xa0)); v = np.frombuffer(z.d, '<i2', 3 * z.u32(o + 0xd0), z.p(z.u64(o + 0xb0))).reshape(-1, 3) * step + at
            assert np.abs(v.min(0) - mn).max() < .06 and np.abs(v.max(0) - mx).max() < .06, 'not a shape of points'
            for x in (0x20, 0x30, 0x40, 0x50, 0xa0): struct.pack_into('<3f', d, o + x, *(np.array(z.f(o + x, 3)) - delta[j]))
            W = places(z)[j]; out(f'   solid shape of {z.bones[j]["name"]} back where the donor has it: y {mn[1] + W[1]:.2f} to {mx[1] + W[1]:.2f}, z {mn[2] + W[2]:.2f} to {mx[2] + W[2]:.2f}')
STRENGTH = 86          # half float in a part's record (+0x66 of the game's own numbering)
def tough(z, d, parts, out=print):
    """how hard a hit must be before a part comes loose. The game (14268a0cf) compares the hit with the number in the part's record: as hard or harder, the part breaks off; below 0 it never does.
    Most cars have 100 on everything, the Vectre was tuned by hand: bumpers and front wings 5000, mirrors 300, arch liners -1. parts: {name: number}. In all three models"""
    g, n = groups(z); left = set(parts)
    for k in range(n):
        name = z.bones[z.u16(g + GROUP * k)]['name']
        if name in parts: a = g + GROUP * k + STRENGTH; was = float(np.frombuffer(d, '<f2', 1, a)[0]); assert was in (100., -1., 300., 5000.), (name, was); struct.pack_into('<e', d, a, parts[name]); left.discard(name); out(f'   {name}: comes loose at {parts[name]:g}, was {was:g}' if parts[name] >= 0 else f'   {name}: never comes loose, was {was:g}')
    assert not left, ('no such part', left)
def wheels(z, d, sizes, out=print):
    """radius and width of the wheels, {'wheel_lf': (radius, width)} in metres. The game takes both from the wheel's solid shape in the car's model (docs/4-files-models-textures, vicerpf FORMAT.md, "How the game sizes a wheel"), stretches rim and
    tyre to it and adds the mod shop's wheel size steps on top. A cylinder along x; what follows from the two numbers is worked out as the game's own files have it: inertia, volume. The wheel's mass stays"""
    g, n = groups(z); bodies = z.p(z.u64(0x28)); left = set(sizes)
    for k in range(n):
        name = z.bones[z.u16(g + GROUP * k)]['name']
        if name not in sizes: continue
        b = bodies + BODY * z.u16(g + GROUP * k + 10); o = z.p(z.u64(b + 0x30)); f = lambda x: z.f(o + x, 1)[0]; kind = lambda r, w: ((3 * r * r + w * w) / 12, r * r / 2, np.pi * r * r * w); r0, w0 = f(0x28), 2 * f(0x20); I = kind(r0, w0); mass = z.f(b + 0x2c, 1)[0]
        assert abs(f(0x14) - r0) < 1e-5 and np.allclose([f(0x60), f(0x64), f(0x6c)], I, rtol=1e-3) and np.allclose(z.f(b + 0x20, 3), np.array([I[0], I[1], I[0]]) * mass, rtol=1e-3), (name, 'not a wheel')
        r, w = sizes[name]; I = kind(r, w); h = w / 2; put = lambda x, *v: struct.pack_into('<%df' % len(v), d, x, *v); put(o + 0x14, r); put(o + 0x20, h, r, r, h); put(o + 0x30, -h, -r, -r); put(o + 0x60, I[0], I[1], I[0], I[2]); put(b + 0x20, I[0] * mass, I[1] * mass, I[0] * mass); left.discard(name)
        out(f'   {name}: tyre {r0 * 200:.1f} cm high and {w0 * 100:.1f} wide -> {r * 200:.1f} and {w * 100:.1f}')
    assert not left, ('no such wheel', left)
