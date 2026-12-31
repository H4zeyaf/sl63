"""The places of a car's joints in its crash data. Used by r8_build.py after it has moved joints.

A .zft car holds the place of a joint three times: in the skeleton, in the list of loose bodies (header +0x28: 80 bytes a body, their
places in a list of 64-byte matrices), and in the far model's crash table (header +0xa0, its list at +0x20: 48 bytes a joint). In all of
the game's cars the three agree. After a crash the game places a joint from the last two, so a joint moved only in the skeleton jumps back:
the R8's engine lid by 42 cm.

Crash table: +0x20 joints (flags, parent, the parent's part, its own part, dent zone, three coordinates in the zone; place, turn),
+0x40 corner points of the dent zones, +0x60 the zones (16 numbers, the first 8 are the corners).

From the game's program (52a6d60, 47f2e90, 24 December 2026): new place = the stored place + how far the zone was pushed there. Flag 0x200
means 'does not bend'. For a lamp whose joint has it, the game looks for the first parent without it, then takes the zone of the joint before.
"""
import struct
import numpy as np
def families(Z):
    """zones that share corner points belong to one part: for every zone, all zones of its part"""
    up = list(range(len(Z))); own = {}
    def top(a):
        while up[a] != a: a = up[a]
        return a
    for q, corners in enumerate(Z):
        for c in corners:
            if c in own: up[top(q)] = top(own[c])
            else: own[c] = q
    return [[j for j in range(len(Z)) if top(j) == top(q)] for q in range(len(Z))]
def table(z):
    """places in the file of the crash table's joints, corner points and zones. Only the far model has it"""
    h = z.p(z.u64(0xa0)) if 0x50000000 <= z.u64(0xa0) < 0x50000000 + z.virt else None
    return None if h is None or z.u32(h + 0x28) & 0xffff != z.nb else [z.p(z.u64(h + o)) for o in (0x20, 0x40, 0x60)] + [z.u16(h + 0x48), z.u16(h + 0x68)]
def weights(u):
    """how much each of the 8 corners counts: the last coordinate changes fastest"""
    u = np.asarray(u, float); f = lambda a, b: a if b else 1 - a; return np.array([f(u[2], k & 1) * f(u[1], k >> 1 & 1) * f(u[0], k >> 2 & 1) for k in range(8)])
def solve(c, p):
    """the three coordinates of place p in the zone with corners c, and how far off the nearest place inside is"""
    u = np.full(3, .5)
    for _ in range(40):
        r = weights(u) @ c - p; J = np.array([(weights(np.where(np.arange(3) == i, u + 1e-4, u)) - weights(np.where(np.arange(3) == i, u - 1e-4, u))) @ c / 2e-4 for i in range(3)]).T
        u = u - np.linalg.lstsq(J, r, rcond=None)[0]; u = np.clip(u, -1, 2)
        if np.abs(r).max() < 1e-7: break
    q = np.clip(u, 0, 1); return q, float(np.linalg.norm(weights(q) @ c - p))
def bodies(z):
    """(place of the list of matrices, number of bodies)"""
    e = z.p(z.u64(0x28)); n = 0
    while z.u32(e + 80 * n + 0x38) == 0x3e and z.u32(e + 80 * n + 0x40) == 0x07f33e40: n += 1
    chassis = struct.pack('<16f', 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0); return e, n, chassis
def places(z, d=None):
    d = z.d if d is None else d; inv = np.array([np.frombuffer(d, '<f4', 16, z.p(z.u64(z.skel + 0x30)) + 64 * i).reshape(4, 4) for i in range(z.nb)]).astype(float); return np.array([-m[3, :3] @ np.linalg.inv(m[:3, :3]) for m in inv])
def matrices(z, n, W):
    """the list of n matrices whose places are joints' places: found by the bodies of lid, hood and bumpers"""
    ix = {b['name']: b['i'] for b in z.bones}; F = np.frombuffer(z.d[:z.virt // 4 * 4], '<f4'); near = lambda o, k: np.abs(np.array(z.f(o, 3)) - W[ix[k]]).max() < .002; w = W[ix['bonnet']]
    with np.errstate(invalid='ignore'): hit = np.flatnonzero((np.abs(F[:-2] - w[0]) < .002) & (np.abs(F[1:-1] - w[1]) < .002) & (np.abs(F[2:] - w[2]) < .002)) * 4
    at = [int(o) for o in hit if o + 64 * 3 < z.virt and near(o + 64, 'boot') and near(o + 128, 'bumper_f') and near(o + 192, 'bumper_r')]; assert len(at) == 1, at; o = at[0] - 48 - 5 * 64          # five bodies before the hood's on the Comet and the Drafter
    if z.f(o, 16)[:3] != (1., 0., 0.): o = next(o for o in (at[0] - 48 - k * 64 for k in range(1, 9)) if z.f(o, 16)[:3] == (1., 0., 0.) and max(map(abs, z.f(o + 48, 3))) < 1e-6)          # three on the Zion: back to the body's own
    return o
LIKE = {}          # {joint: another one whose zone it takes}. The front indicators needed it until they got a joint in the headlight's housing (r8_joints.py)
WHEELS = ('caliper', 'camber', 'spacer', 'hub', 'sus_', 'brakedisc', 'wheel')
def follow(z, d, delta, out=print):
    """bodies and crash table follow the joints that were moved (delta: one row a joint). z: the game's file, d: the new one"""
    W = places(z); names = [b['name'] for b in z.bones]; e, n, _ = bodies(z); m = matrices(z, n, W); moved = []
    for k in range(n):
        p = np.array(z.f(m + 64 * k + 48, 3)); near = np.flatnonzero(np.abs(W - p).max(1) < .002)
        if not len(near) or np.abs(p).max() < 1e-6: continue                        # the body itself, or a place of its own
        if any(names[i].startswith(WHEELS) for i in near): continue                 # wheels are held by the suspension
        v = delta[near[0]]                                                          # several joints in one place: the body is the first one's, the others hang on it
        if np.abs(v).max() > 1e-6: struct.pack_into('<3f', d, m + 64 * k + 48, *(p + v)); moved.append(names[near[0]])
    t = table(z); far, other = [], []
    if t:
        J, N, Z, nn, nz = t; N = np.frombuffer(z.d, '<f4', 3 * nn, N).reshape(-1, 3).astype(float); Z = np.frombuffer(z.d, '<u2', 16 * nz, Z).reshape(-1, 16)[:, :8].astype(int); fam = families(Z); k = 0; inuse = {struct.unpack_from('<h', z.d, J + 48 * i + 8)[0] for i in range(z.nb)} - {-1}
        for i in range(z.nb):
            if np.abs(delta[i]).max() < 1e-6: continue
            o = J + 48 * i; assert np.abs(np.array(z.f(o + 16, 3)) - W[i]).max() < .002; p = W[i] + delta[i]; struct.pack_into('<3f', d, o + 16, *p); k += 1; zone = struct.unpack_from('<h', z.d, o + 8)[0]
            if zone < 0: continue
            if names[i] in LIKE: q = struct.unpack_from('<h', z.d, J + 48 * names.index(LIKE[names[i]]) + 8)[0]; u, off = solve(N[Z[q]], p); other.append('%s breaks with %s, zone %d' % (names[i], LIKE[names[i]], q))
            else: (u, off), q = min(((solve(N[Z[q]], p), q) for q in fam[zone]), key=lambda x: x[0][1])
            if off > .1 and names[i] not in LIKE:          # now on another part of the car (the blinkers in the mirrors): the smallest of the zones the game's joints use that has the place inside. Never -1: the game reads that zone of a lamp unasked, and crashes
                near = [(solve(N[Z[q]], p), q) for q in sorted(inuse)]; (u, off), q = min((x for x in near if x[0][1] < .002), key=lambda x: np.prod(np.ptp(N[Z[x[1]]], axis=0))); other.append('%s in zone %d' % (names[i], q))
            struct.pack_into('<h3H', d, o + 8, q, *np.round(u * 65535).astype(int)); far += [(off, names[i])] if off > .002 else []
        out(f'   crash table: {k} joints follow; just outside their part\'s zones: ' + (', '.join('%s %.0f mm' % (n, o * 1000) for o, n in sorted(far)[::-1]) or 'none') + '; moved to another part: ' + (', '.join(other) or 'none'))
        J = table(z)[0]; f = lambda b, i: struct.unpack_from('<5h', b, J + 48 * i); bad = [names[i] for i in range(z.nb) if f(z.d, i)[:4] != f(d, i)[:4] or (f(z.d, i)[4] < 0) != (f(d, i)[4] < 0) or f(d, i)[4] >= nz]; assert not bad, ('these joints changed their kind, the game may crash', bad)
    out(f'   bodies that follow: {", ".join(dict.fromkeys(moved))}'); return moved
def same_kind(z, y):
    """no joint may lose its zone or change its flags against the game's file: [names]"""
    t = table(z)[0]; f = lambda q, i: struct.unpack_from('<5h', q.d, t + 48 * i); nz = table(z)[4]; return [b['name'] for i, b in enumerate(z.bones) if f(z, i)[:4] != f(y, i)[:4] or (f(z, i)[4] < 0) != (f(y, i)[4] < 0) or f(y, i)[4] >= nz]
def stiff(z):
    """which joints move in a crash as one piece (flag 0x200). z: the far model. On the Comet every point of these is stored as rigid and every point of the others bends (143 and 56 joints, no exception).
    A point that bends on a stiff joint goes twice as far as it should: once with the joint, once by itself"""
    t = table(z)[0]; return np.array([struct.unpack_from('<H', z.d, t + 48 * i)[0] & 0x200 > 0 for i in range(z.nb)])
def check(z):
    """largest gap between skeleton and crash data: (bodies without wheels, crash table's places, places worked out from the zones)"""
    W = places(z); names = [b['name'] for b in z.bones]; t = table(z); a = b = c = 0.; who = ['', '']
    if t:
        J, N, Z, nn, nz = t
        for i in range(z.nb):
            o = J + 48 * i; g = np.abs(np.array(z.f(o + 16, 3)) - W[i]).max(); b, who[0] = max((b, who[0]), (g, names[i])); q = struct.unpack_from('<h3H', z.d, o + 8)
            if q[0] >= 0: corners = np.array([z.f(N + 12 * j, 3) for j in struct.unpack_from('<8H', z.d, Z + 32 * q[0])]); g = np.linalg.norm(weights(np.array(q[1:]) / 65535) @ corners - W[i]); c, who[1] = max((c, who[1]), (g, names[i]))
    return b, c, who
