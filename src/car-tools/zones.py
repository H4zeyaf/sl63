"""Crash zones made to fit another car's panels. Used by mods/amg-gt63/src/gt63_build.py on the far model, right after it was read.

How the game bends a car (read from the Drafter's far model, all numbers agree to 0.02 mm, 28 December 2026):
- Only the body's own zones (first family, 72 corners) are pushed by a hit. Every other corner is tied to a place in the zone of the part it hangs on
  (list +0x70 of the crash table: for corner 72 + i four 16 bit numbers, zone and place in it) and goes where that place goes.
- A point of a shape goes with the corners of its zone (slot 33). A point outside its panel's zones can only be pressed to their edge or be stiff: next
  to points that bend it tears (build 07: the hood by 26 cm). So the corners are moved until the zones hold the panel.
- A corner's place is stored in: +0x40 (the list), a copy with 16 bytes a corner that all shapes share, +0xd0 (box of each zone, 32 bytes) and, for
  the mirrors, a second copy. Places inside zones have to be worked out again: ties (+0x70), joints (+0x20) and the points of the solid shapes
  (+0xa0 and +0xb0, the same points twice, the second time 4 cm further in).
"""
import collections, struct
import numpy as np
from crash_joints import table, families, weights, places
BIT = np.array([[k >> 2 & 1, k >> 1 & 1, k & 1] for k in range(8)])
def solve(q, N, Z, ids):
    """(zone, place in it, how far off) for each point: the best of the zones ids"""
    q = np.asarray(q, float); bz, bu, bo = np.zeros(len(q), int), np.zeros((len(q), 3)), np.full(len(q), np.inf); W = lambda u: np.prod(np.where(BIT[None], u[:, None], 1 - u[:, None]), 2)
    for i in ids:
        c = N[Z[int(i)]]; u = np.full((len(q), 3), .5)
        for _ in range(14):
            J = np.stack([(W(np.where(np.arange(3) == a, 1., u)) - W(np.where(np.arange(3) == a, 0., u))) @ c for a in range(3)], 2); d = np.linalg.solve(J + 1e-9 * np.eye(3), (q - W(u) @ c)[:, :, None])[:, :, 0]; u = np.clip(u + d, -1, 2)
        u = np.clip(u, 0, 1); off = np.linalg.norm(W(u) @ c - q, axis=1); k = off < bo - 1e-9; bz[k], bu[k], bo[k] = int(i), u[k], off[k]
    return bz, bu, bo
def corners(Z, ids): return sorted({int(c) for q in ids for c in Z[q]})
def lattice(z, ids):
    """{corner: (row, column, layer)} of a family of zones, from the neighbours each zone names (its numbers 9 to 14: before and after it on each of its three axes)"""
    _, _, ZA, _, nz = table(z); R = np.frombuffer(z.d, '<u2', 16 * nz, ZA).reshape(-1, 16).astype(int); at = {ids[0]: np.zeros(3, int)}; todo = [ids[0]]
    while todo:
        q = todo.pop()
        for k, n in enumerate(R[q, 8:14]):
            if n < nz and n in ids and int(n) not in at: v = np.zeros(3, int); v[k // 2] = 1 if k % 2 else -1; at[int(n)] = at[q] + v; todo.append(int(n))
    assert len(at) == len(ids); o = {}
    for q, v in at.items():
        for k in range(8): c = int(R[q, k]); w = tuple((v + BIT[k]).tolist()); assert o.setdefault(c, w) == w
    m = np.min(list(o.values()), 0); return {c: tuple((np.array(w) - m).tolist()) for c, w in o.items()}
def sheet(C, G, P, thin, along, across, pad=.012):
    """zones of a thin panel, one layer. C: the donor's corners, G: their (row, column, layer), P: points of our panel. The rows and columns keep their share of the panel, the layers lie on its two sides"""
    o = C.copy(); axes = {}
    for want in (across, along, thin):          # which way of the lattice runs which way in space. The layers come last, as what is left: on a sloping panel (SL63 hood) the rows follow the height better than the layers do
        axes[want] = max((g for g in range(3) if g not in axes.values()), key=lambda g: abs(np.corrcoef(G[:, g], C[:, want])[0, 1]) if np.ptp(G[:, g]) else -1)
    row, col, lay = G[:, axes[along]], G[:, axes[across]], G[:, axes[thin]]; share = lambda i, ax: (lambda m: (m - m[0]) / (m[-1] - m[0]))(np.array([C[i == k, ax].mean() for k in range(i.max() + 1)])); lo, hi = P.min(0) - pad, P.max(0) + pad
    up = np.sign(np.corrcoef(lay, C[:, thin])[0, 1]); w = lo[across], hi[across]; w = w if np.corrcoef(col, C[:, across])[0, 1] > 0 else w[::-1]; A = w[0] + share(col, across) * (w[1] - w[0]); half = np.abs(np.diff(A)).max() * .55; fwd = np.corrcoef(row, C[:, along])[0, 1] > 0; S = share(row, along)
    for c, a in enumerate(A):
        near = P[np.abs(P[:, across] - a) < half]; near = near if len(near) > 20 else P; r = near[:, along].min() - pad, near[:, along].max() + pad; r = r if fwd else r[::-1]; Y = r[0] + S * (r[1] - r[0]); step = np.abs(np.gradient(Y))
        for i, (y, t) in enumerate(zip(Y, step)):
            m = near[np.abs(near[:, along] - y) < t * .62 + .01]; m = m if len(m) > 5 else near
            for l, v in ((0, m[:, thin].min() - pad), (1, m[:, thin].max() + pad)): k = (row == i) & (col == c) & (lay == (l if up > 0 else 1 - l)); o[k, across], o[k, along], o[k, thin] = a, y, v
    return o
def block(C, G, P, pad=.012):
    """the zones as they are, scaled so that they hold the panel. They only grow"""
    a, b = C.min(0), C.max(0); lo, hi = np.minimum(a, P.min(0) - pad), np.maximum(b, P.max(0) + pad); return lo + (C - a) / (b - a) * (hi - lo)
def shifted(C, G, P, pad=.03):
    """one skewed zone: moved over the panel and scaled until it holds it"""
    P = P[::max(1, len(P) // 400)]; c = C.mean(0); m = (P.min(0) + P.max(0)) / 2; s = max(np.max((np.ptp(P, axis=0) + 2 * pad) / np.ptp(C, axis=0)), 1.); o = m + (C - c) * s
    for _ in range(20):
        if solve(P, o, np.arange(8)[None], [0])[2].max() < .001: break
        o = m + (o - m) * 1.08
    return o
def fitted(C, G, P, pad=.012):
    """the zone's box exactly round our panel, smaller too. For parts whose zone hangs on another's: a box too large sticks out of it"""
    a, b = C.min(0), C.max(0); lo, hi = P.min(0) - pad, P.max(0) + pad; return lo + (C - a) / (b - a) * (hi - lo)
def reshape(z, jobs, out=print, hold=()):
    """jobs: [(families that lie in the same place, function(corners, their places in the lattice) -> new corners, name, points of our panel)]. Changes z.d: all that follows sees a car that was always so"""
    d = bytearray(z.d); J, NA, ZA, nn, nz = table(z); h = z.p(z.u64(0xa0)); at = lambda o: z.p(z.u64(h + o)); N = np.frombuffer(z.d, '<f4', 3 * nn, NA).reshape(-1, 3).astype(float); Z = np.frombuffer(z.d, '<u2', 16 * nz, ZA).reshape(-1, 16)[:, :8].astype(int); fam = families(Z); M = N.copy(); touched = set(); W = places(z); taken = set(); jz = [struct.unpack_from('<h3H', z.d, J + 48 * i + 8) for i in range(z.nb)]
    S = np.frombuffer(z.d, '<u2', 4 * z.u16(h + 0xa8), at(0xa0)).reshape(-1, 4).astype(int); S = S[S[:, 0] < nz]
    apart = {tuple(f): N[corners(Z, f)] for f in fam}          # most parts have their zones twice; both sets must stay in one place (SL63 build 16 to 21 forgot the seats' second)
    for ids, _, name, *_ in jobs:
        twins = {f[0] for f, p in apart.items() if len(p) == len(corners(Z, fam[ids[0]])) and np.abs(p - N[corners(Z, fam[ids[0]])]).max() < 2e-4}; assert twins == {fam[i][0] for i in ids}, (name, 'has other zones in the same place', sorted(twins))
    for ids, how, name, P, *more in jobs:
        carry = bool(more and more[0]); taken |= {q for f in ids for q in fam[f]} if carry else set()          # carry: solid shape and joints move along with the zone (mirrors)
        P = P[::max(1, len(P) // 2500)]; first = corners(Z, fam[ids[0]]); L = lattice(z, fam[ids[0]]); new = how(N[first], np.array([L[c] for c in first])); mine = {q for f in ids for q in fam[f]}
        if not carry: P = np.concatenate([P] + [[weights(e[1:] / 65535) @ N[Z[e[0]]]] for e in S if e[0] in mine] + [W[i:i + 1] for i in range(z.nb) if jz[i][0] in mine])          # the zones hold the solid shape and the latches too
        spot = {c: i for i, c in enumerate(first)}; F_ = np.array([[spot[int(c)] for c in Z[q]] for q in fam[ids[0]]])
        for _ in range(25):          # the last points: the corners round them follow
            a, u, o = solve(P, new, F_, range(len(F_))); k = o > .0015
            if not k.any(): break
            w = np.prod(np.where(BIT[None], u[k][:, None], 1 - u[k][:, None]), 2); c = F_[a[k]]; miss = P[k] - np.einsum('ij,ijk->ik', w, new[c]); add = np.zeros_like(new)
            for x in range(3):
                up, dn = np.zeros(len(new)), np.zeros(len(new)); np.maximum.at(up, c.ravel(), (miss[:, x:x + 1] * (w > .15)).ravel()); np.minimum.at(dn, c.ravel(), (miss[:, x:x + 1] * (w > .15)).ravel()); add[:, x] = up + dn
            new = new + add * 1.05
        before = solve(P, N, Z, fam[ids[0]])[2]
        for f in ids:
            k = corners(Z, fam[f]); assert np.abs(N[k] - N[first]).max() < 1e-4, 'these families do not lie in the same place'; M[k] = new; touched |= set(fam[f])
        after = solve(P, M, Z, fam[ids[0]])[2]; box_ = lambda X, q: np.linalg.det(np.array([X[Z[q][4]] - X[Z[q][0]], X[Z[q][2]] - X[Z[q][0]], X[Z[q][1]] - X[Z[q][0]]])); way = np.sign(np.median([box_(N, q) for q in fam[ids[0]]])); assert min(way * box_(M, q) for q in fam[ids[0]]) > 0, (name, 'a zone is turned inside out')          # the Drafter has one that is, a little
        out(f'   zones of {name}: points outside by more than 5 mm {100 * (before > .005).mean():.0f} % -> {100 * (after > .005).mean():.1f} %, farthest {before.max() * 1000:.0f} -> {after.max() * 1000:.0f} mm')
    # Every corner must lie exactly where its tie says, as on the game's cars: in a crash the game works it out from there. Up to SL63 build 20 mirrors were 10 cm off and seats 38, and jumped at the first touch
    body = len(corners(Z, fam[0])); E = np.array([struct.unpack_from('<4H', z.d, at(0x70) + 8 * i) for i in range(nn - body)]).astype(int); up = lambda q: next((fam[E[c - body, 0]][0] for c in Z[q] if c >= body and E[c - body, 0] < nz), None)
    for parent, kids, name in hold:          # a zone others hang on grows until it holds them
        k = corners(Z, fam[parent]); P = np.concatenate([M[corners(Z, fam[q])] for q in kids]); C = M[k]; a, b = C.min(0), C.max(0); lo, hi = np.minimum(a, P.min(0)), np.maximum(b, P.max(0)); new = lo + (C - a) / (b - a) * (hi - lo); F_ = np.array([[k.index(int(c)) for c in Z[q]] for q in fam[parent]])
        for _ in range(40):
            _, _, o = solve(P, new, F_, range(len(F_)))
            if o.max() < .001: break
            m = new.mean(0); new = m + (new - m) * 1.03
        M[k] = new; touched |= set(fam[parent]); out(f'   zone of {name} holds what hangs on it: off by {1000 * o.max():.0f} mm at most')
    def depth(q): p = up(q); return 0 if p is None else 1 + depth(p)
    todo = sorted({fam[q][0] for q in touched} - {fam[0][0]}, key=depth); worst = 0.
    for f in todo:
        p = up(f)
        if p is None: continue
        k = [c for c in corners(Z, fam[f]) if c >= body]; za, u, o = solve(M[k], M, Z, fam[p]); worst = max(worst, o.max()); M[k] = np.stack([weights(np.round(w * 65535) / 65535) @ M[Z[q]] for q, w in zip(za, u)])
        o.max() > .02 and out(f'   zone {f}: corners up to {1000 * o.max():.0f} mm outside the zone they hang on, put onto its edge')
    vol = lambda X, q: np.linalg.det(np.array([X[Z[q][4]] - X[Z[q][0]], X[Z[q][2]] - X[Z[q][0]], X[Z[q][1]] - X[Z[q][0]]])); flat = [q for q in touched if vol(M, q) * np.sign(vol(N, q)) <= 1e-7 < abs(vol(N, q))]; assert not flat, ('zones flat or inside out after settling', flat)
    M = M.astype('<f4').astype(float); moved = np.abs(M - N).max(1) > 1e-7
    # the lists of places
    d[NA:NA + 12 * nn] = M.astype('<f4').tobytes(); F = np.nan_to_num(np.frombuffer(z.d[:z.virt // 4 * 4], '<f4'), nan=1e9, posinf=1e9, neginf=1e9); r = N[0].astype('f4'); hit = [int(k) * 4 for k in np.flatnonzero((F[:-2] == r[0]) & (F[1:-1] == r[1]) & (F[2:] == r[2])) if int(k) * 4 != NA]; row = [a for a in hit if a + 16 * nn < z.virt and np.array_equal(np.frombuffer(z.d, '<f4', 4 * nn, a).reshape(-1, 4)[:, :3], N.astype('<f4'))]; assert len(row) == 1, 'the shared copy of the corners'; T = np.frombuffer(z.d, '<f4', 4 * nn, row[0]).reshape(-1, 4).copy(); same = np.array_equal(T[:, 3], T[:, 0]); T[:, :3] = M; T[:, 3] = T[:, 0] if same else T[:, 3]; d[row[0]:row[0] + 16 * nn] = T.astype('<f4').tobytes()
    other = 0; known = {(NA, 12 * nn), (row[0], 16 * nn)}
    for i in np.flatnonzero(moved):
        r = N[i].astype('f4')
        for k in np.flatnonzero((F[:-2] == r[0]) & (F[1:-1] == r[1]) & (F[2:] == r[2])) * 4:
            if any(a <= k < a + n for a, n in known) or at(0xd0) <= k < at(0xd0) + 32 * nz: continue
            struct.pack_into('<3f', d, int(k), *M[i]); other += 1; same and z.f(int(k) + 12)[0] == r[0] and struct.pack_into('<f', d, int(k) + 12, M[i, 0])
    for q in touched: c = M[Z[q]]; lo, hi = c.min(0), c.max(0); struct.pack_into('<8f', d, at(0xd0) + 32 * q, *lo, lo[0], *hi, hi[0])
    # places inside zones: ties of corners, joints, points of the solid shapes. body: the first family never moves
    def again(where, n, stride, place, clamp, what):
        """place(i): where the thing is, or None for 'where it was'"""
        E = np.array([struct.unpack_from('<4H', z.d, where + stride * i) for i in range(n)]).astype(int); todo = collections.defaultdict(list)
        for i in range(n):
            if E[i, 0] < nz and E[i, 0] not in taken and (E[i, 0] in touched or place and place(i, E[i])[1]): todo[fam[E[i, 0]][0]].append(i)
        far = 0.
        for f, L in todo.items():
            q = np.array([place(i, E[i])[0] if place else weights(E[i, 1:] / 65535) @ N[Z[E[i, 0]]] for i in L]); a, u, o = solve(q, M, Z, fam[f]); far = max(far, o.max())
            for i, zone, w in zip(L, a, u): struct.pack_into('<4H', d, where + stride * i, zone, *np.round(w * 65535).astype(int))
        out(f'   {what}: {sum(map(len, todo.values()))} worked out again, farthest off {far * 1000:.0f} mm')
    body = len(corners(Z, fam[0])); again(at(0x70), nn - body, 8, lambda i, e: (M[body + i], moved[body + i]), 1, 'ties of corners')
    k = [i for i in range(z.nb) if 0 <= struct.unpack_from('<h', z.d, J + 48 * i + 8)[0] < nz]; again(J + 8, z.nb, 48, lambda i, e: (W[i], False), 1, 'joints')
    for o in (0xa0, 0xb0): again(at(o), z.u16(h + o + 8), 8, None, 1, 'points of solid shapes')
    out(f'   {int(moved.sum())} of {nn} corners moved, {other} more copies'); z.d = bytes(d)
