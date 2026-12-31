"""Does everything on a lid, door or mirror go along when it opens?

  python -I src/car-tools/lid_check.py <donor far.zft> <virt> <donor hi.zft> <virt> <car hi or mid.zft> <virt> [picture.png]

A point with a crash zone (slot 33) goes where the zone's eight corners go, and nowhere else; a rigid one follows its joint. Which joint carries a
zone is read from the donor: the one its own points on that zone hang under. Seen in the game on the GT63 (28 December 2026): build 02's hatch folded
in a V because points were pressed into zones they lie outside of, build 04's lids stayed shut on the body's zones. This works out both.
Prints for each part the points that stay behind and the largest distance from where the joint would take them, at 50 degrees.
"""
import collections, os, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from zft import Zft
from zft_write import Mesh
from crash_joints import table, families, places
HINGE = dict(bonnet=(1, 2, 50), boot=(1, 2, -50), door_dside_f=(0, 1, -50), door_pside_f=(0, 1, 50))          # joint: the plane it turns in, degrees
def slot(m): return m.raw[33].copy().view('<u2').reshape(-1, 4)
def under(z, joint):
    s = set()
    for b in z.bones:
        i = b['i']
        while i is not None and z.bones[i]['name'] != joint: i = z.bones[i]['parent']
        if i is not None: s.add(b['i'])
    return s
def cage(far):
    _, N, Z, nn, nz = table(far); return np.frombuffer(far.d, '<f4', 3 * nn, N).reshape(-1, 3).astype(float), np.frombuffer(far.d, '<u2', 16 * nz, Z).reshape(-1, 16)[:, :8].astype(int)
def carried(donor, Z, joint):
    """the zones the joint carries"""
    fam = [f[0] for f in families(Z)]; on, all_ = collections.Counter(), collections.Counter(); s = list(under(donor, joint))
    for g in donor.lod[0]:
        m = Mesh.of(donor, g)
        if 33 not in m.raw: continue
        q = slot(m)[:, 0]; k = q < 0x8000; f = np.array([fam[i] if i < len(fam) else -1 for i in q[k]]); on.update(f[np.isin(m.bone[k], s)].tolist()); all_.update(f.tolist())
    good = {f for f in on if on[f] > .5 * all_[f]}; return {i for i in range(len(Z)) if fam[i] in good}
def opened(m, N, Z, own, at, a, b, deg):
    """(where the points go in the game, where the joint alone would take them)"""
    t = np.radians(deg)
    def turn(p):
        q = p - at; o = q.copy(); o[:, a] = q[:, a] * np.cos(t) - q[:, b] * np.sin(t); o[:, b] = q[:, a] * np.sin(t) + q[:, b] * np.cos(t); return o + at
    r = slot(m); right = turn(m.pos); real = right.copy(); s = r[:, 0] < 0x8000
    if s.any():
        c = N[Z[r[s, 0]]]; u = r[s, 1:] / 65535; w = np.stack([np.prod([u[:, 2 - k] if i >> k & 1 else 1 - u[:, 2 - k] for k in range(3)], 0) for i in range(8)], 1)
        real[s] = m.pos[s] + np.einsum('ij,ijk->ik', w, turn(c.reshape(-1, 3)).reshape(c.shape) - c) * np.isin(r[s, 0], list(own))[:, None]
    return real, right
def check(far, donor, car, picture=None):
    N, Z = cage(far); at = places(car); names = [b['name'] for b in car.bones]; bad = 0; axes = None
    if picture:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(17, 11)); axes = dict(zip(HINGE, axes.ravel()))
    for joint, (a, b, deg) in HINGE.items():
        own = carried(donor, Z, joint); s = list(under(car, joint))
        for L, geos in enumerate(car.lod):
            T = collections.defaultdict(lambda: [0, 0, 0, 0.])
            for g in geos:
                m = Mesh.of(car, g); k = np.isin(m.bone, s)
                if axes and not L: axes[joint].plot(m.pos[~k][::7, a], m.pos[~k][::7, b], ',', color='#bbb')
                if 33 not in m.raw or not k.any() or len(m.pos) <= 3: continue          # 3 points: an emptied mesh
                q = Mesh(m.pos[k], np.zeros((0, 3)), m.bone[k], {33: m.raw[33][k]}); real, right = opened(q, N, Z, own, at[names.index(joint)], a, b, deg); off = np.linalg.norm(real - right, axis=1); r = slot(q)[:, 0]
                if axes and not L: axes[joint].plot(real[:, a], real[:, b], ',', color='#c22')
                for i in np.unique(q.bone): j = q.bone == i; t = T[names[i]]; t[0] += int(j.sum()); t[1] += int((r[j] < 0x8000).sum()); t[2] += int(((r[j] < 0x8000) & ~np.isin(r[j], list(own))).sum()); t[3] = max(t[3], float(off[j].max()))
            for n, (all_, bends, stays, far_off) in sorted(T.items(), key=lambda t: -t[1][3]):
                wrong = stays > 3 or far_off > .1          # the Drafter's own lid has a few points 86 mm off
                bad += wrong; print(f'  {"WRONG" if wrong else "ok   "} level {L} {joint:13s} {n:24s} {all_:6d} points, {bends:6d} bend, {stays:6d} stay behind, up to {far_off * 1000:5.0f} mm off')
    # the other way round: what stands still but lies in a zone a lid carries would swing along
    moving = {i for j in HINGE for i in under(car, j)}; zones = {i: j for j in HINGE for i in carried(donor, Z, j)}
    for L, geos in enumerate(car.lod):
        for g in geos:
            m = Mesh.of(car, g)
            if 33 not in m.raw or len(m.pos) <= 3: continue
            r = slot(m)[:, 0]; k = ~np.isin(m.bone, list(moving)) & np.isin(r, list(zones))
            for i in np.unique(m.bone[k]): c = int((k & (m.bone == i)).sum()); bad += c > 3; print(f'  {"WRONG" if c > 3 else "ok   "} level {L} {names[i]}: {c} points swing along with {zones[int(r[k & (m.bone == i)][0])]}')
    if picture:
        for j, x in axes.items(): x.set_aspect('equal'); x.set_title(j)
        fig.tight_layout(); fig.savefig(picture, dpi=80)
    print('parts that do not go along:', bad); return bad
if __name__ == '__main__':
    a = sys.argv[1:]; sys.exit(check(*(Zft(a[i], int(a[i + 1])) for i in (0, 2, 4)), a[6] if len(a) > 6 else None) > 0)
