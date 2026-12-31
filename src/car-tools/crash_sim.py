"""A crash on paper: pushes the corners of a car's crash zones in and works out where every point goes, as the game does it.

  python -I src/car-tools/crash_sim.py <donor far.zft> <virt> <donor hi.zft> <virt> <car hi.zft> <virt> [<out.npz>]

A point with a zone goes where the zone's eight corners go. A rigid one goes with its joint, and a joint goes as far as its own zone is pushed
(crash table: zone and place in it). Four hits: front, rear, front corner, a pole. For each: edges between two points of one triangle that get longer by
more than 4 cm (tears and spikes), against the donor in the same hit. Not the game's physics: the push is a made-up field, how the car takes it is not.
"""
import collections, os, struct, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from zft import Zft
from zft_write import Mesh
from crash_joints import table, weights, places
HITS = {'front': ((0, 2.35, 0), (0, -.38, .03), .75), 'rear': ((0, -2.3, .05), (0, .34, .03), .70), 'corner': ((.8, 2.1, .1), (-.16, -.36, .05), .65), 'pole': ((0, 2.35, 0), (0, -.42, .10), .80, (.40, .35))}          # the last pair: where across the car it hits, and how wide
def field(q, hit):
    """how far a place is pushed: most at the hit, nothing 'reach' further on; crumpled a little"""
    at, push, reach, *narrow = hit; d = np.abs(q[..., 1] - at[1]) + (.55 * np.linalg.norm(q[..., [0, 2]] - np.array(at)[[0, 2]], axis=-1) if at[0] else 0); f = np.clip(1 - d / reach, 0, 1) ** 1.3
    if narrow: f = f * np.exp(-((q[..., 0] - narrow[0][0]) / narrow[0][1]) ** 2) * (1 + .5 * np.sign(q[..., 2]) * np.minimum(np.abs(q[..., 2]) / .3, 1))
    return f[..., None] * (np.array(push) + .035 * np.stack([np.sin(9 * q[..., 2] + 5 * q[..., 0]), np.sin(11 * q[..., 0]), np.sin(8 * q[..., 0] + 7 * q[..., 1])], -1))
def joints(far, car, N, Z, D):
    """how far each joint goes"""
    J = table(far)[0]; o = np.zeros((car.nb, 3))
    for i in range(car.nb):
        z, a, b, c = struct.unpack_from('<h3H', far.d, J + 48 * i + 8)
        if z >= 0: o[i] = weights(np.array([a, b, c]) / 65535) @ D[Z[z]]
        elif car.bones[i]['parent'] is not None: o[i] = o[car.bones[i]['parent']]          # no zone of its own: goes with the joint it hangs on
    return o
def pushed(m, N, Z, D, jo):
    r = m.raw[33].copy().view('<u2').reshape(-1, 4) if 33 in m.raw else None; o = jo[m.bone].copy()
    if r is None: return m.pos + o
    s = r[:, 0] < 0x8000; u = r[s, 1:] / 65535; w = np.stack([np.prod([u[:, 2 - k] if i >> k & 1 else 1 - u[:, 2 - k] for k in range(3)], 0) for i in range(8)], 1); o[s] = np.einsum('ij,ijk->ik', w, D[Z[r[s, 0]]]); return m.pos + o
def run(far, car, hit):
    _, N, Z, nn, nz = table(far); N = np.frombuffer(far.d, '<f4', 3 * nn, N).reshape(-1, 3).astype(float); Z = np.frombuffer(far.d, '<u2', 16 * nz, Z).reshape(-1, 16)[:, :8].astype(int); D = field(N, HITS[hit]); jo = joints(far, car, N, Z, D); names = [b['name'] for b in car.bones]; T = collections.defaultdict(lambda: [0, 0, 0.]); out = []
    for g in car.lod[0]:
        m = Mesh.of(car, g)
        if len(m.tris) < 3: continue
        q = pushed(m, N, Z, D, jo); out.append((g['mat'], q, m)); e = np.stack([np.linalg.norm(q[m.tris[:, a]] - q[m.tris[:, b]], axis=1) - np.linalg.norm(m.pos[m.tris[:, a]] - m.pos[m.tris[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 1).max(1); long = np.stack([np.linalg.norm(m.pos[m.tris[:, a]] - m.pos[m.tris[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 1).max(1); bad = (e > .04) & (e > .6 * long)
        for b in np.unique(m.bone[m.tris[:, 0]]): k = m.bone[m.tris[:, 0]] == b; t = T[names[b]]; t[0] += int(k.sum()); t[1] += int((bad & k).sum()); t[2] = max(t[2], float(e[k].max()))
    return T, out
if __name__ == '__main__':
    a = sys.argv[1:]; far, donor, car = (Zft(a[i], int(a[i + 1])) for i in (0, 2, 4)); own_far = Zft(a[7], int(a[8])) if len(a) > 8 else far
    for hit in HITS:
        for name, f, c in (('donor', far, donor), ('car', own_far, car)):
            T, out = run(f, c, hit); n = sum(t[1] for t in T.values()); print(f'{hit:7s}{name:6s} torn triangles {n:5d} of {sum(t[0] for t in T.values()):7d}; most stretched:', [(k, t[1], '%.0f cm' % (t[2] * 100)) for k, t in sorted(T.items(), key=lambda x: (-x[1][1], -x[1][2]))[:6]])
