"""What of the car bends in a crash: per joint, the share of its skin with a dent zone (it crumples point by point), against the donor. Rigid skin only moves as a whole with its joint.
  python -I mods/sl63/src/bend_share.py <car hi.zft> <virt> <car far.zft> <virt>"""
import collections, os, struct, sys; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); ROOT = os.path.abspath(HERE + '/../../..').replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', HERE]
import numpy as np; from zft import Zft; from zft_write import Mesh; from crash_joints import table; from sl63_frame import DONOR
def share(z, far):
    J, *_ = table(far); names = [b['name'] for b in z.bones]; A = collections.defaultdict(lambda: np.zeros(2)); own = {}
    for g in z.lod[0]:
        m = Mesh.of(z, g)
        if len(m.tris) < 3: continue
        t = m.pos[m.tris]; a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2; b = (m.raw[33].copy().view('<u2').reshape(-1, 4)[:, 0] < 0x8000)[m.tris].mean(1) if 33 in m.raw else np.zeros(len(a)); w = 20 in m.raw and m.raw[20].shape[1] == 8
        for i in np.unique(m.bone[m.tris[:, 0]]): k = m.bone[m.tris[:, 0]] == i; A[names[i]] += [a[k].sum(), (a[k] * b[k]).sum()]
    for i, n in enumerate(names): own[n] = struct.unpack_from('<h', far.d, J + 48 * i + 8)[0]
    return A, own
if __name__ == '__main__':
    car, f, donor, df = Zft(sys.argv[1], int(sys.argv[2])), Zft(sys.argv[3], int(sys.argv[4])), Zft(DONOR + '/zion2_hi.zft', 402240), Zft(DONOR + '/zion2.zft', 654768); (A, za), (B, zb) = share(car, f), share(donor, df)
    print('%-28s %9s %6s %6s | %9s %6s %6s' % ('joint', 'car m2', 'bends', 'zone', 'donor m2', 'bends', 'zone'))
    for n in sorted(set(A) | set(B), key=lambda n: -max(A[n][0], B[n][0])):
        a, b = A[n], B[n]
        if max(a[0], b[0]) > .03: print('%-28s %9.2f %5.0f%% %6d | %9.2f %5.0f%% %6d' % (n, a[0], 100 * a[1] / max(a[0], 1e-9), za.get(n, -9), b[0], 100 * b[1] / max(b[0], 1e-9), zb.get(n, -9)))
