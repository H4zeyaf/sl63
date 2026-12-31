"""The people in the car: seats and steering wheel sit around them as in the Comet. Run after r8_frame.py and before r8_inside.py.

  python -I r8_seats.py <parts.pkl> <comet7_hi.zft> <out parts>

The game moves a seat for each person (seat_base_lf_mover: 7.5 cm down and 2 cm back was measured on another car) and the person goes with it.
So the seat has to hang on the joints seat_base_* and seat_back_*, not on the cabin. The hands follow the joint of the steering wheel, for a
wheel of the Comet's size. The animations are the Comet's, so everything keeps the Comet's distances, measured from the seat's joint.
"""
import os, pickle, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from scipy.spatial import cKDTree; from zft_write import Zft, Mesh, decode; from crash_joints import places; from r8_scratch import points
SHIFT = dict(l=(.0135, .14, -.03), r=(-.0235, .14, -.03))          # Comet's seat to ours: the middle of our seat, the height and depth of before
PIVOT = np.array([-.271, -.061])          # where the backrest turns, from the seat's joint: y, z
smooth = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
# how far our seat's surface has to go to lie where the Comet's lies. Backrest: by height, y. Cushion: by depth, z. In the middle, and on the side bolsters
BACK_Z = np.array([.20, .30, .36, .42, .48, .54, .60, .66, .72, .80]); BACK = np.array([0, .003, .002, -.004, -.020, -.036, -.048, -.057, -.066, -.070]); BACK_SIDE = np.array([0, -.004, -.014, -.024, -.036, -.050, -.056, -.060, -.066, -.070])
SEAT_Y = np.array([-.26, -.20, -.14, -.08, -.02, .04, .10, .16, .22, .28, .36]); SEAT = np.array([0, .010, .024, .036, .024, .010, -.002, -.018, -.026, -.024, -.018]); SEAT_SIDE = np.array([0, 0, -.010, -.028, -.036, -.022, -.015, -.013, -.012, -.014, -.018])
def shape(q):
    """q: places from the seat's joint, x from the seat's own middle"""
    side = smooth((np.abs(q[:, 0]) - .13) / .07); o = q.copy(); f = lambda x, X, a, b: np.interp(x, X, a) * (1 - side) + np.interp(x, X, b) * side; back = smooth((q[:, 2] - .16) / .10)
    o[:, 1] += f(q[:, 2], BACK_Z, BACK, BACK_SIDE) * back; o[:, 2] += f(q[:, 1], SEAT_Y, SEAT, SEAT_SIDE) * smooth((q[:, 2] + .17) / .07) * (1 - smooth((q[:, 2] - .04) / .12))
    k = o[:, 2] < -.14; o[k, 2] = -.14 + (o[k, 2] + .14) * .4; return o          # the underside a little higher: it sinks with the seat and must not come out under the car
def rim(pos, a):
    """a steering wheel's rim and its axis -> middle of its circle, axis, up, radius. The lower side may be flat"""
    up = np.array([0, 0, 1.]) - a * a[2]; up /= np.linalg.norm(up); r = np.ptp(pos[:, 0]) / 2; x = (pos[:, 0].min() + pos[:, 0].max()) / 2; h = (pos @ up).max() - r; q = pos[(pos @ up) > h]; d = ((q @ a).min() + (q @ a).max()) / 2; x0 = np.array([1., 0, 0]); return x0 * x + up * h + a * d, a, up, r
def main():
    D = pickle.load(open(sys.argv[1], 'rb')); P = D['parts']; z = Zft(sys.argv[2], 415568); nm = [b['name'] for b in z.bones]; ix = nm.index; J = places(z)
    # joints: seats, and the wheel with them, so that both keep the Comet's distance
    # The game writes the places of the 'mover' joints itself as soon as somebody sits there, with the donor's numbers: a shift given to
    # seat_base_lf_mover is lost (the driver sat 14 cm behind the wheel). So the shift goes to the joint above them, which nothing writes.
    # Pedals and wheel come along. What else hangs there stays where it was
    OLD = D['move']; stay = ('dials', 'interiorlight', 'mirror_mover', 'mod_shifter_head_attach', 'shifter_head', 'sunvisor_l_mover', 'sunvisor_r_mover'); right = ('mod_seat_pside_f_attach', 'seat_base_rf', 'seat_pside_f', 'seat_back_rf')
    D['move'] = [m for m in D['move'] if m[0] not in ('seat_base_lf_mover', 'seat_base_rf_mover', 'steer_parent', 'interior') + right] + [('interior', SHIFT['l'])] + [(n, tuple(np.subtract(SHIFT['r'], SHIFT['l']))) for n in right]
    D['to'] = {**D['to'], **{n: J[ix(n)] for n in stay}}
    # the wheel
    W = [p for p in P if not isinstance(p['bone'], np.ndarray) and p['bone'] == ix('steeringwheel')]
    own = np.concatenate([p['pos'][np.unique(p['tris'])] for p in W if p['tag'] == 'steering_wheel']); R = []
    for g in z.lod[0]:
        d = decode(z, g)
        if 'bone' in d and 'c24' in d: t = d['tris']; t = t[(d['bone'][t[:, 0]] == ix('steeringwheel')) ]; R.append(d['pos'][np.unique(t)] if len(t) else np.zeros((0, 3)))
    R = np.concatenate(R)
    def ring(q):
        """the axis from the outermost points only: rim, not hub or paddles"""
        a = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][2]
        for _ in range(6): c, a, u, r = rim(q, a * np.sign(a[1])); d = q - c; e = np.linalg.norm(d - np.outer(d @ a, a), axis=1); f = q[(e > r * .90) & (np.abs(d @ a) < .035)]; a = np.linalg.svd(f - f.mean(0), full_matrices=False)[2][2]
        return rim(f, a * np.sign(a[1]))
    c0, a0, u0, r0 = ring(own); c1, a1, u1, r1 = ring(R); k = r1 / r0; to = c1 + SHIFT['l']
    A, B = np.array([[1., 0, 0], a0, u0]), np.array([[1., 0, 0], a1, u1]); A[2] = np.cross(A[0], A[1]); B[2] = np.cross(B[0], B[1]); T = A.T @ B          # rows
    off = lambda c, a, d: 100 * np.linalg.norm(np.cross(c - J[ix('steeringwheel')] - d, a)); old = dict(m for m in OLD if m[0] == 'steer_parent')['steer_parent']
    print('steering wheel: middle %s -> %s, radius %.1f -> %.1f cm, turned %.1f degrees; its joint is off the middle by %.1f -> %.1f cm (Comet %.1f)' % (c0.round(3), to.round(3), r0 * 100, r1 * 100, np.degrees(np.arccos(np.clip(a0 @ a1, -1, 1))), off(c0, a0, np.array(old)), off(to, a1, np.array(SHIFT['l'])), off(c1, a1, 0)))
    for p in W: p['pos'] = (p['pos'] - c0) @ T * k + to; p['nrm'] = p['nrm'] @ T
    # the seats
    seats = [p for p in P if p['tag'] == 'seats' and p['surf'] != 'ba']; tree = cKDTree(np.concatenate([points(p['pos'], p['tris'], .008)[0] for p in seats])); new = []; n = {}
    def on_seat(p):
        if p['tag'] == 'seats': return np.full(len(p['tris']), p['surf'] != 'ba')          # the belts hang on the car
        if p['tag'] != 'cut' or isinstance(p['bone'], np.ndarray) or p['bone'] != ix('interior'): return np.zeros(len(p['tris']), bool)
        return tree.query(p['pos'][p['tris']].mean(1), distance_upper_bound=.012)[0] < .012
    for p in P:
        s = on_seat(p)
        if not s.any(): new.append(p); continue
        if (~s).any(): new.append(dict(p, tris=p['tris'][~s]))
        cx = p['pos'][p['tris']].mean(1)[:, 0]
        for sd, sg in (('l', -1), ('r', 1)):
            m = s & (np.sign(cx) == sg)
            if not m.any(): continue
            o = J[ix('seat_dside_f')] + SHIFT['l']; mid = np.array([sg * .359 - o[0], 0, 0]);          # the right seat is the left one mirrored, in the Comet too
            q = p['pos'] - o - mid; e = shape(q); tr = p['tris'][m]; g = p['nrm'].copy(); h = 1e-3          # normals follow the bend
            dy = (shape(q + [0, 0, h]) - e)[:, 1] / h; dz = (shape(q + [0, h, 0]) - e)[:, 2] / h; g = np.c_[g[:, 0], g[:, 1] - dz * g[:, 2], g[:, 2] - dy * g[:, 1]]; g /= np.linalg.norm(g, axis=1)[:, None] + 1e-12
            line = lambda v: np.where(v[:, 1] > PIVOT[0], v[:, 2] - PIVOT[1] - .84 * (v[:, 1] - PIVOT[0]), v[:, 2] + .12); w = line(e[tr].mean(1)); own_ = p['tag'] == 'seats'; ov = .025 if own_ else 0.          # base and back overlap a little, so no gap opens
            for bone, r in (('seat_base_%sf' % sd, w <= ov), ('seat_back_%sf' % sd, w > -ov)):
                if r.any(): new.append(dict(p, bone=ix(bone), pos=e + o + mid, nrm=g, tris=tr[r])); n[bone] = n.get(bone, 0) + int(r.sum())
    P[:] = new; print('triangles on the seats\' own joints:', n); pickle.dump(D, open(sys.argv[3], 'wb'))
if __name__ == '__main__': main()
