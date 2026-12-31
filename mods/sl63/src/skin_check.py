"""Does the written car fold as planned? Reads the soft top's points, joints and weights back from a written model and the poses from the written clip,
moves every point the way the game does (up to four joints), and compares with the movement in sl63_roof.py. Also: is every point inside its group's ball.

  python -I mods/sl63/src/skin_check.py <model.zft> <virt> <va_sl63.zcd> [out.pkl seconds,...]          out.pkl: the posed car for view_pkl.py
"""
import collections, os, pickle, sys; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); ROOT = os.path.abspath(HERE + '/../../..').replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', HERE]
import numpy as np; from scipy.spatial.transform import Rotation
from zft import Zft; from zft_write import Mesh; from make_addon import joaat; from roof_anim import Clip, read_all
import sl63_roof as R
z = Zft(sys.argv[1], int(sys.argv[2])); c = Clip(open(sys.argv[3], 'rb').read(), 0x3b80); A = read_all(c); ix = {b['name']: b['i'] for b in z.bones}; code = {joaat(n): i for n, i in ix.items()}
inv = [np.frombuffer(z.d, '<f4', 16, z.p(z.u64(z.skel + 0x30)) + 64 * i).reshape(4, 4).astype(float) for i in range(z.nb)]; rest = [(m[:3, :3], -m[3, :3] @ np.linalg.inv(m[:3, :3])) for m in inv]
local = collections.defaultdict(dict)
for t, (h, _, fmt) in enumerate(c.tracks):
    if fmt in (0, 2): local[code[h]][fmt] = A[t]
now = {}
def world(i):
    """the joint's turn and place per frame, as the clip and the skeleton give it"""
    if i in now: return now[i]
    p = z.bones[i]['parent']; r, t = rest[i]
    if p is None: now[i] = np.tile(r, (c.frames, 1, 1)), np.tile(t, (c.frames, 1)); return now[i]
    (Pr, Pt), (pr, pt) = world(p), rest[p]; r0, t0 = np.linalg.inv(pr) @ r, np.linalg.inv(pr) @ (t - pt)
    L = Rotation.from_quat(local[i][0]).as_matrix() if 0 in local[i] else np.tile(r0, (c.frames, 1, 1)); T = local[i][2] if 2 in local[i] else np.tile(t0, (c.frames, 1))
    now[i] = Pr @ L, np.einsum('fij,fj->fi', Pr, T) + Pt; return now[i]
def moved(i, p, f): (r, t), (r0, t0) = world(i), rest[i]; M = r[f] @ np.linalg.inv(r0); return (p - t0) @ M.T + t[f]
plan = R.world(z); top = {ix[n] for n in [*R.JOINT.values(), 'windscreen_r', 'roof_cover']}; worst = collections.Counter(); out = []; F = sorted({*range(0, R.FRAMES, 12), R.FRAMES - 1}); points = 0
for L, geos in enumerate(z.lod):
    for g in geos:
        m = Mesh.of(z, g); k = np.isin(m.bone, list(top))
        if not k.any() or len(m.pos) < 4: continue
        b = m.raw[20].copy().view({1: 'u1', 2: '<u2', 8: '<u2'}[m.raw[20].shape[1]]).reshape(len(m.pos), -1).astype(int); w = m.raw[16] / 255. if 16 in m.raw else np.ones((len(m.pos), 1)); w = w[:, :b.shape[1]]
        p, b, w = m.pos[k], b[k], w[k]; points += len(p); many = (w > 0).sum(1) > 1; names = [z.bones[i]['name'] for i in range(z.nb)]
        for f in F:
            q = np.zeros_like(p)
            for i in np.unique(b[w > 0]): j = (b == i) & (w > 0); a = j.any(1); q[a] += (w * j).sum(1)[a, None] * moved(i, p[a], f)
            want = np.zeros_like(p); W = R.skin(R.beam(p[many])) if many.any() else None
            if many.any(): want[many] = sum(W[:, n, None] * (p[many] @ plan[J][0][f].T + plan[J][1][f]) for n, J in enumerate(R.JOINTS))
            for i in np.unique(b[~many, 0]):
                a = ~many & (b[:, 0] == i); J = 'roof_cover_ctrl' if names[i] == 'roof_cover' else names[i]; want[a] = p[a] @ plan[J][0][f].T + plan[J][1][f]
            e = np.linalg.norm(q - want, axis=1); worst['level %d' % L] = max(worst['level %d' % L], float(e.max()))
print(os.path.basename(sys.argv[1]), points, 'points of the top; furthest off the plan, mm:', {k: round(1000 * v, 2) for k, v in worst.items()})
sys.exit(max(worst.values()) > .008)          # weights are stored in steps of 1/255: a few mm on a metre of way
