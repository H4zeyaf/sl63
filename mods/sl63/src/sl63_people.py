"""Seats and steering wheel where the game's people expect them. The animations are made for the Zion's: its backrest, cushion and rim, measured from the joints the game moves.
Ours (30 December 2026): bolsters 4 to 8 cm further forward, so Jason's coat went through them; rim 4 cm too high, 2 cm too far away and 8 degrees steeper, so the hands lay beside it.
fit(parts) changes places and light of seats and wheel; backs and undersides stay."""
import numpy as np, sys
from scipy.ndimage import gaussian_filter, map_coordinates, distance_transform_edt
from zft import Zft; from zft_write import Mesh; from crash_joints import places
ROOM = .008          # so much further back than the Zion's: the coat is thick
G = .02; NX, NB, NC = 18, 50, 40          # cells of 2 cm: across from the seat's middle, up the backrest, along the cushion
def dense(t, h=.005):
    a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2; n = np.maximum(1, np.ceil(a / h ** 2)).astype(int); i = np.repeat(np.arange(len(t)), n); u = np.random.default_rng(1).random((len(i), 2)); u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u); return np.einsum('ij,ijk->ik', np.c_[1 - u.sum(1), u], t[i])
def donor(path, virt):
    z = Zft(path, virt); J = dict(zip([b['name'] for b in z.bones], places(z))); ix = {b['name']: b['i'] for b in z.bones}; o = {k: [] for k in ('seat_base_lf', 'seat_back_lf', 'steeringwheel')}
    for g in z.lod[0]:
        m = Mesh.of(z, g)
        for k in o: t = m.tris[m.bone[m.tris[:, 0]] == ix[k]] if len(m.tris) > 2 else []; len(t) and o[k].append(m.pos[t])
    return {k: np.concatenate(v) for k, v in o.items()}, J
def skin(q, up, along, far):
    """height of the surface people touch (axis 'up') in cells of |x| and 'along', and of the other side; holes filled from beside"""
    i = np.clip((np.abs(q[:, 0]) / G).astype(int), 0, NX - 1); j = np.floor(q[:, along] / G).astype(int) + 14; ok = (j >= 0) & (j < far) & (np.abs(q[:, 0]) < NX * G); T, B = np.full((NX, far), np.nan), np.full((NX, far), np.nan); key = i[ok] * far + j[ok]; v = q[ok, up]; o = np.argsort(key, kind='stable'); key, v = key[o], v[o]; cut = np.flatnonzero(np.diff(np.r_[-1, key, -2]))
    for a, b in zip(cut, cut[1:]):
        if b - a > 6: T[key[a] // far, key[a] % far], B[key[a] // far, key[a] % far] = np.percentile(v[a:b], (96, 3))
    hole = np.isnan(T); near = distance_transform_edt(hole, return_distances=False, return_indices=True); return T[tuple(near)], B[tuple(near)], ~hole
def pushed(q, D, T, B, up, along):
    """points of one seat part: the skin goes back by D, the other side stays, between them in proportion"""
    at = [np.abs(q[:, 0]) / G - .5, q[:, along] / G + 13.5]; f = lambda A: map_coordinates(A, at, order=1, mode='nearest'); d, t, b = f(D), f(T), f(B); s = np.clip((q[:, up] - b) / np.maximum(t - b, .03), 0, 1); o = q.copy(); o[:, up] -= d * s * s * (3 - 2 * s); return o
def ring(q):
    """a steering wheel's rim alone, without hub and paddles: its axis, middle and radius to the middle of the leather"""
    c = (q.min(0) + q.max(0)) / 2; a = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][2]; k = np.ones(len(q), bool)
    for _ in range(6):
        d = q - c; h = d @ a; rad = np.linalg.norm(d - h[:, None] * a, axis=1); R = np.percentile(rad, 99.5); k = rad > .86 * R; e = q[k]; a = np.linalg.svd(e - e.mean(0), full_matrices=False)[2][2]; x = np.array([1., 0, 0]); x -= a * a[0]; x /= np.linalg.norm(x); y = np.cross(a, x); y *= np.sign(y[2]); u = (e @ x, e @ y, e @ a); top = u[1] > np.percentile(u[1], 45); half = (u[0].max() - u[0].min()) / 2; c = x * (u[0].max() + u[0].min()) / 2 + y * (u[1].max() - half) + a * (np.percentile(u[2][top], 2) + np.percentile(u[2][top], 98)) / 2
    return a * -np.sign(a[1]), c, half
def moved(p, F):
    """places through F, normals with them"""
    v = p['pos'].astype(float); e = 1e-3; q = F(v); Jm = np.stack([(F(v + e * np.eye(3)[a]) - F(v - e * np.eye(3)[a])) / (2 * e) for a in range(3)], 2); n = np.linalg.solve(np.transpose(Jm, (0, 2, 1)) + 1e-6 * np.eye(3), p['nrm'].astype(float)[:, :, None])[:, :, 0]; n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12; flip = (n * p['nrm']).sum(1) < 0; n[flip] = p['nrm'][flip]; return dict(p, pos=q, nrm=n)
def fit(L, joints, path, virt):
    """joints: {name: where it is in our car}"""
    Z, J = donor(path, virt); plan = {}; mine = lambda b: np.concatenate([p['pos'][p['tris']].astype(float) for p in L if isinstance(p['bone'], str) and p['bone'] == b])
    for sd in 'lr':
        root = joints[f'seat_base_{sd}f']; c = mine(f'seat_base_{sd}f').reshape(-1, 3); mid = np.array([(c[:, 0].min() + c[:, 0].max()) / 2, root[1], root[2]]); zb = Z['seat_base_lf'].reshape(-1, 3); zm = np.array([(zb[:, 0].min() + zb[:, 0].max()) / 2, *J['seat_base_lf'][1:]])
        for part, up, along, far, most in (('back', 1, 2, NB, .10), ('base', 2, 1, NC, .10)):
            T, B, ok = skin(dense(mine(f'seat_{part}_{sd}f')) - mid, up, along, far); t, _, zok = skin(dense(Z[f'seat_{part}_lf']) - zm, up, along, far); d = np.clip(T - t + ROOM, 0, most) * (ok & zok)
            if part == 'back': h = (np.arange(far) - 13.5) * G; d *= np.clip((h - .24) / .08, 0, 1)          # below that the cushion covers it
            D = gaussian_filter(d, (1.2, 2.0), mode='nearest'); B = np.minimum(B, T - .14)          # a cover with nothing under it: as if 14 cm thick
            plan[f'seat_{part}_{sd}f'] = (D, T, B, up, along, mid); print('   seat %s %s: skin up to %.0f mm before the Zion\'s, goes back by up to %.0f' % (part, sd, 1e3 * np.max((T - t) * (ok & zok) * (d > 0)), 1e3 * D.max()))
    a, m, r = ring(dense(mine('steeringwheel'), .004)); b, zm, zr = ring(dense(Z['steeringwheel'], .004)); want = joints['steeringwheel'] + zm - J['steeringwheel']; x = np.array([1., 0, 0]); frame = lambda a: np.stack([x - a * a[0], np.cross(a, x - a * a[0]), a], 1) / np.array([np.linalg.norm(x - a * a[0])] * 2 + [1]); R = frame(b) @ frame(a).T; k = zr / r
    print('   steering wheel: rim moved by %s mm, turned %.1f degrees, size x %.3f' % ((1e3 * (want - m)).round().tolist(), np.degrees(np.arccos(np.clip(a @ b, -1, 1))), k)); o = []
    for p in L:
        bone = p['bone'] if isinstance(p['bone'], str) else ''
        if bone in plan and len(p['pos']): D, T, B, up, along, mid = plan[bone]; p = moved(p, lambda v: pushed(v - mid, D, T, B, up, along) + mid)
        elif bone == 'steeringwheel' and len(p['pos']): p = dict(p, pos=(p['pos'] - m) * k @ R.T + want, nrm=p['nrm'] @ R.T)
        o.append(p)
    return o
