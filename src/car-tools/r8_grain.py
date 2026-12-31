"""The place of each point in the pictures of its material: carbon weave, brushed metal, leather grain. Used by r8_build.py and r8_part.py.

Slot 28 of a vertex says where it lies in the car's own sheet, slot 29 where it lies in the picture of its material, which repeats. With one fixed point in slot 29 a
surface gets the colour of a material but nothing of its pattern. On the Comet slot 29 has the same scale everywhere, .16 to .19 a metre, outside and in the cabin, and is
laid on from the side, the front or above: along the car and down, across and down, across and along, and nowhere mirrored (measured 25 December 2026).
"""
import numpy as np; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
from zft_write import relief
SCALE = .18
KINDS = ('trim', 'cabin', 'frame', 'detail')
# for a face looking along +x, -x, +y, -y, +z, -z: the directions of u and v. u x v points into the face, as on the Comet
U = np.array([[0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0], [-1, 0, 0]], float); V = np.array([[0, 0, -1], [0, 0, -1], [0, 0, -1], [0, 0, -1], [0, -1, 0], [0, -1, 0]], float); AXES = np.repeat(np.eye(3), 2, 0) * np.tile([1, -1], 3)[:, None]
def has(p):
    """backs of panels are never seen from near, the honeycomb is on the paint's material, soft top and paint have pictures of their own"""
    return p['kind'] in KINDS and p['tag'] not in ('inside', 'inside_2', 'soft_top', 'grille') and not isinstance(p['bone'], np.ndarray)
def sides(pos, tris, most=12):
    """from which of the six sides each triangle gets its picture. Neighbours agree where they can, so that few points have to be doubled"""
    e1, e2 = pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]; n = np.cross(e1, e2); a = np.linalg.norm(n, axis=1); n /= a[:, None] + 1e-20; f = n @ AXES.T; own = f.argmax(1)
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1); w = np.tile(np.arange(len(tris)), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, w = e[o], w[o]; k = np.flatnonzero((e[1:] == e[:-1]).all(1)); A, B = w[k], w[k + 1]
    for r in range(most):
        c = np.zeros((len(tris), 6)); np.add.at(c, (A, own[B]), 1.); np.add.at(c, (B, own[A]), 1.); s = c + 1.2 * f; s[f < .45] = -9; s[np.arange(len(tris)), f.argmax(1)] += 9 * (f.max(1) < .45); new = s.argmax(1)
        turn = (np.arange(len(tris)) + r) % 2 == 0; new = np.where(turn, new, own)          # half of them at a time, or two neighbours swap for ever
        if r > 1 and (new == own).all(): break
        own = new
    return own
def lay(pos, nrm, tris):
    """-> (which old point each new one is, triangles, slot 29, tangents, handedness). Each patch is laid out in its own middle plane, so that slanted parts don't stretch the pattern"""
    s = sides(pos, tris); key = tris * 6 + s[:, None]; u, t = np.unique(key, return_inverse=True); t = t.reshape(-1, 3); old, side = u // 6, u % 6; q = pos[old]; n = len(q)
    patch = connected_components(coo_matrix((np.ones(2 * len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), shape=(n, n)), directed=False)[1]; m = np.zeros((patch.max() + 1, 3)); np.add.at(m, patch[t[:, 0]], np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])); m /= np.linalg.norm(m, axis=1)[:, None] + 1e-20
    of = np.zeros(len(m), int); of[patch] = side; flat = (m * AXES[of]).sum(1) < .3; m[flat] = AXES[of[flat]]; a = U[of] - m * (U[of] * m).sum(1)[:, None]; a /= np.linalg.norm(a, axis=1)[:, None]; b = -np.cross(m, a); b *= np.sign((b * V[of]).sum(1))[:, None]
    uv = np.c_[(q * a[patch]).sum(1), (q * b[patch]).sum(1)] * SCALE; T, H = relief(q, t, nrm[old], uv); return old, t, uv, T, H
def without(P, room=50000):
    """a part whose mesh would get too many points: the plain black pieces (honeycombs) that cost the most stay without a pattern. -> their ids"""
    n = {id(p): len(p['pos']) for p in P if p['kind'] not in ('paint', 'window')}; more = {id(p): len(lay(p['pos'], p['nrm'], p['tris'])[0]) - len(p['pos']) for p in P if has(p)}; out = set()
    for p in sorted((p for p in P if has(p) and p['surf'] in ('09', '0a')), key=lambda p: -more[id(p)]):
        if sum(n.values()) + sum(more.values()) <= room: break
        more[id(p)] = 0; out.add(id(p))
    return out
