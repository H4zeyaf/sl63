"""Which of the SL63's own pieces the mod shop recolours. The shop colours by surface number (last byte of slot 24), the same ones as on the R8:
  0c trim: grille slats, bright strips along the windows, side vents, lower grille | 01 hood | 45 / 47 mirror caps | 11 exhaust tips
Badges, stars, lettering, screws and what lies under the hood stay as they are. Black plastic (bumper bottoms, honeycombs) too: with trim in chrome it would look wrong."""
import collections; import numpy as np
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
def shells(t):
    _, i = np.unique(np.round(t.reshape(-1, 3) * 5e3).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1, 3); m = i.max() + 1; return connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), (m, m)), False)[1][i[:, 0]]
def split(p, new, keep):
    """the shells of a piece for which keep(low corner, high corner) holds get the surface 'new'"""
    if not len(p['tris']): return [p]
    t = p['pos'][p['tris']]; s = shells(t); n = s.max() + 1; lo, hi = np.full((n, 3), 9.), np.full((n, 3), -9.); np.minimum.at(lo, s, t.min(1)); np.maximum.at(hi, s, t.max(1)); k = np.array([bool(keep(lo[j], hi[j])) for j in range(n)])[s]
    return [dict(p, tris=p['tris'][m], surf=f) for m, f in ((k, new), (~k, p['surf'])) if m.any()]
def grille(a, b):
    mid = (a + b) / 2; return b[1] > 2.13 and not (abs(mid[0]) < .03 and b[0] - a[0] > .05 and b[1] > 2.2) and not (abs(mid[0]) < .105 and a[1] > 2.297)          # not the star, its ring and the badge on the nose
def mark(L):
    O, done = [], collections.Counter()
    for p in L:
        tag, s, b = p['tag'], p['surf'], p['bone'] if isinstance(p['bone'], str) else ''; q = [p]
        if p['kind'] == 'paint' and b == 'bonnet_mesh': q = [dict(p, surf='01')]
        elif p['kind'] == 'trim' and isinstance(s, str):
            if tag == 'bumper_F' and s == '1f': q = split(p, '0c', grille)
            elif s == '1f' and (tag in ('fender_L', 'fender_R', 'door_L', 'door_R') or tag == 'body' and b == 'bodyshell'): q = [dict(p, surf='0c')]
            elif s == '0f' and tag.startswith('exhausttips'): q = [dict(p, surf='11')]
            elif s == '09' and tag in ('mirror_L', 'mirror_R'): q = split(p, '45' if tag[-1] == 'L' else '47', lambda a, b: b[2] > .6 and b[2] - a[2] > .08)          # the cap, not the foot
        for x in q:
            if x['surf'] != s: t = x['pos'][x['tris']]; done[x['surf']] += np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2 * 1e4
        O += q
    print('surfaces for the shop, cm2:', {k: round(v) for k, v in sorted(done.items())}); assert {'0c', '01', '11', '45', '47'} <= set(done), done; return O
