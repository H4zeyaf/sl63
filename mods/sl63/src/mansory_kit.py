"""The Mansory kit on our SL63: pieces cut out of the Sketchfab model, bent onto our body, with the game's surfaces.
  python -I mods/sl63/src/mansory_kit.py <out kit.pkl>          {part: [dict(kind, surf, pos, nrm, tris)]}, the game's frame, in the car's place"""
import os, pickle, sys; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', ROOT + '/mods/sl63/src']
import numpy as np; from scipy.spatial import cKDTree
from mansory_fit import raw, turn, dense, W; import seam_fit
SKIN = 22, 118, 30          # its fenders, bumpers and boot: the same car as ours. Not the hood, that is the kit's own
Y = (-2.42, -1.380, 1.342, 2.36), (-2.40, -1.333, 1.363, 2.345)          # its wheels are 2.72 m apart, ours 2.70
class Bend:
    """one smooth curved move for each area of the car (powers of x, y, z up to 2, the same on both sides), found from its painted skin and ours. No bending from place to place: until 31 December 2026 each
    point followed its neighbours' offsets, and every glossy piece had waves (the author saw them)"""
    AREA = dict(front=(1.35, 9.), rear=(-9., -1.30), side=(-1.45, 1.45)); E = [(i, j, k) for i in range(3) for j in range(3) for k in range(3) if i + j + k <= 2]
    def __init__(s, R, P):
        f = np.load(W + 'mansory/fit.npz'); s.s, s.t = f['s'], f['t']; Q = [dense(turn(R[i]['pos']), .012) for i in SKIN]; q, qn = (np.concatenate([x[k] for x in Q]) for k in (0, 1)); o, on = dense(np.concatenate([p['pos'][p['tris']] for p in P if p['kind'] == 'paint' and p['bone'] in ('bodyshell', 'bumper_f', 'bumper_r', 'boot_mesh', 'bonnet_mesh', 'wing_lf', 'wing_rf')]), .007); T = cKDTree(o); s.fit = {}
        for name, (y0, y1) in s.AREA.items():
            v = s.first(q, name); m = (v[:, 1] > y0) & (v[:, 1] < y1); v, vn = v[m], qn[m]; mid = np.array([0, (v[:, 1].min() + v[:, 1].max()) / 2, .1]); size = np.array([.95, np.ptp(v[:, 1]) / 2, .35]); C = np.zeros((len(s.E), 3)); now = v
            for k in range(40):
                d, i = T.query(now); g = (d < max(.012, .06 * .92 ** k)) & ((vn * on[i]).sum(1) > .75); n = on[i][g]; w = o[i][g] - v[g]; X = s.basis(v[g], mid, size); A = np.concatenate([X[a] * n[:, a:a + 1] for a in range(3)], 1); r = (w * n).sum(1); ridge = np.sqrt(len(r)) * np.tile([.03 if sum(e) == 0 else .12 for e in s.E], 3); c, *_ = np.linalg.lstsq(np.r_[A, np.diag(ridge)], np.r_[r, np.zeros(len(ridge))], rcond=None); C = c.reshape(3, -1).T; now = v + s.shift(v, C, mid, size)          # along the skin's normal only, so it may slide
            s.fit[name] = C, mid, size; d, i = T.query(now); g = (vn * on[i]).sum(1) > .75; e = np.abs(((now - o[i]) * on[i]).sum(1))[g]; print('%s: its skin off ours, median %.1f mm, 80%% %.1f mm; moved by up to %.0f mm' % (name, 1000 * np.median(e), 1000 * np.percentile(e, 80), 1000 * np.linalg.norm(now - v, axis=1).max()))
    def basis(s, v, mid, size): u = (v - mid) / size; odd = lambda a: [(e[0] % 2 == 1) == (a == 0) for e in s.E]; F = np.stack([u[:, 0] ** i * u[:, 1] ** j * u[:, 2] ** k for i, j, k in s.E], 1); return [F * odd(a) for a in range(3)]
    def shift(s, v, C, mid, size): X = s.basis(v, mid, size); return np.stack([X[a] @ C[:, a] for a in range(3)], 1)
    def first(s, v, area):
        """size and place, and its wheels onto ours: 2.72 m apart there, 2.70 here"""
        v = v * s.s + s.t; y = v[:, 1]; v = v.copy(); v[:, 0] -= s.off if hasattr(s, 'off') else 0; v[:, 1] = y + .021 if area == 'front' else y + .047 if area == 'rear' else -1.333 + (y + 1.380) * (1.363 + 1.333) / (1.342 + 1.380); return v
    def __call__(s, tri, area=None):
        """area None: only size and place"""
        v = turn(tri).reshape(-1, 3)
        if area is None: v = v * s.s + s.t; v[:, 1] += np.where(v[:, 1] > 0, .021, .047); return v.reshape(-1, 3, 3)
        v = s.first(v, area); return (v + s.shift(v, *s.fit[area])).reshape(-1, 3, 3)
def rim(t):
    """the open edges of a shape: middle of each edge that only one triangle has"""
    q = np.round(t.reshape(-1, 3) * 1e5).astype(np.int64); _, i = np.unique(q, axis=0, return_inverse=True); i = i.reshape(-1, 3); e = np.sort(np.concatenate([i[:, [0, 1]], i[:, [1, 2]], i[:, [2, 0]]]), 1); m = np.concatenate([(t[:, 0] + t[:, 1]) / 2, (t[:, 1] + t[:, 2]) / 2, (t[:, 2] + t[:, 0]) / 2]); _, j, c = np.unique(e, axis=0, return_inverse=True, return_counts=True); return m[c[j.reshape(-1)] == 1]
def outer(t, slices=140):
    """the outline of a panel seen from above, around its middle"""
    v = t.reshape(-1, 3); c = (v.min(0) + v.max(0)) / 2; a = np.arctan2(v[:, 1] - c[1], v[:, 0] - c[0]); d = np.linalg.norm(v[:, :2] - c[:2], axis=1); k = ((a + np.pi) / (2 * np.pi) * slices).astype(int) % slices; o = []
    for j in range(slices):
        m = np.flatnonzero(k == j)
        if len(m): o.append(v[m[d[m].argmax()]])
    return np.array(o)
def lay_panel(ts, lead, ours, far=.06, name='', deg=3):
    """whole panels ts laid into the place of ours: one smooth curved move (powers of x and y up to deg, the same on both sides), found from the outline of 'lead' only. No local bends: they show as waves in the paint"""
    b = outer(ours, 200); fine = np.concatenate([b + (np.roll(b, -1, 0) - b) * f for f in np.linspace(0, .9, 10)]); T = cKDTree(fine); c, h = (b.min(0) + b.max(0)) / 2, np.ptp(b, axis=0) / 2 + 1e-9; c[0] = 0; E = [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]
    def basis(v, odd): x, y = (v[:, 0] / h[0]), (v[:, 1] - c[1]) / h[1]; return np.stack([x ** i * y ** j for i, j in E if i % 2 == odd], 1)
    m = lead.reshape(-1, 3)[:, 0]; ts = [t - [(m.min() + m.max()) / 2, 0, 0] for t in ts]; lead = lead - [(m.min() + m.max()) / 2, 0, 0]          # its middle on ours: the model is a centimetre off
    a0 = outer(lead, 200); a0 = np.r_[a0, a0 * [-1, 1, 1]]; now = a0.copy(); m0 = np.ones(len(a0), bool)
    for k in range(40):
        d, i = T.query(now); m = d < max(far * .92 ** k, .012); C = []
        for ax in range(3): X = basis(a0[m], 1 if ax == 0 else 0); C.append(np.linalg.lstsq(np.r_[X, np.eye(X.shape[1]) * .25], np.r_[(fine[i][m] - a0[m])[:, ax], np.zeros(X.shape[1])], rcond=None)[0])
        g = lambda v: v + np.stack([basis(v, 1 if ax == 0 else 0) @ C[ax] for ax in range(3)], 1); now = g(a0)
    d, _ = T.query(now); print('%s: edge off ours, median %.1f mm, 90%% %.1f mm' % (name, 1000 * np.median(d), 1000 * np.percentile(d, 90))); return [g(t.reshape(-1, 3)).reshape(t.shape) for t in ts]
def normals(t, old=None, sharp=40.):
    """smooth normals, sharp edges kept"""
    f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); a = np.linalg.norm(f, axis=1); n = f / (a[:, None] + 1e-15); _, i = np.unique(np.round(t.reshape(-1, 3) * 1e5).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1); o = np.argsort(i, kind='stable'); at = np.flatnonzero(np.diff(np.r_[-1, i[o]])); out = np.empty((len(i), 3)); c = np.cos(np.radians(sharp)); fi = o // 3
    for a0, a1 in zip(at, np.r_[at[1:], len(o)]): g = fi[a0:a1]; N = n[g]; M = (N @ N.T > c) * a[g][None]; out[o[a0:a1]] = M @ N
    return (out / (np.linalg.norm(out, axis=1)[:, None] + 1e-15)).reshape(-1, 3, 3)
def part(t, kind, surf, tag): t = t[np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-10]; return dict(kind=kind, surf=surf, pos=t.reshape(-1, 3), nrm=normals(t).reshape(-1, 3), tris=np.arange(3 * len(t)).reshape(-1, 3), tag=tag)
def calm(p, reach=.022, sharp=35., turns=3):
    """the model's glossy skins are lumpy, and the light broke up on them (the author: a weird texture). Normals averaged over the skin around, only with those that point nearly the same way, so real edges stay. Only for the front: on the arches, whose shading was clean, it made waves"""
    q, i = np.unique(np.round(np.c_[p['pos'] * 5e3, p['nrm'] * 8]).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1); m = len(q); at = np.zeros((m, 3)); n = np.zeros((m, 3)); w = np.zeros(m); t = p['pos'][p['tris']]; a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    at[i] = p['pos']; np.add.at(n, i, p['nrm']); np.add.at(w, i[p['tris']].ravel(), np.repeat(a, 3)); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15; pr = cKDTree(at).query_pairs(reach, output_type='ndarray'); c = np.cos(np.radians(sharp)); first = n.copy()
    for _ in range(turns):
        k = (n[pr[:, 0]] * n[pr[:, 1]]).sum(1) > c; A, B = pr[k].T; g = 1 - np.linalg.norm(at[A] - at[B], axis=1) / reach; s = n * w[:, None]; np.add.at(s, A, n[B] * (w[B] * g)[:, None]); np.add.at(s, B, n[A] * (w[A] * g)[:, None]); n = s / (np.linalg.norm(s, axis=1)[:, None] + 1e-15)
    bad = (n * first).sum(1) < .7; n[bad] = first[bad]; return dict(p, nrm=n[i])
def small_holes(t, most=.25):
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    p, e = seam_fit.rim(t); l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(p), len(p))), False)[1][e[:, 0]]; L = np.bincount(l, np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1)); print('   small holes of the stock skin: %d' % ((L > 0) & (L < most)).sum()); return p[e[L[l] < most]].reshape(-1, 3)
def light(t, n, P, bone):
    """the model's painted skin is coarse and its reflections broke up: where it lies on our bumper it is lit like ours"""
    p = calm(dict(kind='paint', surf='00', pos=t.reshape(-1, 3), nrm=n.reshape(-1, 3), tris=np.arange(3 * len(t)).reshape(-1, 3), tag='lit'), reach=.03, turns=3); O = [q for q in P if q['bone'] == bone and q['kind'] == 'paint']; at, no = [], []
    for q in O:
        a, b = q['pos'][q['tris']].astype(float), q['nrm'][q['tris']].astype(float); k = 6
        for i in range(k + 1):
            for j in range(k + 1 - i): w = np.array([i, j, k - i - j]) / k; at.append(np.einsum('j,ijk->ik', w, a)); no.append(np.einsum('j,ijk->ik', w, b))
    at, no = np.concatenate(at), np.concatenate(no); no /= np.linalg.norm(no, axis=1)[:, None] + 1e-12; q = small_holes(np.concatenate([q['pos'][q['tris']].astype(float) for q in O]))
    if len(q): far = cKDTree(q).query(at)[0] > .022; at, no = at[far], no[far]          # the rims of its parking sensors showed as dents
    d, i = cKDTree(at).query(p['pos'], k=90); near = no[i]; g = ((near * p['nrm'][:, None]).sum(2) > .9) / (d + .008); s = (near * g[..., None]).sum(1); L = np.linalg.norm(s, axis=1); s /= L[:, None] + 1e-12; w = np.clip((.022 - d[:, 0]) / .014, 0, 1) * (L > 0); w = (w * w * (3 - 2 * w))[:, None]; n = p['nrm'] * (1 - w) + s * w; print('%s: %d triangles, %.0f %% lit like ours' % (bone, len(t), 100 * w.mean())); return calm(dict(p, nrm=n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12)), reach=.03, turns=2)
def stock_edge(skin, P, bone, line, W=.03, more=(), slim=None):
    """the outer 3 cm along a seam are the stock panel's own triangles, folded lip and all, so the gap is the stock one exactly (bending the model's edge onto the line left peaks: the author saw them).
    The model's skin runs into the stock surface before that. -> pieces. more: other pieces of the model, only cut back from the seam"""
    class L:          # slim: how many times narrower the strip is at each point of the line (beside the lamps there is no room)
        T = cKDTree(np.r_[line, line * [-1, 1, 1]]); by = np.tile(np.ones(len(line)) if slim is None else slim, 2)
        def query(q): d, i = L.T.query(q); return d * L.by[i], i
    far = lambda t: L.query(t.reshape(-1, 3))[0].reshape(t.shape[:-1]); out = []; at, no = [], []
    for q in P:
        if q['bone'] != bone or q['kind'] not in ('paint', 'trim'): continue
        t, n = seam_fit.fine(q['pos'][q['tris']].astype(float), q['nrm'][q['tris']].astype(float), .01); m = far(t).min(1) < W
        if m.any(): out.append(dict(kind=q['kind'], surf=q['surf'], pos=t[m].reshape(-1, 3), nrm=n[m].reshape(-1, 3), tris=np.arange(3 * int(m.sum())).reshape(-1, 3), tag='stock'))
        if q['kind'] == 'paint': a = seam_fit.fine(t, n, .006); g = far(a[0]).min(1) < 6 * W; at.append(a[0][g].reshape(-1, 3)); no.append(a[1][g].reshape(-1, 3))
    at, no = np.concatenate(at), np.concatenate(no); no /= np.linalg.norm(no, axis=1)[:, None] + 1e-12; T = cKDTree(at)
    v, n = skin['pos'].astype(float), skin['nrm'].astype(float); s = L.query(v)[0]; v0 = v.copy(); top = n[:, 2] > 0 if more else np.ones(len(n), bool); near = np.flatnonzero((s < 5 * W) & top); d, i = T.query(v[near], k=60); ok = (no[i] * n[near][:, None]).sum(2) > .55; up = np.where(ok & (d < .03), ((at[i] - v[near][:, None]) * no[i]).sum(2), -9); b = np.where(up > up.max(1)[:, None] - .002, d, 9).argmin(1); k = i[np.arange(len(i)), b]; w = np.clip((5 * W - s[near]) / (3 * W), 0, 1) * ok.any(1) * (np.where(ok, d, 9).min(1) < .03); w = w * np.clip((.016 - abs(((v[near] - at[k]) * no[k]).sum(1))) / .006, 0, 1) if not more else w; w = (w * w * (3 - 2 * w))[:, None]          # another panel's surface isn't ours to follow
    # of the stock's layers the outermost: another one lies 1 cm under its skin
    off = ((v[near] - at[k]) * no[k]).sum(1)[:, None]; v[near] -= off * no[k] * w; n[near] = n[near] * (1 - w) + no[k] * w; n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12; t = skin['tris']; full = w[:, 0] > .99; print('   %s: moved onto the stock skin by %.1f mm (half), %.1f at most' % (bone, *(1e3 * f(abs(off[full])) for f in (np.median, np.max))))
    if more:          # what lies under the skin goes along with it: left behind, the liner came through
        F = cKDTree(v0[top]); by = (v - v0)[top]; along_ = lambda q: (lambda d, i: q + (by[i] * (1 / (d + 1e-4))[..., None]).sum(1) / (1 / (d + 1e-4)).sum(1)[:, None] * np.clip(2 - d[:, :1] / .04, 0, 1))(*F.query(q, k=6)); v[~top] = along_(v0[~top]); more = [dict(q, pos=along_(q['pos'].astype(float)) - [0, 0, .003 if q['surf'] == '09' else 0]) for q in more]
    if more: v[n[:, 2] < -.5, 2] -= .003          # the model's hood has no thickness: its underside lay in the skin and came through as dark specks
    s2 = L.query(v)[0]; v = v - n * (.0006 * np.clip((W + .035 - s2) / .023, 0, 1) * (top if more else 1))[:, None]          # a hair under the stock strip where both lie over each other: thinned apart they showed flecks
    keep = L.query(v)[0][t].max(1) > W;          # both reach over the join, on the same surface
    out.append(dict(skin, pos=v, nrm=n, tris=t[keep]))
    return out + [dict(q, tris=q['tris'][L.query(q['pos'])[0][q['tris']].min(1) > W + .004]) for q in more]
# surfaces the mod shop recolours: "front bumper" also for skirts and arches, which have no finish of their own on sale; the rest as on the car (sl63_finish.py)
FRONT_C, REAR_C, BLADE, TIPS, TRIM = '02', '03', '71', '11', '0c'
def front_finish(t, frame):
    """splitter, blades and intakes: the front bumper's finish. The grille's frame and slats too (the author, build 21; before they were trim). Sensors, the emblem and the mesh below: plain black"""
    k = shells(t); n = k.max() + 1; lo, hi = np.full((n, 3), 9.), np.full((n, 3), -9.); np.minimum.at(lo, k, t.min(1)); np.maximum.at(hi, k, t.max(1)); mid = (lo + hi) / 2; c = np.bincount(k); inside = (hi[:, 1] > 2.13) & (np.maximum(abs(lo[:, 0]), abs(hi[:, 0])) < .64) & (lo[:, 2] > .0); wide = np.maximum(abs(lo[:, 0]), abs(hi[:, 0])); mesh = (wide < .53) & (hi[:, 2] < .06) & (lo[:, 2] > -.225) & (hi[:, 1] < 2.22); emblem = (abs(mid[:, 0]) < .02) & (wide < .115) & (lo[:, 2] > .0); small = inside & (np.ptp(np.stack([lo, hi]), 0).max(1) < .06) | mesh | emblem; g = (inside & ~small)[k]; s = small[k]; print('   front: %d triangles in its finish, %d trim, %d plain' % ((~g & ~s).sum(), g.sum() + len(frame), s.sum()))
    return [calm(part(t[~g & ~s], 'trim', FRONT_C, 'kit')), calm(part(np.concatenate([t[g], frame]), 'trim', FRONT_C, 'kit'))] + ([part(t[s], 'trim', '09', 'kit')] if s.any() else [])
def plug(t, most=.09):
    """small holes of the model's skins closed: paint showed red through one in the carbon frame"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    p, e = seam_fit.rim(t); l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(p), len(p))), False)[1][e[:, 0]]; T = cKDTree(t.mean(1)); f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); add = []
    for j in np.unique(l):
        q = p[e[l == j]]; deg = np.unique(e[l == j], return_counts=True)[1]
        if len(q) < 3 or (deg != 2).any() or np.linalg.norm(q[:, 0] - q[:, 1], axis=1).sum() > most: continue
        m = q.reshape(-1, 3).mean(0); want = f[T.query(m, k=8)[1]].sum(0)
        for a, b in q: x = np.array([a, b, m]); add.append(x if np.cross(b - a, m - a) @ want > 0 else x[::-1])
    print('   %d triangles in small holes' % len(add)); return np.concatenate([t, np.array(add)]) if add else t
def upright(p):
    """no corner lit from behind its own triangle: such a one is a black dot"""
    t = p['pos'][p['tris']].astype(float); f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); L = np.linalg.norm(f, axis=1); f /= L[:, None] + 1e-15; n = p['nrm'][p['tris']].astype(float); bad = ((n * f[:, None]).sum(2) < .15) | ~np.isfinite(n).all(2); n[bad] = np.repeat(f[:, None], 3, 1)[bad]; k = L > 1e-10; return dict(p, pos=t[k].reshape(-1, 3), nrm=n[k].reshape(-1, 3), tris=np.arange(3 * int(k.sum())).reshape(-1, 3))
def facing(t):
    """single triangles the model has the wrong way round, turned like those beside them"""
    f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); f /= np.linalg.norm(f, axis=1)[:, None] + 1e-15; c = t.mean(1); d, i = cKDTree(c).query(c, k=9); i = i[:, 1:]; flat = abs(((c[i] - c[:, None]) * f[:, None]).sum(2)) < .0015; other = ((f[i] * f[:, None]).sum(2) < -.7) & flat; same = ((f[i] * f[:, None]).sum(2) > .7) & flat; bad = (other.sum(1) >= 3) & (same.sum(1) <= 1); print('   %d triangles turned round' % bad.sum()); t = t.copy(); t[bad] = t[bad][:, ::-1]; return t
def stock_middle(p, P, bone, carbon, X=.42, B=.08):
    """in the car's middle the model's rear skin is the stock panel to 3 mm, but its fold above the plate is ragged: there the stock panel's own triangles, with the plate's recess, and a ledge from it to the kit's diffuser, which lies further out"""
    O = [q for q in P if q['bone'] == bone and q['kind'] == 'paint']; st = np.concatenate([q['pos'][q['tris']].astype(float) for q in O]); sn = np.concatenate([q['nrm'][q['tris']].astype(float) for q in O]); ft, fn = seam_fit.fine(st, sn, .005); m = abs(ft[..., 0]).min(1) < X + B + .03; ft, fn = ft[m], fn[m]; ff = np.cross(ft[:, 1] - ft[:, 0], ft[:, 2] - ft[:, 0]); ff /= np.linalg.norm(ff, axis=1)[:, None] + 1e-15; T = cKDTree(ft.mean(1)); fm = fn.sum(1); fm /= np.linalg.norm(fm, axis=1)[:, None] + 1e-15
    t = p['pos'][p['tris']].astype(float); n = p['nrm'][p['tris']].astype(float); f = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); f /= np.linalg.norm(f, axis=1)[:, None] + 1e-15; v = t.reshape(-1, 3); way = np.repeat(f, 3, 0); u, k = np.unique(np.round(v * 1e5), axis=0, return_inverse=True); k = k.reshape(-1)
    d, i = T.query(v, k=30); ok = ((ff[i] * way[:, None]).sum(2) > .8) & (d < .014); j = i[np.arange(len(v)), np.where(ok, d, 9).argmin(1)]; off = ((v - ft[j, 0]) * ff[j]).sum(1); w = ok.any(1) * np.clip((.012 - abs(off)) / .005, 0, 1) * np.clip((X + B - abs(v[:, 0])) / B, 0, 1); w = w * w * (3 - 2 * w)
    c = np.bincount(k); by = np.stack([np.bincount(k, -off * ff[j, a] * w) for a in range(3)], 1) / c[:, None]; low = np.full(len(c), 9.); np.minimum.at(low, k, w); v2 = v + by[k]; nn = n.reshape(-1, 3) * (1 - w[:, None]) + fm[j] * w[:, None]; nn /= np.linalg.norm(nn, axis=1)[:, None] + 1e-12
    full = abs(t[..., 0]).max(1) < X; v2 = v2 - nn * (.0006 * (w > .9) * (abs(v[:, 0]) < X + .02))[:, None]; keep = ~full
    a, b = seam_fit.fine(st, sn, .012); take = abs(a[..., 0]).min(1) < X + .004; more = []
    for q in P:
        if q['bone'] != bone or q['kind'] != 'trim': continue
        h, hn = q['pos'][q['tris']].astype(float), q['nrm'][q['tris']]; g = (abs(h[..., 0]).max(1) < X) & (h[..., 2].min(1) > .075)
        if g.any(): more.append(dict(kind='trim', surf=q['surf'], pos=h[g].reshape(-1, 3), nrm=hn[g].reshape(-1, 3), tris=np.arange(3 * int(g.sum())).reshape(-1, 3), tag='stock'))
    c, cn = dense(carbon, .002); xs = np.linspace(-.40, .40, 81); wall, wn = dense(a[take], .003); row = []
    for x in xs:
        g = (abs(c[:, 0] - x) < .006) & (c[:, 1] < -2.30) & (c[:, 2] > .0) & (c[:, 2] < .13); 
        if not g.any(): row.append(None); continue
        top = c[g][:, 2].max(); y = c[g][c[g][:, 2] > top - .004][:, 1].max(); h = (abs(wall[:, 0] - x) < .006) & (abs(wall[:, 2] - top) < .008) & (wn[:, 1] < -.6); row.append((x, y - .001, wall[h][:, 1].max() + .004 if h.any() else y, top - .0015))
    ledge = [t_ for l, m_ in zip(row, row[1:]) if l and m_ and max(l[2] - l[1], m_[2] - m_[1]) > .001 for t_ in ([(l[0], l[1], l[3]), (m_[0], m_[1], m_[3]), (m_[0], m_[2], m_[3])], [(l[0], l[1], l[3]), (m_[0], m_[2], m_[3]), (l[0], l[2], l[3])])]; ledge = np.array(ledge); print('   stock middle: %d triangles for %d of the model, %d pieces of trim, ledge up to %.0f mm deep' % (take.sum(), full.sum(), len(more), 1e3 * max(l[2] - l[1] for l in row if l)))
    more.append(part(ledge, 'trim', '09', 'inside'))
    one = lambda t_, n_, tag: dict(p, pos=t_.reshape(-1, 3), nrm=n_.reshape(-1, 3), tris=np.arange(3 * len(t_)).reshape(-1, 3), tag=tag); return [one(v2.reshape(-1, 3, 3)[keep], nn.reshape(-1, 3, 3)[keep], 'lit'), one(a[take], b[take], 'stock')] + more
def behind(t):
    """a dark wall a little inside a side vent, larger than it"""
    o = []
    for s in (-1, 1): v = t[t[..., 0].mean(1) * s > 0].reshape(-1, 3); lo, hi = v.min(0) - .025, v.max(0) + .025; a, b = min(abs(v[v[:, 1] < v[:, 1].mean(), 0])), min(abs(v[v[:, 1] >= v[:, 1].mean(), 0])); q = np.array([[s * (a - .03), lo[1], lo[2]], [s * (b - .03), hi[1], lo[2]], [s * (b - .03), hi[1], hi[2]], [s * (a - .03), lo[1], hi[2]]]); w = np.array([q[[0, 1, 2]], q[[0, 2, 3]]]); f = np.cross(w[0, 1] - w[0, 0], w[0, 2] - w[0, 0])[0] * s; o.append(w if f > 0 else w[:, ::-1])
    return np.concatenate(o)
def backing(P, box=((.42, .80), (-.24, .10)), G=.004):
    """dark cells where one looks straight through the front between its pieces (from ahead), a little behind what is around them"""
    from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, minimum_filter
    v, n = (np.concatenate(x) for x in zip(*(dense(p['pos'][p['tris']].astype(float), .003) for p in P))); v = v[n[:, 1] > -.05]; F = np.full((550, 225), -9.); i, j = np.floor((v[:, 0] + 1.1) / G).astype(int), np.floor((v[:, 2] + .4) / G).astype(int); g = (i >= 0) & (i < 550) & (j >= 0) & (j < 225); np.maximum.at(F, (i[g], j[g]), v[g, 1]); full = binary_closing(F > -9, iterations=1); x, z = (np.arange(550) + .5) * G - 1.1, (np.arange(225) + .5) * G - .4
    hole = binary_fill_holes(binary_closing(full, iterations=12)) & ~full & (np.abs(x) > box[0][0])[:, None] & (np.abs(x) < box[0][1])[:, None] & (z > box[1][0])[None] & (z < box[1][1])[None]; put = binary_dilation(hole, iterations=5); y = minimum_filter(np.where(F > -9, F, 9.), 25) - .012; y[y > 5] = 1.9; y = minimum_filter(y, 9); print('see-through between the front pieces: %.0f cm2, backed by %.0f cm2' % (hole.sum() * G * G * 1e4, put.sum() * G * G * 1e4))
    from scipy.ndimage import gaussian_filter; K = 3; C = put[:549, :225].reshape(183, K, 75, K).any((1, 3)); Y = gaussian_filter(y, 5); T = []; V = lambda a, b: (-1.1 + a * K * G, Y[min(a * K, 549), min(b * K, 224)], -.4 + b * K * G)          # one connected sheet: loose squares fell apart when the part was thinned
    for a, b in np.argwhere(C): T += [[V(a, b), V(a, b + 1), V(a + 1, b + 1)], [V(a, b), V(a + 1, b + 1), V(a + 1, b)]]
    T = np.array(T); f = np.cross(T[0, 1] - T[0, 0], T[0, 2] - T[0, 0]); return T if f[1] > 0 else T[:, ::-1]
def shells(t):
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    _, i = np.unique(np.round(t.reshape(-1, 3) * 5e3).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1, 3); m = i.max() + 1; return connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), (m, m)), False)[1][i[:, 0]]
def clean(t):
    """without the zero-size triangles the export stitched its pieces together with"""
    e = np.linalg.norm(t - np.roll(t, 1, 1), axis=2); a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1); return t[(e.min(1) > 2e-5) & (a > 2e-5 * e.max(1))]
CARBON, MESH, STEEL, BOLT = 'a5', '0a', '0f', '1f'
def pick(t, keep):
    """the shells whose box (lowest, highest corner, number of triangles) passes"""
    k = shells(t); n = k.max() + 1; lo, hi = np.full((n, 3), 9.), np.full((n, 3), -9.); np.minimum.at(lo, k, t.min(1)); np.maximum.at(hi, k, t.max(1)); c = np.bincount(k); ok = np.array([bool(keep(lo[j], hi[j], c[j])) for j in range(n)]); return t[ok[k]]
def grid(t, high, G=.015):
    v, _ = dense(t, .005); i, j = np.floor((v[:, 0] + 1) / G).astype(int), np.floor(v[:, 1] / G).astype(int); F = np.full((134, 160), -9. if high else 9.); k = (i >= 0) & (i < 134) & (j >= 0) & (j < 160); (np.maximum if high else np.minimum).at(F, (i[k], j[k]), v[k, 2]); return F
def dome(ts, engine, room=.008, G=.015):
    """the hood's middle raised, softly from its edges on, until its skin (ts[0]) clears the engine"""
    v = ts[0].reshape(-1, 3); lo, hi = v.min(0), v.max(0); f = lambda q: np.clip(1 - np.abs(q[..., 0] / (.92 * hi[0])) ** 2.6, 0, 1) * np.sin(np.pi * np.clip((q[..., 1] - lo[1]) / (hi[1] - lo[1]), 0, 1)) ** .8; up = 0.
    X, Y = np.meshgrid((np.arange(134) + .5) * G - 1, (np.arange(160) + .5) * G, indexing='ij'); w = f(np.stack([X, Y], -1)); E = grid(engine, True); F = grid(ts[0], False); k = (F < 9) & (E > -9) & (w > .35); need = (E[k] + room - F[k]) / w[k]; up = max(0., float(need.max())); print('dome raised by %.0f mm to clear the engine' % (1000 * up)); assert up < .06
    return [t + np.stack([0 * t[..., 0], 0 * t[..., 0], up * f(t)], -1) for t in ts], E
def mask(t, shrink, G=.004):
    """the outline of a shape seen from ahead or behind, filled, its edge taken in and smoothed: -> function(points) -> inside"""
    from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt, gaussian_filter, map_coordinates
    v, _ = dense(t, .0035); F = np.zeros((550, 225), bool); i, j = np.floor((v[:, 0] + 1.1) / G).astype(int), np.floor((v[:, 2] + .4) / G).astype(int); F[i.clip(0, 549), j.clip(0, 224)] = True; F = binary_fill_holes(binary_closing(F, iterations=5)); d = gaussian_filter((distance_transform_edt(F) - distance_transform_edt(~F)) * G, 3)
    return lambda q: map_coordinates(d, [(q[:, 0] + 1.1) / G - .5, (q[:, 2] + .4) / G - .5], order=1, mode='nearest') > shrink
def shell(P, bone, drop):
    """our own bumper's pieces without the triangles drop(middles, piece) names"""
    o = []; cut = 0
    for p in P:
        if p['bone'] != bone or p['kind'] == 'emit': continue
        v, n = p['pos'][p['tris']].astype(float), p['nrm'][p['tris']].astype(float)
        for _ in range(9):          # triangles the cut runs through are halved until it is a fine line, or it is a saw
            at = np.stack([drop(v[:, a], p) for a in range(3)] + [drop(v.mean(1), p)], 1); e = np.linalg.norm(v - np.roll(v, -1, 1), axis=2); m = (at.any(1) & ~at.all(1)) & (e.max(1) > .004)
            if not m.any(): break
            a = e[m].argmax(1); i = np.arange(len(a)); V, N = v[m], n[m]; A, B, C = V[i, a], V[i, (a + 1) % 3], V[i, (a + 2) % 3]; nA, nB, nC = N[i, a], N[i, (a + 1) % 3], N[i, (a + 2) % 3]; M = (A + B) / 2; nM = nA + nB; nM /= np.linalg.norm(nM, axis=1)[:, None] + 1e-12; v = np.concatenate([v[~m], np.stack([A, M, C], 1), np.stack([M, B, C], 1)]); n = np.concatenate([n[~m], np.stack([nA, nM, nC], 1), np.stack([nM, nB, nC], 1)])
        k = drop(v.mean(1), p); cut += int(k.sum())
        if k.all(): continue
        o.append(dict(kind='paint' if p['kind'] == 'paint' else 'trim', surf='09' if p['kind'] == 'lamp_glass' else p['surf'], pos=v[~k].reshape(-1, 3), nrm=n[~k].reshape(-1, 3), tris=np.arange(3 * int((~k).sum())).reshape(-1, 3), tag='inside' if p['tag'] == 'inside' else 'ours'))
    print('our %s: %d triangles make way' % (bone, cut)); return o
def hood(T, ours): print('hood'); go = seam_fit.hood(T[90], ours); return {i: go(T[i]) for i in (90, 91, 92, 26)}          # its edge on our hood's edge, all the way round
def assemble(T, ours, engine, P):
    """{part: pieces}. Ours keep their painted shells (the model's are lumpy); what the kit brings is carbon"""
    side = lambda s: lambda a, b, n: (a[0] + b[0]) * s > 0
    o = {}; sk = pick(T['side'], lambda a, b, n: a[1] > -1.0 and b[1] < 1.05 and b[2] < -.10)
    # the front is the model's whole bumper, grille and all (the author's idea): cut into ours it had a ragged edge and loose bits. Its seams lie on ours (seam_fit.py)
    at = lambda i: pick(T[i], lambda a, b, n: a[1] > 1.45); skin = pick(at(118), lambda a, b, n: b[2] > .1); print('front bumper'); go = seam_fit.front(skin, ours('bumper_f', 'paint')); n = normals(go(skin), sharp=30.); skin, n = seam_fit.fine(skin, n, .02); skin = seam_fit.on_seams(go(skin), seam_fit.line_of(ours('bumper_f', 'paint'), seam_fit.CORNERS)); ahead = lambda i: (lambda t: t[t.mean(1)[:, 1] > 1.45])(pick(T[i], lambda a, b, n: b[1] > 1.9)); badge = lambda i: pick(T[i], lambda a, b, n: a[1] > 2.1 and b[2] > .2 and max(abs(a[0]), abs(b[0])) < .1); F = {**{i: go(ahead(i)) for i in (116, 117, 120, 121, 122, 129, 130)}, **{i: go(badge(i)) for i in (126, 127)}}
    disc, word = F[116], F[126]; v = word.reshape(-1, 3); c, d = (v.min(0) + v.max(0)) / 2, disc.reshape(-1, 3); m = (d.min(0) + d.max(0)) / 2; k = 1.62 * (d[:, 0].max() - d[:, 0].min()) / 2 / np.ptp(v[:, 0]); g = v - c; tilt = np.array([g[:, 0] * k, np.zeros(len(g)), (g[:, 2] * -0 + g[:, 1] * -1) * k * np.hypot(np.ptp(v[:, 1]), np.ptp(v[:, 2])) / max(np.ptp(v[:, 1]), 1e-6)]).T          # the nose badge's lettering once more, larger, on the grille's emblem, which is a blank disc in the model
    q, _ = dense(disc, .0015); q = q[q[:, 1] > m[1] - .02]; big = tilt + [m[0], 0, m[2]]; _, near = cKDTree(q[:, [0, 2]]).query(big[:, [0, 2]], k=6); big[:, 1] = np.sort(q[near, 1], 1)[:, -1] + .0012; big = big.reshape(-1, 3, 3); print('emblem lettering %.0f x %.0f mm' % tuple(1e3 * np.ptp(big.reshape(-1, 3), 0)[[0, 2]]))
    face = np.cross(big[:, 1] - big[:, 0], big[:, 2] - big[:, 0])[:, 1]; big[face < 0] = big[face < 0][:, ::-1]
    o['front'] = [*stock_edge(light(skin, n, P, 'bumper_f'), P, 'bumper_f', seam_fit.line_of(ours('bumper_f', 'paint'), seam_fit.CORNERS[:2]), slim=np.interp(np.arange(901), [0, 720, 880, 901], [1, 1, 12, 12])[-len(seam_fit.line_of(ours('bumper_f', 'paint'), seam_fit.CORNERS[:2])):]), *front_finish(np.concatenate([plug(F[117]), plug(F[122])]) * [1.0025, 1, 1] + [0, .002, 0], F[130]), part(np.concatenate([F[120], F[129], F[121], F[127], disc]), 'trim', '09', 'kit'), part(np.concatenate([word, big]), 'trim', STEEL, 'word')]
    back = lambda t, z=.30: pick(t, lambda a, b, n: b[1] < -1.60 and b[2] < z); skin = pick(T['skin'], lambda a, b, n: b[1] < -1.4); print('rear bumper'); go = seam_fit.rear(skin, ours('bumper_r', 'paint')); n = normals(go(skin), sharp=30.); skin, n = seam_fit.fine(skin, n, .02); skin = seam_fit.on_seams(go(skin), seam_fit.line_of(ours('bumper_r', 'paint'), seam_fit.REAR))
    o['rear'] = [*stock_middle(light(skin, n, P, 'bumper_r'), P, 'bumper_r', go(np.concatenate([back(T['rear']), back(T[124])])) + [0, -.0015, 0]), part(go(np.concatenate([back(T['rear']), back(T[124])])) + [0, -.0015, 0], 'trim', REAR_C, 'kit'), part(go(T[125]), 'trim', TIPS, 'kit'), part(go(np.concatenate([back(T[123]), back(T['126r']), back(T[113], .2)])), 'trim', '09', 'kit')]
    o['vents'] = [part(go(np.concatenate([T[112], T[133]])), 'trim', MESH, 'kit'), part(behind(go(T[112])), 'trim', MESH, 'inside')]
    T = {**T, **hood(T, ours('bonnet_mesh', 'paint')), **dict(zip((101, 102), lay_panel([T[101], T[102]], T[101], ours('spoiler', 'paint'), name='spoiler', deg=2)))}
    H, E = dome([T[i] for i in (90, 91, 92, 26)], engine); T = {**T, **dict(zip((90, 91, 92), H))}; k = shells(H[3]); fr = H[3][k == np.bincount(k).argmax()]; i, j = (np.clip(np.floor(fr[..., a] / .015 + b).astype(int), 0, n) for a, b, n in ((0, 1 / .015, 133), (1, 0, 159))); T[26] = np.stack([fr[..., 0], fr[..., 1], np.maximum(fr[..., 2], np.where(E[i, j] > -9, E[i, j] + .002, -9))], -1)
    T = {**T, **dict(zip((90, 91, 92, 26), seam_fit.hood_edge([T[i] for i in (90, 91, 92, 26)], ours('bonnet_mesh', 'paint'))))}
    ht, hn = seam_fit.fine(T[90], normals(T[90]), .02); o['hood'] = stock_edge(dict(kind='paint', surf='00', pos=ht.reshape(-1, 3), nrm=hn.reshape(-1, 3), tris=np.arange(3 * len(ht)).reshape(-1, 3), tag='lit'), P, 'bonnet_mesh', np.concatenate([seam_fit.along(x, 1500) for x in seam_fit.outline(ours('bonnet_mesh', 'paint'))]), more=[part(T[91], 'trim', CARBON, 'kit'), part(T[92], 'trim', MESH, 'kit'), part(T[26], 'trim', '09', 'kit')])
    top = np.concatenate([dense(q['pos'][q['tris']].astype(float), .004)[0] for q in o['hood'] if q['kind'] == 'paint' and q['tag'] == 'stock'] + [(lambda t: dense(t[np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2] > 0], .004)[0])(q['pos'][q['tris']].astype(float)) for q in o['hood'] if q['tag'] == 'lit']); T2 = cKDTree(top[:, :2]); liner = o['hood'][-1]; t, n = seam_fit.fine(liner['pos'][liner['tris']].astype(float), liner['nrm'][liner['tris']].astype(float), .03)
    v = t.reshape(-1, 3); d, k = T2.query(v[:, :2], k=30); z = np.where(d < .02, top[k, 2], 9.); hi = z.max(1, where=z < 9, initial=-9); z = np.where(z > hi[:, None] - .012, z, 9.).min(1); v[:, 2] = np.minimum(v[:, 2], z - .006); o['hood'][-1] = dict(liner, pos=v, nrm=normals(v.reshape(-1, 3, 3)).reshape(-1, 3), tris=np.arange(len(v)).reshape(-1, 3))          # the liner stays 4 mm under the skin
    for s, n in ((-1, 'l'), (1, 'r')): o['skirt_' + n] = [part(pick(sk, side(s)), 'trim', FRONT_C, 'kit')]; o['arch_' + n] = [part(np.concatenate([pick(T[i], side(s)) for i in (119, 131)]), 'trim', FRONT_C, 'kit')]
    o['wing'] = [part(T[101], 'trim', BLADE, 'kit'), part(T[102], 'trim', '09', 'kit')]
    o['hood'] = [dict(q, surf='01') if q['kind'] == 'paint' else q for q in o['hood']]; o['vents'] = [dict(q, surf=REAR_C) if q['surf'] == CARBON else q for q in o['vents']]
    for k in ('front', 'rear', 'hood'): o[k] = [upright(q) if q['tag'] in ('lit', 'stock') else q for q in o[k]]
    return o
if __name__ == '__main__':
    R = raw(); P = pickle.load(open(W + 'pkl/parts.pkl', 'rb'))['parts']; B = Bend(R, P); T = {i: clean(B(R[i]['pos'], area)) for area, L in ((None, (90, 91, 92, 26, 101, 102)), ('front', (116, 117, 118, 119, 120, 121, 122, 126, 127, 129, 130)), ('rear', (113, 123, 124, 125, 112, 131, 133))) for i in L}
    T['rear'] = clean(B(R[127]['pos'], 'rear')); T['skin'] = clean(B(R[118]['pos'], 'rear')); T['126r'] = clean(B(R[126]['pos'], 'rear')); T['side'] = clean(B(R[127]['pos'], 'side')); pickle.dump(T, open(W + 'mansory/bent.pkl', 'wb')); ours = lambda b, k: np.concatenate([p['pos'][p['tris']] for p in P if p['bone'] == b and p['kind'] == k]); wreck = pickle.load(open(W + 'pkl/wreck.pkl', 'rb'))['round']; engine = np.concatenate([p['pos'][p['tris']] for p in pickle.load(open(W + 'pkl/wreck.pkl', 'rb'))['parts'] if p['tag'] in ('enginebay', 'engine_block')])
    K = assemble(T, ours, engine, P); pickle.dump(K, open(sys.argv[1], 'wb')); print({k: sum(len(p['tris']) for p in v) for k, v in K.items()})
