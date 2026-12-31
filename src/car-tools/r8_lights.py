"""Lights and the lip above them. Run after r8_surfaces.py, before the model builders.

  python -I r8_lights.py <folder with parts.pkl> <folder with comet7*.zft> <out folder>

1. Headlights: the light strip was cut into daytime light and indicator, first across (dots), then lengthwise. Now all of it is one shape on the joint of the daytime light, and the indicator shines through the same
   joint (r8_joints.py): white by day, orange when it blinks.
2. The third brake light: a lamp of its own (brakelight_m1, see r8_joints.py) with a red lens. It belongs to the Spyder's rear bumper, so bumpers without that lip hide it (make_addon.py).
4. The tail light's light comes from one joint in the middle, as on the Comet with its bar across the car, and it shines through the bodywork: a red line on the bumper under the number plate. Its joint is behind the
   bumper now, where nothing of the car is lit. The shapes don't mind, they bend point by point.
3. The lip of the rear bumper stands up behind the engine lid and had no front: from ahead one looked through it.
"""
import sys, os; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collections, pickle; import numpy as np; from zft import Zft; from r8_joints import rejoint; from r8_kits import blocks; from r8_build import weld, VIRT
def area(T): return np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
def edges(tris):
    """edges with only one triangle"""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]); k = np.sort(e, 1); u, i, c = np.unique(k, axis=0, return_index=True, return_counts=True); return e[i[c == 1]]
def loop(tris):
    """the longest closed line of open edges: point numbers in order"""
    nxt = {a: b for a, b in edges(tris)}; best = []
    while nxt:
        a, b = nxt.popitem(); L = [a]
        while b in nxt: L.append(b); b = nxt.pop(b)
        if len(L) > len(best): best = L
    return best
def dist(P, L):
    """distance of points to a line of points"""
    a, b = L[:-1], L[1:]; d = b - a; t = np.clip(((P[:, None] - a) * d).sum(2) / ((d * d).sum(1) + 1e-18), 0, 1); return np.linalg.norm(P[:, None] - a - t[..., None] * d, axis=2).min(1)
def outward(pos, tris):
    """at every point of the rim: away from the surface, along it"""
    e = edges(tris); n = np.zeros_like(pos); g = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]); np.add.at(n, tris.ravel(), np.repeat(g, 3, 0)); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15; d = pos[e[:, 1]] - pos[e[:, 0]]; w = np.cross(d, n[e[:, 0]] + n[e[:, 1]]); w /= np.linalg.norm(w, axis=1)[:, None] + 1e-15; o = np.zeros_like(pos); np.add.at(o, e.ravel(), np.repeat(w, 2, 0)); return o / (np.linalg.norm(o, axis=1)[:, None] + 1e-15)
def piece(P, N, kind, surf, bone, tag): return weld(dict(kind=kind, surf=surf, bone=bone, pos=P.reshape(-1, 3), nrm=N.reshape(-1, 3), tris=np.arange(3 * len(P)).reshape(-1, 3), tag=tag, w=None))
def path(L, n):
    """n points evenly along a line"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]; t = (np.arange(n) + .5) / n * s[-1]; return np.stack([np.interp(t, s, L[:, k]) for k in range(3)], 1)
def strip(D, ix, side):
    """-> the whole strip as one piece, the line of light along its middle"""
    m = np.array([1. if side == 'l' else -1., 1, 1]); old = [p for p in D if p['tag'] == 'r8_headlight_' + side.upper() and p['kind'] == 'emit' and p['bone'] in (ix['drlight_%sf' % side], ix['indicator_%sf' % side])]
    T = np.concatenate([p['pos'][p['tris']] for p in old]) * m; N = np.concatenate([p['nrm'][p['tris']] for p in old]); b = blocks(np.round(T, 5)); band = b == np.bincount(b, area(T)).argmax()
    f = np.array([-.55, .72, .42]); f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); u = np.cross(r, f); flat = lambda P: np.stack([P @ r, P @ u], -1)
    B = T[band]; g = np.cross(B[:, 1] - B[:, 0], B[:, 2] - B[:, 0]) * (1 if side == 'l' else -1); g /= np.linalg.norm(g, axis=1)[:, None] + 1e-15; front = g @ f > .8; key, first, inv = np.unique(np.round(B[front].reshape(-1, 3) * 2e4).astype(np.int64), axis=0, return_index=True, return_inverse=True); q = B[front].reshape(-1, 3)[first]; t = inv.reshape(-1, 3); t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    L = loop(t); P3 = q[L]; P2 = flat(P3); i, j = (np.linalg.norm(P2 - c, axis=1).argmin() for c in ((.892, -.6535), (.429, -.672))); way = lambda a, b: np.r_[a:b + 1] if a <= b else np.r_[a:len(L), 0:b + 1]; one, two = way(i, j), way(j, i); top = one if P2[one, 1].max() > P2[two, 1].max() + 1e-6 else two; low = two if top is one else one; assert P2[top, 1].max() > -.5805 and len(top) > 8 and len(low) > 8, 'the edges of the light strip are not where they were'
    start = lambda k: P3[k] if np.linalg.norm(P2[k][0] - [.892, -.6535]) < .02 else P3[k][::-1]; a, c = path(start(top), 48), path(start(low), 48); near = c[[np.linalg.norm(c - x, axis=1).argmin() for x in a]]; print('light strip %s: %.0f cm2 in one piece, %d triangles' % (side, area(T).sum() * 1e4, len(T)))
    return piece(T * m, N, 'emit', 'ff', ix['drlight_%sf' % side], 'r8_headlight_' + side.upper()), path((a + near) / 2, 12) * m
TAIL = -2.31          # metres. The furthest rear bumper (widebody) ends at -2.291. make_addon.py has the lamp's place for far away there too
def main():
    src, comet, out = sys.argv[1:4]; CAR = pickle.load(open(src + '/parts.pkl', 'rb')); D = CAR['parts']; z = Zft(comet + '/comet7_hi.zft', VIRT['_hi']); rejoint(z); ix = {b['name']: b['i'] for b in z.bones}; paths = {}
    assert not any(isinstance(p['bone'], (int, np.integer)) and p['bone'] in (ix['brakelight_m1'], ix['brake_m1_gls']) for p in D), 'these joints were free'
    # 1. headlights
    for s in 'lr':
        new, line = strip(D, ix, s); paths['drlight_%sf' % s] = paths['indicator_%sf' % s] = line; gone = (ix['drlight_%sf' % s], ix['indicator_%sf' % s]); D = [p for p in D if not (p['kind'] == 'emit' and not isinstance(p['bone'], np.ndarray) and p['bone'] in gone)]
        for p in D:
            if not isinstance(p['bone'], np.ndarray) and p['bone'] in gone: assert p['tag'] == 'inside'; p['bone'] = ix['headlightcase_%sf' % s]          # their black backs belong to the housing
        D.append(new)
    # 2. third brake light
    bar = [p for p in D if p['tag'] == 'r8_rear_bumper_stock_spyder' and p['kind'] == 'emit']; assert len(bar) == 2 and sum(len(p['tris']) for p in bar) == 64; T = np.concatenate([p['pos'][p['tris']] for p in bar]); N = np.concatenate([p['nrm'][p['tris']] for p in bar]); box = T.reshape(-1, 3)
    for p in D:
        if p['tag'] == 'inside' and not isinstance(p['bone'], np.ndarray) and p['bone'] in (ix['brakelight_l'], ix['brakelight_r']): c = p['pos'][p['tris']].mean(1); assert (c[:, 2] > .40).all(); p['tris'] = p['tris'][:0]          # the lip gets a front of its own below
    D = [p for p in D if len(p['tris']) and not any(p is q for q in bar)]; lens = piece(T, N, 'lglass', (14, 5), ix['brake_m1_gls'], 'brakelight_m1')
    lens['pos'] = lens['pos'] + lens['nrm'] * .0012 + outward(lens['pos'], lens['tris']) * .0008; D += [piece(T, N, 'emit', 'ff', ix['brakelight_m1'], 'brakelight_m1'), lens]
    o = box[np.argsort(box[:, 0])]; hi = o[:, 2] > np.interp(o[:, 0], [-.323, 0, .323], [(o[k, 2].max() + o[k, 2].min()) / 2 for k in (o[:, 0] < -.29, np.abs(o[:, 0]) < .03, o[:, 0] > .29)]); mc = lambda v: np.array([np.mean([np.interp(v, o[k, 0], o[k, c]) for k in (hi, ~hi)]) for c in (1, 2)]); x = np.linspace(-.31, .31, 13); x = (x[1:] + x[:-1]) / 2; paths['brakelight_m1'] = np.array([[v, *mc(v)] for v in x]); CAR['to']['brakelight_m1'] = np.array([0, *mc(0.)])
    # 3. the lip's front: the lip and the light in it once more, 3 mm further in, turned round, and a narrow rim along the top
    lip = [p for p in D if p['tag'] == 'r8_rear_bumper_stock_spyder' and p['kind'] == 'paint']; T0 = np.concatenate([p['pos'][p['tris']] for p in lip]); N0 = np.concatenate([p['nrm'][p['tris']] for p in lip]); k = (T0[:, :, 2].max(1) > .392) & (np.abs(T0[:, :, 0]).max(1) < .62) & (T0[:, :, 1].max(1) < -1.98); T1, N1 = np.concatenate([T0[k], T]), np.concatenate([N0[k], N]); g = np.cross(T1[:, 1] - T1[:, 0], T1[:, 2] - T1[:, 0])
    key, first, inv = np.unique(np.round(T1.reshape(-1, 3) * 1e4).astype(np.int64), axis=0, return_index=True, return_inverse=True); q = T1.reshape(-1, 3)[first]; t = inv.reshape(-1, 3); n = np.zeros_like(q); np.add.at(n, t.ravel(), np.repeat(g, 3, 0)); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15; ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]); t = t[ok]; inner = q - n * .003; e = edges(t); up = q[e].mean(1)
    w = np.array([(i, j, 60 - i - j) for i in range(61) for j in range(61 - i)]) / 60; c = np.einsum('wk,tkc->twc', w, T1).reshape(-1, 3); hill = np.full(260, -9.); np.maximum.at(hill, ((c[:, 0] + .65) / .005).astype(int), c[:, 2]); full = np.flatnonzero(hill > -1); crest = np.interp(up[:, 0], full * .005 - .6475, hill[full]); e = e[(up[:, 2] > crest - .003) & (np.abs(up[:, 0]) < .537)]; front = dict(kind='paint', surf='00', bone=ix['bumper_r'], pos=inner, nrm=-n, tris=t[:, ::-1], tag='lip_front', w=None); a, b = e[:, 0], e[:, 1]; quad = np.concatenate([np.stack([q[b], q[a], inner[a]], 1), np.stack([q[b], inner[a], inner[b]], 1)]); m = np.cross(quad[:, 1] - quad[:, 0], quad[:, 2] - quad[:, 0]); m /= np.linalg.norm(m, axis=1)[:, None] + 1e-15
    away = outward(q, t); good = ((m * np.tile(away[a] + away[b], (2, 1))).sum(1) > 0) | (area(quad) < 1e-8); print('rim:', len(e), 'edges;', [(q[a[i % len(e)]].round(3).tolist(), q[b[i % len(e)]].round(3).tolist()) for i in np.flatnonzero(~good)]); assert len(e) >= 8 and good.all(), 'the rim is inside out'; D += [weld(front), piece(quad, np.repeat(m[:, None], 3, 1), 'paint', '00', ix['bumper_r'], 'lip_front')]; print('lip: %d triangles in front, %d along the top, x %.3f to %.3f, z %.3f to %.3f' % (len(t), len(quad), *q[:, 0][[q[:, 0].argmin(), q[:, 0].argmax()]], q[:, 2].min(), q[:, 2].max()))
    # places of the joints. The housing's is where the game asks how far the lamp was pushed: in the middle of the lamp, everything else in it goes along
    for s in 'lr': case = np.concatenate([p['pos'][p['tris']].reshape(-1, 3) for p in D if p['kind'] == 'lamp' and p['bone'] == ix['headlightcase_%sf' % s]]); CAR['to']['headlightcase_%sf' % s] = (case.min(0) + case.max(0)) / 2; CAR['to']['drlight_%sf' % s] = paths['drlight_%sf' % s].mean(0); del CAR['to']['indicator_%sf' % s]          # the Comet's own indicators stay where they are, without a shape
    CAR['to']['taillight_m'] = np.array([0., TAIL, CAR['to']['taillight_m'][2]])
    print({k: np.round(v, 3).tolist() for k, v in CAR['to'].items() if 'headlight' in k or 'tail' in k or 'drl' in k or k.startswith(('indicator_lf', 'indicator_rf', 'brakelight'))}); CAR['parts'] = D; CAR['paths'] = paths; os.makedirs(out, exist_ok=True); pickle.dump(CAR, open(out + '/parts.pkl', 'wb'))
if __name__ == '__main__': main()
