"""All other versions of the R8 in the BeamNG mod as shapes for mod shop parts. Run after r8_kit.py (the 2023 GT), whose parts.pkl and coupe-parts.pkl it reads.

  python -I r8_kits.py <folder with parts.pkl and coupe-parts.pkl> <folder with the mod's configurations as .pkl> <r8 _hi.zft> <out kits.pkl>

2016, Alpil RSR, Vorsteiner, ABT, widebody, Le Mans; for the hard top only. Bumpers whose grille is a flat picture get a honeycomb of their own, every open shape gets
a back. The Le Mans and the widebody have wider rear sides, which belong to the hard top's body: these are a second and a third hard top (lmh_body, wid_body).
"""
import collections, os, pickle, re, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from scipy.spatial import cKDTree; from zft import Zft; from r8_kit import Place, S, key, lean, pockets, pipes; from r8_build import thin
SURF = dict(r8_plastic='0a', r8_carbon='a5', r8_chrome='1f', r8_chrome2='1f', R8_2016_logo_silver='1f', r8_screws='1f', slot000='08'); DROP = ('r8_bumpersym', 'r8_grillemain', 'r8_badge', 'r8_glass', 'r8_defrostline', 'r8_intcolour')
CONF = dict(y16='audi_r8_2016_spec_1231188', alp='audi_r8_2016_alpil_rsr_bodykit', vor='audi_r8_2016_vorsteiner_kit', abt='audi_r8_2020_abt_sportsline_alt_config', wid='widebody_gt_2023', lmh='ffasfsdas')
SIDES = 'LR'
WANT = dict(y16_front=r'r8_bumper_2016_F$', y16_rear=r'(r8_bumper_2016_R|r8_exhaust_2016)$', y16_skirt=r'r8_sideskirt_2016_[LR]$', alp_front=r'r8_bumper_alpil_2016_F$', alp_rear=r'(r8_bumper_alpil_2016_R|r8_exhaust_2016)$', alp_hood=r'r8_hood_alpil$', alp_wing=r'r8_spoiler_race$',
    vor_front=r'r8_bumper_vorsteiner_F$', vor_rear=r'(r8_bumper_vorsteiner_R|r8_exhaust_2016)$', vor_wing=r'r8_spoiler_vorsteiner$', abt_front=r'r8_bumper_ABT_F$', abt_rear=r'(r8_bumper_ABT_R|r8_exhaust_ABT)$', abt_wing=r'r8_spoiler_perf$',
    wid_lip=r'(r8_lip_F|r8_wide|r8_things)$', wid_rear=r'(r8_bumper_Rwide|r8_exhaust_carbon)$', wid_hood=r'r8_hoodwide$', wid_wing=r'r8_spoiler_large$', wid_cage=r'r8_rollcage_hardtop$', wid_body=r'r8_quarterpanel_[LR]wide$',
    lmh_front=r'r8_bumper_F_lmh$', lmh_rear=r'(r8_bumper_R_lmh|r8_exhaust_lmh)$', lmh_skirt=r'r8_sideskirt_[LR]_lmh$', lmh_hood=r'r8_hood_lmh$', lmh_wing=r'r8_spoiler_lmh$', lmh_body=r'(r8_quarterpanel_[LR]_lmh|r8_tailgate_hardtop_lmh|r8_valance_R_lmh)$')
def trims(surf, pos, nrm, tris, tag): return dict(kind='trim', surf=surf, bone=0, pos=pos, nrm=nrm, tris=tris, tag=tag, w=None)
def blocks(T):
    """which connected piece each triangle belongs to"""
    import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components
    u, i = np.unique(np.round(T.reshape(-1, 3) * 2e4).astype(np.int64), axis=0, return_inverse=True); i = i.reshape(-1, 3); return connected_components(sp.coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), shape=(len(u),) * 2), directed=False)[1][i[:, 0]]
def honeycomb(T, side, wide=.040, high=.024, bar=.0022, deep=.012, back=.035):
    """a real honeycomb where the mod has a flat picture of one: T the picture's triangles, side 1 front, -1 rear. Each edge of a cell is a bar with a front and two sides; a dark wall behind"""
    out = T.mean((0, 1))[1]; P, N, F = [], [], []
    def quad(a, b, c, d, n):          # facing n
        k = len(P); q = [a, b, c, d] if np.dot(np.cross(b - a, c - a), n) > 0 else [a, d, c, b]; P.extend(q); N.extend([n] * 4); F.extend([(k, k + 1, k + 2), (k, k + 2, k + 3)])
    v = T[:, :, [0, 2]]; lo, hi = v.min(1), v.max(1); e0, e1 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]; det = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]; ok = abs(det) > 1e-10; v, lo, hi, e0, e1, det, Y = v[ok], lo[ok], hi[ok], e0[ok], e1[ok], det[ok], T[ok][:, :, 1]
    def height(p):
        """how far out the picture is at x, z; None beside it"""
        i = np.nonzero((lo <= p + 1e-6).all(1) & (hi >= p - 1e-6).all(1))[0]; d = p - v[i, 0]; a = (d[:, 0] * e1[i, 1] - d[:, 1] * e1[i, 0]) / det[i]; b = (e0[i, 0] * d[:, 1] - e0[i, 1] * d[:, 0]) / det[i]; k = (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6)
        if not k.any(): return None
        y = Y[i[k], 0] * (1 - a[k] - b[k]) + Y[i[k], 1] * a[k] + Y[i[k], 2] * b[k]; return (y * side).max() * side
    L, H = v.reshape(-1, 2).min(0), v.reshape(-1, 2).max(0); E = {}
    hexa = np.array([(-.25, .5), (.25, .5), (.5, 0), (.25, -.5), (-.25, -.5), (-.5, 0)]) * (wide, high); nx, nz = int((H[0] - L[0]) / (wide * .75)) + 2, int((H[1] - L[1]) / high) + 2; mid = (L + H) / 2
    for i in range(-nx // 2 - 1, nx // 2 + 2):
        for j in range(-nz // 2 - 1, nz // 2 + 2):
            c = mid + (i * wide * .75, (j + .5 * (i % 2)) * high); q = c + hexa
            for a in range(6): p, r = q[a], q[(a + 1) % 6]; E[tuple(sorted((tuple(np.round(p, 6)), tuple(np.round(r, 6)))))] = 1
    n = 0
    for a, b in E:
        a, b = np.array(a), np.array(b); ya, yb = height(a), height(b)
        if ya is None and yb is None: continue
        if ya is None: a, b, ya, yb = b, a, yb, ya
        if yb is None:                      # runs over the edge: up to the last place inside
            s, t = 0., 1.
            for _ in range(8): m = (s + t) / 2; s, t = (m, t) if height(a + (b - a) * m) is not None else (s, m)
            b = a + (b - a) * s; yb = height(b)
            if yb is None or s < .05: continue
        d = (b - a) / (np.linalg.norm(b - a) + 1e-12); w = np.array((-d[1], d[0])) * bar / 2; pt = lambda p, y, o, z: np.array((p[0] + o[0], y - side * z, p[1] + o[1])); n += 1
        quad(pt(a, ya, w, 0), pt(b, yb, w, 0), pt(b, yb, -w, 0), pt(a, ya, -w, 0), np.array((0, side, 0.))); s3 = np.array((w[0], 0, w[1])) / (bar / 2)
        quad(pt(a, ya, w, 0), pt(b, yb, w, 0), pt(b, yb, w, deep), pt(a, ya, w, deep), s3); quad(pt(a, ya, -w, 0), pt(b, yb, -w, 0), pt(b, yb, -w, deep), pt(a, ya, -w, deep), -s3)
    wall = T.reshape(-1, 3) - (0, side * back, 0); t = np.arange(len(wall)).reshape(-1, 3); f = np.cross(wall[t[:, 1]] - wall[t[:, 0]], wall[t[:, 2]] - wall[t[:, 0]])[:, 1] * side < 0; t[f] = t[f][:, ::-1]
    return [trims('09', np.array(P), np.array(N), np.array(F), 'comb'), trims('0a', wall, np.tile((0, side, 0.), (len(wall), 1)), t, 'comb_wall')], n
def wall(T, side, h=.02, back=.03):
    """a dark wall behind a real honeycomb, cells and all"""
    from scipy.ndimage import binary_closing, distance_transform_edt
    c = T.mean(1); lo = c[:, [0, 2]].min(0) - 3 * h; i = ((c[:, [0, 2]] - lo) / h).astype(int); n = i.max(0) + 4; k = np.zeros(n); y = np.zeros(n); np.add.at(k, (i[:, 0], i[:, 1]), 1); np.add.at(y, (i[:, 0], i[:, 1]), c[:, 1]); m = binary_closing(k > 0, iterations=2) | (k > 0)
    near = distance_transform_edt(k == 0, return_distances=False, return_indices=True); y = (y / np.maximum(k, 1))[near[0], near[1]]; Y = np.pad(y, 1, mode='edge'); Y = (Y[:-1, :-1] + Y[1:, :-1] + Y[:-1, 1:] + Y[1:, 1:]) / 4; P, F = [], []
    for a, b in np.argwhere(m):
        q = [(lo[0] + (a + u) * h, Y[a + u, b + v] - side * back, lo[1] + (b + v) * h) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]; q = q[::-1] if side > 0 else q; o = len(P); P += q; F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    P, F = np.array(P), np.array(F); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])[:, 1] * side < 0; F[f] = F[f][:, ::-1]; return trims('0a', P, np.tile((0, side, 0.), (len(P), 1)), F, 'comb_wall')
# The Le Mans has a rear hub of its own in the mod (r8_hub_R_5_lmh), 10.6 cm further back than all the others, and a front suspension 2 cm lower. Our versions share one set of wheel joints, and the game moves
# wheels only in and out. So its arches are pulled round our wheels: for each direction from the wheel's middle (degrees, 0 to the front, 90 up) where the rim of the opening is, where it goes, and where the change ends (door, lamps, shoulder)
ARCH = dict(front=((1.219, -.077), {0: (.364, .372, .46), 20: (.373, .376, .47), 40: (.396, .378, .49), 60: (.415, .376, .50), 80: (.425, .375, .505), 100: (.429, .375, .505), 120: (.423, .376, .50), 140: (.406, .378, .49), 160: (.380, .378, .44), 180: (.374, .374, .43), 200: (.374, .374, .43), 340: (.370, .374, .46)}),
            rear=((-1.431, -.063), {0: (.319, .388, .82), 20: (.328, .390, .74), 40: (.350, .392, .62), 60: (.378, .394, .56), 80: (.401, .396, .53), 100: (.422, .397, .53), 120: (.433, .398, .54), 140: (.436, .398, .56), 160: (.426, .396, .62), 180: (.425, .394, .74), 200: (.425, .394, .76), 340: (.325, .388, .82)}))
def arches(p, table=None):
    """a piece of the Le Mans with its arches round our wheels; normals follow"""
    def move(v):
        v = v.copy(); g = np.clip((abs(v[:, 0]) - .60) / .20, 0, 1); g = g * g * (3 - 2 * g)
        for (yc, zc), t in (table or ARCH).values():
            d = v[:, 1:] - (yc, zc); q = np.hypot(*d.T); a = np.degrees(np.arctan2(d[:, 1], d[:, 0])); k = np.array(sorted(t)); u = np.r_[k - 360, k, k + 360]; T = np.array([t[i] for i in k]); f = [np.interp(a, u, np.tile(T[:, j], 3)) for j in range(3)]; rim, to, end = f
            x = np.clip((q - rim) / (end - rim), 0, 1); fade = 1 - x * x * (3 - 2 * x); m = (to - rim) * np.where(q < rim, np.clip((q - .2) / (rim - .2), 0, 1), fade) * g * (q < end); up = np.clip((d[:, 1] + .06) / .12, 0, 1); v[:, 1:] += d / np.maximum(q, 1e-9)[:, None] * np.c_[m, m * up * up * (3 - 2 * up)]          # below the wheel's middle only to the front or back: the sill stays straight
        return v
    v = p['pos']; w = move(v); h = 1e-4; J = np.stack([(move(v + e) - move(v - e)) / (2 * h) for e in np.eye(3) * h], 2); n = np.linalg.solve(np.transpose(J, (0, 2, 1)), p['nrm'][:, :, None])[:, :, 0]; n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12; assert (np.linalg.det(J) > .05).all(), 'folded: %.3f' % np.linalg.det(J).min(); return dict(p, pos=w, nrm=n), float(np.linalg.norm(w - v, axis=1).max())
def over_tyre(p, rim=.350, to=.388, end=.48):
    """the underside of the car's own hood, for the Le Mans: its arch edge up and away from the front tyre, which stands 3 cm further out there and rides 1.7 cm higher than at rest"""
    def move(v):
        v = v.copy(); d = v[:, 1:] - (1.219, -.077); q = np.hypot(*d.T); g = np.clip((abs(v[:, 0]) - .55) / .1, 0, 1); n = np.where(q < rim, q + (to - rim) * np.clip((q - .2) / (rim - .2), 0, 1), np.where(q < end, to + (q - rim) * (end - to) / (end - rim), q)); up = np.clip(d[:, 1] / .1, 0, 1)
        v[:, 1:] += d * ((n / np.maximum(q, 1e-9) - 1) * g * up)[:, None]; return v
    return dict(p, pos=move(p['pos']))
TYRE = dict(r=.345, half=.125, front=(.795, 1.219, -.077), rear=(.792, -1.431, -.063))          # a wide tyre, a little rounder than a box; the places of our wheel joints
TURNS = (('front', (-.52, -.35, -.17, 0, .17, .35, .52)), ('rear', (0,)))
def inside_tyre(P):
    """how deep points are in a tyre's path, steered up to 30 degrees at the front (metres, below 0 outside)"""
    m = np.full(P.shape[:-1], -9.)
    for at, turn in TURNS:
        for sg in (-1, 1):
            for a in turn: q = P - np.array(TYRE[at]) * (sg, 1, 1); x, y = q[..., 0] * np.cos(a) + q[..., 1] * np.sin(a), -q[..., 0] * np.sin(a) + q[..., 1] * np.cos(a); m = np.maximum(m, np.minimum(TYRE['r'] - np.hypot(y, q[..., 2]), TYRE['half'] - abs(x)))
    return m
def off_tyres(p, G=8):
    """what would touch a tyre is cut away, in pieces an eighth of a triangle wide. Bending it out of the way folds big plates. -> shape, square centimetres gone"""
    t = p['tris']
    if not len(t): return p, 0.
    ij = [(i, j) for i in range(G + 1) for j in range(G + 1 - i)]; ix = {x: k for k, x in enumerate(ij)}; w = np.array([(i, j, G - i - j) for i, j in ij]) / G; P = np.einsum('gk,tkc->tgc', w, p['pos'][t]); D = inside_tyre(P); hit = (D > .001).any(1)
    if not hit.any(): return p, 0.
    f = np.array([(ix[i, j], ix[i + 1, j], ix[i, j + 1]) for i in range(G) for j in range(G - i)] + [(ix[i + 1, j], ix[i + 1, j + 1], ix[i, j + 1]) for i in range(G) for j in range(G - i - 1)])          # the corner with weight i goes first, so these turn the same way as the triangle
    m = np.einsum('gk,tkc->tgc', w, p['nrm'][t[hit]]).reshape(-1, 3); m /= np.linalg.norm(m, axis=1)[:, None] + 1e-12; Q = P[hit]; new = (f[None] + np.arange(hit.sum())[:, None, None] * len(ij)).reshape(-1, 3); q = Q.reshape(-1, 3); out = (D[hit].ravel()[new] > .001).any(1); c = q[new]; a = np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1) / 2
    n = p['nrm'][t[hit]].sum(1).repeat(G * G, 0); flat = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]); was = p['pos'][t[hit]]; same = (flat * np.cross(was[:, 1] - was[:, 0], was[:, 2] - was[:, 0])[(new // len(ij))[:, 0]]).sum(1); assert (same >= -1e-14).all(), 'turned over'
    return dict(p, pos=np.r_[p['pos'], q], nrm=np.r_[p['nrm'], m], tris=np.r_[t[~hit], new[~out] + len(p['pos'])]), float(a[out].sum() * 1e4)
def backs(p): return trims('09', p['pos'], -p['nrm'], p['tris'][:, ::-1], 'inside')
def main():
    folder, conf, model, out = sys.argv[1:5]; D = pickle.load(open(folder + '/parts.pkl', 'rb'))['parts']; hard = pickle.load(open(folder + '/coupe-parts.pkl', 'rb')); base = pickle.load(open(conf + '/audi_r8_2023_spyder.pkl', 'rb')); nm = [b['name'] for b in Zft(model, 415568).bones]; ix = nm.index; O = collections.OrderedDict()
    # the bends were measured on the car before its skirts got joints of their own; the shapes are the same
    at = Place(D, base); stock = {s: np.concatenate([at(p['pos']).reshape(-1, 3, 3) for p in base if p['mat'] == 'r8_grillemain' and p['mesh'] == m]) for s, m in ((1, 'r8_front_bumper_stock'), (-1, 'r8_rear_bumper_stock_spyder'))}
    from r8_build import own_end; own = [dict(p) for p in D]; own_end(own, nm); pan = cKDTree(key(np.concatenate([p['pos'][p['tris']] for p in hard['bumper'] if p['tag'] != 'inside'])))
    mine = lambda bone, tags: [dict(p, bone=0, kind='trim', surf='1f' if p['tag'] == 'cut' else p['surf']) for p in own if not isinstance(p['bone'], np.ndarray) and p['bone'] == ix(bone) and p['tag'] in tags]
    for c, f in CONF.items():
        if len(sys.argv) > 5 and c != sys.argv[5]: continue
        K = pickle.load(open(f'{conf}/{f}.pkl', 'rb'))
        for name, pat in WANT.items():
            if not name.startswith(c): continue
            L, flat = [], []; seen = set()
            for p in K:
                if not re.match(pat, p['part']): continue
                seen.add(p['part']); q = at(p['pos']); t = np.arange(len(q)).reshape(-1, 3); g = p['nrm'].reshape(-1, 3) / S; g /= np.linalg.norm(g, axis=1)[:, None] + 1e-12
                if p['mat'] == 'r8_grillemain': flat.append(q[t])
                if p['mat'] in DROP and not (name == 'lmh_body' and p['mat'] == 'r8_glass'): continue
                k = np.linalg.norm(np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]), axis=1) > 1e-9; t = t[k]; paint = p['mat'] == 'r8_paint'
                L.append(dict(kind='window' if p['mat'] == 'r8_glass' else 'paint' if paint else 'trim', surf='glass' if p['mat'] == 'r8_glass' else '00' if paint else SURF.get(p['mat'], '09'), bone=0, pos=q, nrm=g, tris=t, tag='kit_' + p['mesh'], w=None))
            assert L, name; side = 1 if name.endswith(('front', 'lip', 'hood')) else -1; note = []
            if name.endswith('rear') and c != 'lmh':          # the hard top brings the painted panel between the lamps itself
                cut = 0
                for p in L:
                    if p['kind'] == 'paint': same = pan.query(key(p['pos'][p['tris']]))[0] < .003; cut += int(same.sum()); p['tris'] = p['tris'][~same]
                note.append(f'{cut} triangles left to the hard top\'s panel')
            heavy = []
            for p in L:                                        # ABT's honeycombs and rings are far finer than they need to be
                if c != 'abt' or p['kind'] == 'paint' and len(p['tris']) < 15000 or len(p['tris']) < 9000: continue
                T = p['pos'][p['tris']]; b = blocks(T); keep = np.ones(len(T), bool)
                for u, n in zip(*np.unique(b, return_counts=True)):
                    if n > 2500: v, i = np.unique(np.round(T[b == u].reshape(-1, 3) * 1e5).astype(np.int64), axis=0, return_inverse=True); heavy.append((p, v / 1e5, i.reshape(-1, 3))); keep[b == u] = False
                p['tris'] = p['tris'][keep]
            for p, v, i in heavy:
                i = i[(i[:, 0] != i[:, 1]) & (i[:, 1] != i[:, 2]) & (i[:, 0] != i[:, 2])]; v2, t2 = thin(v, i, max(1200, int(len(i) * (.55 if p['kind'] == 'paint' else .37)))); fn = np.cross(v2[t2[:, 1]] - v2[t2[:, 0]], v2[t2[:, 2]] - v2[t2[:, 0]]); fl = fn / (np.linalg.norm(fn, axis=1)[:, None] + 1e-20)
                src = cKDTree(p['pos']); c3 = v2[t2].reshape(-1, 3); fr = np.repeat(fl, 3, 0); d, j = src.query(c3, k=12); w = (p['nrm'][j] * fr[:, None]).sum(2); b = np.take_along_axis(j, np.argmax(w - d * 40, 1)[:, None], 1)[:, 0]; n3 = p['nrm'][b]; bad = (n3 * fr).sum(1) < .3; n3 = np.where(bad[:, None], fr, n3)
                L.append(dict(p, pos=c3, nrm=n3, tris=np.arange(len(c3)).reshape(-1, 3), tag='fine'))
            if heavy: note.append(f'{sum(len(i) for _, _, i in heavy)} fine triangles thinned to {sum(len(p["tris"]) for p in L if p["tag"] == "fine")}')
            if c == 'lmh' and name != 'lmh_wing': m = [arches(p) for p in L]; L = [x[0] for x in m]; flat = [arches(dict(pos=f.reshape(-1, 3), nrm=np.tile((0., 1., 0.), (3 * len(f), 1))))[0]['pos'].reshape(-1, 3, 3) for f in flat]; note.append('arches round our wheels, at most %.0f mm' % (1e3 * max(x[1] for x in m)))
            solid = [p for p in L if p['kind'] != 'window' and p['tag'] != 'fine']; L += [backs(p) for p in solid if len(p['tris']) and (c != 'abt' or p['kind'] == 'paint') and not (name == 'lmh_body' and re.search('tankcap|quartgrill', p['tag']))]
            if flat:
                T = np.concatenate(flat); d = cKDTree(stock[side].reshape(-1, 3)).query(T.reshape(-1, 3))[0]
                if c == 'wid' or np.percentile(d, 90) < .003: L += mine('bumper_f' if side > 0 else 'bumper_r', ('grille_front', 'grille_front_wall', 'grille_fill', 'cut') if side > 0 else ('grille_rear', 'grille_rear_wall', 'grille_fill')); note.append('the car\'s own grilles')
                else: G, n = honeycomb(T, side); L += G; note.append(f'honeycomb of {n} bars')
            if name in ('wid_hood', 'lmh_hood'): u = mine('boot_mesh', ('r8_hoodunder',)); L += [over_tyre(p) for p in u] if c == 'lmh' else u; note.append('underside of the car\'s own hood')
            if heavy: L += [wall(p['pos'][p['tris']], side) for p in [p for p in L if p['tag'] == 'fine' and p['kind'] == 'trim' and len(p['tris']) > 1200]]
            if name.endswith(('front', 'rear')):
                q = pockets([p for p in L if len(p['tris'])], side)
                for p in q:                                    # 40 points a pocket. One behind the slanted slit beside a diffuser would stick out below the bumper
                    if side < 0: low = p['pos'].reshape(-1, 40, 3)[:, :, 2].min(1) < -.2; p['tris'] = p['tris'].reshape(-1, 20, 3)[~low].reshape(-1, 3)
                L += q
                if name == 'wid_rear': L += pipes(L)
            if not name.endswith('_body'): t = [off_tyres(p) for p in L]; L = [x[0] for x in t]; cut = {p['kind']: sum(x[1] for x, y in zip(t, L) if y['kind'] == p['kind']) for p in L}
            if not name.endswith('_body') and sum(cut.values()): note.append('cut off the tyres, cm2: ' + ', '.join(f'{k} {v:.1f}' for k, v in cut.items() if v))
            if name.endswith('skirt'):
                for s, sg in (('l', -1), ('r', 1)): O[f'{name}_{s}'] = [dict(p, tris=p['tris'][p['pos'][p['tris']].mean(1)[:, 0] * sg > 0]) for p in L]
            elif name.endswith('_body'):                       # the hard top with the Le Mans' sides, rear window and rear edge, or the widebody's sides, in place of its own
                gone = ('r8_flank_', 'r8_quartgrill', 'r8_tankcap') + (('r8_trunklid_glass', 'r8_rear_valance_stock', 'louvre_panel') if c == 'lmh' else ()); H = [p for p in hard['parts'] if not p['tag'].startswith(gone)]; old = cKDTree(np.concatenate([p['pos'][p['tris']].mean(1) for p in hard['parts'] if p['tag'].startswith(gone)])); rest = []
                for p in H:
                    if p['tag'] == 'inside': k = old.query(p['pos'][p['tris']].mean(1))[0] > .004; p = dict(p, tris=p['tris'][k])
                    rest.append(p)
                O[name] = rest + L; note.append(f'{sum(len(p["tris"]) for p in rest)} triangles from the hard top')
            else: O[name] = L
            for k in [k for k in O if k == name or k.startswith(name + '_')]:
                O[k] = [lean(p) for p in O[k] if len(p['tris'])]; v = np.concatenate([p['pos'] for p in O[k]]); print(f'{k}: {sum(len(p["tris"]) for p in O[k])} triangles, {sum(len(p["tris"]) for p in O[k] if p["kind"] == "paint")} painted, box {v.min(0).round(2).tolist()} {v.max(0).round(2).tolist()} | {sorted(seen)} {note}', flush=True)
    pickle.dump(O, open(out, 'wb'))
if __name__ == '__main__':
    if len(sys.argv) > 5: main()
    else:
        import subprocess; J = [(c, subprocess.Popen([sys.executable, '-I', os.path.abspath(__file__), *sys.argv[1:4], sys.argv[4] + '.' + c, c])) for c in CONF]; O = collections.OrderedDict()
        for c, j in J: assert j.wait() == 0, c
        for c, _ in J: O.update(pickle.load(open(sys.argv[4] + '.' + c, 'rb'))); os.remove(sys.argv[4] + '.' + c)
        pickle.dump(O, open(sys.argv[4], 'wb')); print(len(O), 'shapes')
