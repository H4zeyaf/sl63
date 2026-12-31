"""The shapes of mods/audi-r8/builds/r8-versions-8 sorted the way a mod shop thinks. Run after r8_extra.py, before the model builders.

  python -I r8_surfaces.py <folder with parts.pkl, coupe-parts.pkl, kit.pkl, kits.pkl> <folder with the configurations' .pkl> <car model _hi> <new folder>

1. Surfaces. What the mod paints by material gets the number the donor's shop colours (r8_lean.py finds the numbers on the models and keeps the options for them):
   0c body trim, 45 / 47 mirror caps, 71 wing, 11 exhaust tips (what the Comet's body part declares: other cars have 10 and 6a / 6b); in the cabin 30 seat inserts, 2f seats, 2e console leather, 37 dash, ad door leather, ae door inserts, c0 steering wheel leather,
   c1 the carbon strips, 39 bright rims, 34 headliner, 36 stitching. So the versions with chrome trim are no versions any more but a choice of trim.
2. Fenders. In the mod the wide arches are spread over hood, bumpers, splitter, skirts and the sides of the hard top. Here they are one set for each of the three wide versions, laid over the car's
   own body, which stays below them. A hood is only a hood, a roof only a roof, and with the arches gone the widebody's hood, sides and splitter are the car's own: they go.
3. The nitrous bottles go."""
import sys, os; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collections, pickle, re; import numpy as np; from scipy.spatial import cKDTree; from zft import Zft; from r8_kit import Place, S, lean; from r8_build import own_end; from r8_kits import arches, backs, blocks
old, conf, model, new = sys.argv[1:5]; load = lambda p: pickle.load(open(p, 'rb')); CAR = load(old + '/parts.pkl'); D = CAR['parts']; HARD = load(old + '/coupe-parts.pkl'); GT = load(old + '/kit.pkl'); K = load(old + '/kits.pkl'); base = load(conf + '/audi_r8_2023_spyder.pkl')
nm = [b['name'] for b in Zft(model, 415568).bones]; at = Place(D, base); C20, C23, WID, LMH = 'audi_r8_2020_spec_1940138', 'audi_r8_2023_gt_spec_1', 'widebody_gt_2023', 'ffasfsdas'; cache = {}
size = lambda T: np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
def config(c):
    if c not in cache: cache[c] = load(f'{conf}/{c}.pkl')
    return cache[c]
def cloud(T, N=None, h=.004):
    """points all over triangles, which triangle each is on, and the normals there"""
    n = np.maximum(1, np.ceil(size(T) / h ** 2)).astype(int); i = np.repeat(np.arange(len(T)), n); u = np.random.default_rng(1).random((len(i), 2)); u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u); w = np.c_[1 - u.sum(1), u]; w[np.r_[0, np.cumsum(n)[:-1]]] = 1 / 3; q = np.einsum('ij,ijk->ik', w, T[i])
    if N is None: return q, i
    m = np.einsum('ij,ijk->ik', w, N[i]); return q, i, m / (np.linalg.norm(m, axis=1)[:, None] + 1e-12)
def places(c, mesh, bend=None):
    """{the mod's material: triangles on our car} of a configuration's meshes"""
    O = {}
    for p in config(c):
        if re.fullmatch(mesh, p['mesh']):
            q = at(np.asarray(p['pos'], float).reshape(-1, 3))
            if bend: q = arches(dict(pos=q, nrm=np.tile((0., 0., 1.), (len(q), 1))))[0]['pos']
            O.setdefault(p['mat'], []).append(q.reshape(-1, 3, 3))
    assert O, (c, mesh); return {k: np.concatenate(v) for k, v in O.items()}
def materials(p, c, mesh, tol=.006, bend=None):
    """the mod's material of each triangle of a piece; '' where the mod has nothing near"""
    key = (c, mesh, bool(bend))
    if key not in cache: L = [(m, cloud(T)[0]) for m, T in places(c, mesh, bend).items()]; cache[key] = (cKDTree(np.concatenate([q for _, q in L])), np.repeat([m for m, _ in L], [len(q) for _, q in L]))
    t, names = cache[key]; T = p['pos'][p['tris']]; d, j = t.query(T.mean(1)); return np.where(d < tol, names[j], '')
DONE = collections.Counter()
def paint(L, tag, rule, mats=None, only=None):
    """renumber: rule {surface it has: the new one}, or with mats=(config, mesh) {material: the new one}"""
    O = []; hit = 0
    for p in L:
        if not re.fullmatch(tag, p['tag']) or only and not only(p) or not len(p['tris']): O.append(p); continue
        if mats is None:
            s = str(p['surf']) if isinstance(p['surf'], str) else ''
            if s in rule: DONE[rule[s]] += size(p['pos'][p['tris']]).sum() * 1e4; hit += 1; p = dict(p, surf=rule[s])
            O.append(p); continue
        m = materials(p, *mats); rest = np.ones(len(m), bool)
        for a, s in rule.items():
            k = np.isin(m, a if isinstance(a, tuple) else (a,)) & rest
            if k.any(): DONE[s] += size(p['pos'][p['tris'][k]]).sum() * 1e4; hit += int(k.sum()); O.append(dict(p, tris=p['tris'][k], surf=s)); rest &= ~k
        if rest.any(): O.append(dict(p, tris=p['tris'][rest]))
    assert hit, ('nothing found', tag, rule); return O
joint = lambda p: nm[p['bone']] if not isinstance(p['bone'], np.ndarray) else ''; trim = lambda p: p['kind'] == 'trim'; BRIGHT, CARBON = 'R8_2016_logo_silver', 'r8_carbon'
# ---- the car
def bumper(L, tag, only=trim): return paint(L, tag, {BRIGHT: '0c'}, (C20, 'r8_front_bumper_stock_chrome'), only)
D = bumper(D, 'r8_front_bumper_stock'); D = paint(D, 'r8_rear_bumper_stock_spyder', {CARBON: '0c'}, ('audi_r8_2023_spyder', 'r8_rear_bumper_stock_spyder'), trim); D = paint(D, r'r8_sideskirt_stock_[LR]|SM_Fender_B_101\.mo\.00[34]|r8_hoodblack|r8_rear_bumper_black|r8_v10black', {'09': '0c'}, only=trim)
for s, n in (('L', '45'), ('R', '47')): D = paint(D, 'r8_mirror_' + s, {CARBON: n}, ('audi_r8_2023_spyder', 'r8_mirror_' + s), trim)
D = paint(D, 'exhaust_tips', {'1f': '11'})
cabin = lambda p: p['kind'] == 'cabin'
D = paint(D, r'r8_int\.001', {'r8_leather2': '2e', CARBON: 'c1', ('r8_chrome', 'r8_chrome2'): '39'}, ('audi_r8_2023_spyder', r'r8_int\.001'), cabin)
for s in 'LR': D = paint(D, 'r8_door_' + s, {'r8_leather': 'ad', 'r8_leather2': 'ae', CARBON: 'c1', ('r8_chrome', 'r8_chrome2'): '39'}, ('audi_r8_2023_spyder', 'r8_door_' + s), cabin)
D = paint(D, 'seats', {'2e': '2f', '2f': '30'}); wheel = [p for p in D if p['tag'] == 'steering_wheel' and p['surf'] == '2a']; n = {len(p['tris']): p for p in wheel}; own = {m: sum(len(np.asarray(p['pos']).reshape(-1, 9)) for p in base if p['mesh'] == 'r8_steering_wheel' and p['mat'] == m) for m in ('r8_leather2', 'r8_steeringperf')}
print('steering wheel: leather', own, 'our pieces', sorted(n)); lea = min(wheel, key=lambda p: abs(len(p['tris']) - own['r8_leather2'])); D = [dict(p, surf='c0') if p is lea else p for p in D]; DONE['c0'] += size(lea['pos'][lea['tris']]).sum() * 1e4
# the red threads, which are real shapes since r8_details.py, in the red of the lamp glass: now thread. In the mesh of the frame parts, which has the same material and room
O = []
for p in D:
    if p['tag'] == 'cut' and p['kind'] == 'lglass' and tuple(p['surf']) == (14, 255):
        j = joint(p); k = np.ones(len(p['tris']), bool) if j.startswith(('seat', 'steering')) else np.zeros(len(p['tris']), bool)
        if j.startswith('doorcard') or j == 'interior': k = materials(p, 'audi_r8_2023_spyder', r'r8_door_[LR]|r8_int\.001', .004) == 'r8_stitching'
        DONE['36'] += size(p['pos'][p['tris'][k]]).sum() * 1e4 if k.any() else 0; O += [dict(p, tris=p['tris'][k], kind='frame', surf='36')] * bool(k.any()) + [dict(p, tris=p['tris'][~k])] * bool((~k).any())
    else: O.append(p)
D = O
# ---- the hard top
flank = lambda L: paint(L, 'r8_flank_[LR]', {CARBON: '0c'}, (C20.replace('2020_spec_1940138', '2023_gt_spec_1'), 'r8_flank_[LR]'), trim)
HARD['parts'] = paint(flank(HARD['parts']), 'r8_introof', {'25': '34'})
# ---- the kits
G = dict(GT); far = lambda p: ~np.isin(materials(p, C20, 'r8_front_bumper_stock_chrome', .004), ('r8_black3', BRIGHT, 'r8_paint', 'r8_grillemain'))
O = []
for p in bumper(G['front'], 'kit_r8_front_bumper_2023GT'):          # the GT's blades and splitter, which the stock bumper hasn't
    if p['tag'] == 'kit_r8_front_bumper_2023GT' and trim(p) and p['surf'] == '09': k = far(p); DONE['0c'] += size(p['pos'][p['tris'][k]]).sum() * 1e4; O += [dict(p, tris=p['tris'][k], surf='0c'), dict(p, tris=p['tris'][~k])]
    else: O.append(p)
G['front'] = O
for s in 'lr': G['skirt_' + s] = paint(G['skirt_' + s], 'kit_r8_sideskirt_2023GT_.', {'09': '0c'})
G['wing'] = paint(G['wing'], 'kit_.*', {'09': '71'}); K['gt_rear'] = paint(K['gt_rear'], 'kit_r8_rear_bumper_2023GT', {'r8_black3': '0c'}, (C23, 'r8_rear_bumper_2023GT'), trim)
for k in ('gt_rear', 'wid_rear'): K[k] = paint(K[k], 'kit_r8_exhaust_carbon_tip_a', {'a5': '11'})
for k in ('y16_rear', 'alp_rear', 'vor_rear'): K[k] = paint(K[k], 'kit_r8_exhaust_tips_2016', {'09': '11'})
K['abt_rear'] = paint(K['abt_rear'], 'kit_r8_exhaust_tip_ABT', {'1f': '11'}); K['lmh_rear'] = paint(K['lmh_rear'], 'kit_r8_exhaust_lmh', {'09': '11'}); K['y16_front'] = paint(K['y16_front'], 'kit_r8_front_bumper_2016', {'09': '0c'}); K['y16_rear'] = paint(K['y16_rear'], 'kit_r8_rear_bumper_2016', {'r8_black5': '0c'}, ('audi_r8_2016_spec_1231188', 'r8_rear_bumper_2016'), trim)
for k in ('alp_front', 'alp_rear', 'vor_front', 'vor_rear', 'abt_rear', 'wid_lip', 'wid_rear', 'lmh_front', 'spl_lip'): K[k] = paint(K[k], '(kit_.*(bumper|splitter|thing).*|fine)', {'a5': '0c'})
for k, s in (('alp_wing', 'a5'), ('vor_wing', 'a5'), ('abt_wing', 'a5'), ('lmh_wing', 'a5'), ('wid_wing', '09')): K[k] = paint(K[k], 'kit_.*', {s: '71'})
for k in ('y16_rear', 'alp_rear', 'wid_rear', 'gt_rear'): K[k] = paint(K[k], 'r8_rear_bumper_black', {'09': '0c'})
for k in ('alp_hood', 'wid_hood'): K[k] = paint(K[k], 'r8_hoodblack', {'09': '0c'})
K['wid_body'] = flank_wide = paint(K['wid_body'], 'kit_r8_flank_[LR]_wide', {'a5': '0c'})
# ---- the bottles
K['wid_wing'] = [p for p in K['wid_wing'] if 'bottle' not in p['tag']]
# ---- fenders
tri = lambda L: np.concatenate([p['pos'][p['tris']] for p in L]); nor = lambda L: np.concatenate([p['nrm'][p['tris']] for p in L]); solid = lambda L: [p for p in L if p['tag'] != 'inside']; box = lambda L: (np.abs(tri(L).reshape(-1, 3)).min(0).round(2).tolist(), np.abs(tri(L).reshape(-1, 3)).max(0).round(2).tolist())
HOOD = [dict(p, bone=0) for p in D if joint(p) == 'boot_mesh' and p['tag'] == 'r8_hood']; FRONT = [p for p in D if joint(p) == 'bumper_f' and p['tag'].startswith('r8_front_bumper')]; REAR = [p for p in D if joint(p) == 'bumper_r' and p['kind'] in ('paint', 'trim')]; SIDE = [p for p in HARD['parts'] if p['tag'].startswith(('r8_flank', 'r8_quartgrill', 'r8_rear_valance'))]
class Skin:
    """the car's own body below a wide piece"""
    def __init__(s, L): s.p, s.i, s.n = cloud(tri(L), nor(L), .003); s.t = cKDTree(s.p)
    def over(s, q): d, j = s.t.query(q, k=6); v = q[:, None] - s.p[j]; h = (v * s.n[j]).sum(2); return h[:, 0], d[:, 0], s.n[j[:, 0]]          # height over it, distance, its normal
def split(L, f):
    """-> what f says yes to, the rest; f: a piece -> a mask of its triangles"""
    A, B = [], []
    for p in L:
        k = f(p) if len(p['tris']) else np.zeros(0, bool)
        if k.any(): A.append(dict(p, tris=p['tris'][k]))
        if (~k).any(): B.append(dict(p, tris=p['tris'][~k]))
    return A, B
def without(L, gone):
    """the backs (tag inside) of pieces that left, out as well"""
    t = cKDTree(tri(gone).mean(1)); return split(L, lambda p: t.query(p['pos'][p['tris']].mean(1))[0] < 2e-4 if p['tag'] == 'inside' else np.zeros(len(p['tris']), bool))[1]
def finish(L, lift=.0006):
    """over the skin by a hair, and with backs"""
    L = [dict(p, pos=p['pos'] + p['nrm'] * lift) for p in L if len(p['tris'])]; return L + [backs(p) for p in L]
def lone(p, x=.80):
    """triangles of connected pieces that lie wholly beyond x"""
    T = p['pos'][p['tris']]; b = blocks(T); lo = np.full(b.max() + 1, 9.); np.minimum.at(lo, b, np.abs(T[:, :, 0]).min(1)); return lo[b] > x
def wide(L, skin, tol=.003, x=.70):
    """the triangles of a wide side or hood that leave the car's own surface, outwards; crumbs away. At its edge the piece comes down onto the surface and takes its direction, so that no edge shows.
    Its undersides stay behind: finish() makes new ones"""
    sel = []
    for p in L:
        T = p['pos'][p['tris']]; h, d, n = skin.over(T.reshape(-1, 3)); h, d = h.reshape(-1, 3), d.reshape(-1, 3); fn = p['nrm'][p['tris']].sum(1); sel.append((np.abs(T[:, :, 0]).min(1) > x) & (d.max(1) > tol) & (h.min(1) > -.004) & ((fn * n.reshape(-1, 3, 3).sum(1)).sum(1) > 0) & (d.min(1) < .13))
    T = tri(L); s = np.concatenate(sel); b = np.full(len(T), -1); b[s] = blocks(T[s]); big = np.bincount(b[s], size(T[s])); s &= np.isin(b, np.nonzero(big > .004)[0]); code = np.unique(np.round(T.reshape(-1, 3) * 2e4).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1, 3); edge = np.isin(code, np.intersect1d(code[s], code[~s])); O, at_ = [], 0
    for p in L:
        n = len(p['tris']); k, e = s[at_:at_ + n], edge[at_:at_ + n]; at_ += n
        if not k.any(): continue
        P, N = p['pos'][p['tris'][k]].reshape(-1, 3), p['nrm'][p['tris'][k]].reshape(-1, 3); e = e[k].ravel(); h, d, m = skin.over(P); e &= d < .02; P[e] -= (m * h[:, None])[e]; N[e] = m[e]; O.append(dict(p, pos=P, nrm=N, tris=np.arange(len(P)).reshape(-1, 3)))
    return O
F = {}; HS, SS = Skin(HOOD + FRONT), Skin(SIDE + REAR)
# Alpil: whole pieces in the mod already
a, K['alp_hood'] = split(solid(K['alp_hood']), lambda p: lone(p) if p['tag'] == 'kit_r8_hood.001' else np.zeros(len(p['tris']), bool)); K['alp_hood'] += [backs(p) for p in K['alp_hood'] if p['tag'] != 'r8_hoodblack']; F['alp_fenf'] = finish(a, 0)
a, b = split(K['alp_front'], lambda p: lone(p) if p['tag'].startswith('kit_') and p['kind'] == 'paint' else np.zeros(len(p['tris']), bool)); F['alp_fenb'] = finish(a, 0); K['alp_front'] = without(b, a)
a, b = split(K['alp_rear'], lambda p: np.full(len(p['tris']), p['tag'] == 'kit_Coloured.002')); F['alp_fenr'] = finish(a, 0); K['alp_rear'] = without(b, a)
# Widebody: what leaves the surface. Its vents are open boxes behind the skin of the arch
a = wide([p for p in K['wid_hood'] if p['tag'] == 'kit_r8_hoodwide' and p['kind'] == 'paint'], HS, x=.79); v = split([p for p in K['wid_hood'] if p['tag'] == 'kit_r8_hoodwide' and p['kind'] != 'paint'], lambda p: np.abs(p['pos'][p['tris']][:, :, 0]).min(1) > .78)[0]; F['wid_fenf'] = finish(a) + v + [backs(p) for p in v]
a = split(solid(K['wid_lip']), lambda p: np.full(len(p['tris']), 'splitter' not in p['tag']))[0]; F['wid_fenb'] = finish(a, 0); a = wide([p for p in K['wid_body'] if p['tag'].startswith('kit_r8_flank')], SS); F['wid_fenr'] = finish(a)
K['wid_rear'] += [dict(p, kind='trim') for p in K['wid_body'] if re.search('turbo', p['tag']) and 'intake' not in p['tag']]          # the turbos are seen through the open rear; before, they hung on the wide sides
# Le Mans: its hood is another one, a little higher all over, and its arches begin at a crease. The cut is just inside the crease, and at the cut both sides come down to the car's own hood
CUT, BLEND = .80, .06
def clip(p, x, outside):
    """a piece cut along |x| = x"""
    T, N = p['pos'][p['tris']], p['nrm'][p['tris']]; P, M = [], []; s = (np.abs(T[:, :, 0]) - x) * (1 if outside else -1); whole = (s >= 0).all(1); P += [T[whole]]; M += [N[whole]]
    for t, n, d in zip(*(q[(s > 0).any(1) & ~whole] for q in (T, N, s))):
        a, b = [], []
        for i in range(3):
            j = (i + 1) % 3
            if d[i] >= 0: a.append(t[i]); b.append(n[i])
            if (d[i] >= 0) != (d[j] >= 0): u = d[i] / (d[i] - d[j]); a.append(t[i] + (t[j] - t[i]) * u); b.append(n[i] + (n[j] - n[i]) * u)
        for i in range(1, len(a) - 1): P.append(np.array([[a[0], a[i], a[i + 1]]])); M.append(np.array([[b[0], b[i], b[i + 1]]]))
    P, M = np.concatenate(P).reshape(-1, 3), np.concatenate(M).reshape(-1, 3); M /= np.linalg.norm(M, axis=1)[:, None] + 1e-12; return dict(p, pos=P, nrm=M, tris=np.arange(len(P)).reshape(-1, 3))
def fine(p, most=.035):
    """small triangles near the cut, or their straight edges leave slits in a round surface"""
    T, N = p['pos'][p['tris']], p['nrm'][p['tris']]
    for _ in range(6):
        e = np.linalg.norm(T - np.roll(T, -1, 1), axis=2).max(1); k = (e > most) & (np.abs(np.abs(T[:, :, 0]) - CUT).min(1) < BLEND + .01)
        if not k.any(): break
        def four(A): a, b, c = A[k][:, 0], A[k][:, 1], A[k][:, 2]; x, y, z = (a + b) / 2, (b + c) / 2, (c + a) / 2; return np.concatenate([A[~k]] + [np.stack(q, 1) for q in ((a, x, z), (x, b, y), (z, y, c), (x, y, z))])
        T, N = four(T), four(N)
    N = N.reshape(-1, 3); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; return dict(p, pos=T.reshape(-1, 3), nrm=N, tris=np.arange(3 * len(T)).reshape(-1, 3))
def down(p, skin):
    """near the cut onto the car's own hood"""
    p = fine(p); q = p['pos']; s = np.clip(np.abs(np.abs(q[:, 0]) - CUT) / BLEND, 0, 1); w = 1 - s * s * (3 - 2 * s); h, d, n = skin.over(q); k = (w > 0) & (d < .05); o = q.copy(); m = p['nrm'].copy(); o[k] -= (n * (h * w)[:, None])[k]; m[k] = (m * (1 - w)[:, None] + n * w[:, None])[k]; m /= np.linalg.norm(m, axis=1)[:, None] + 1e-12; return dict(p, pos=o, nrm=m)
top = [p for p in K['lmh_hood'] if p['tag'] == 'kit_r8_hood_lmh' and p['kind'] == 'paint']; low = [p for p in K['lmh_hood'] if p['tag'] == 'kit_r8_hood_lmh' and p['kind'] != 'paint']; HO = Skin(HOOD); UNDER = [dict(p, bone=0, kind='trim') for p in D if joint(p) == 'boot_mesh' and p['tag'] == 'r8_hoodunder']
# its wheels stand higher and further out than the car's own arches allow (tyre 34.5 cm at the front, 35.8 at the rear, 1.7 and 2 cm up), and its fenders lie over the car's own. So the Le Mans' own hood and hard top have a wider
# opening, as wide as its fenders': direction from the wheel's middle: (rim now, rim then, where the change ends)
ROOM_F = dict(front=((1.219, -.077), {0: (.355, .355, .48), 34: (.354, .358, .48), 45: (.354, .374, .48), 60: (.354, .380, .48), 90: (.354, .379, .48), 120: (.354, .380, .48), 135: (.356, .366, .48), 148: (.362, .362, .48), 180: (.36, .36, .48), 340: (.355, .355, .48)}))
ROOM_R = dict(rear=((-1.431, -.063), {0: (.358, .392, .45), 15: (.351, .393, .45), 30: (.349, .395, .48), 45: (.345, .398, .52), 60: (.344, .402, .55), 75: (.344, .404, .55), 90: (.346, .403, .55), 105: (.352, .402, .55), 120: (.361, .404, .55), 135: (.370, .403, .55), 150: (.380, .403, .55), 180: (.39, .40, .52), 340: (.358, .392, .45)}))
def crease(p): return down(clip(p, CUT, True), HO)
F['lmh_fenf'] = finish([crease(p) for p in top]) + [q for p in low for q in [clip(p, CUT, True)] if len(q['tris'])]; mid = [down(clip(p, CUT, False), HO) for p in top] + [arches(clip(p, CUT, True), ROOM_F)[0] for p in HOOD]; 
under = [dict(q, pos=q['pos'] - q['nrm'] * .003) for p in HOOD for q in [dict(p, tris=p['tris'][(np.abs(p['pos'][p['tris']][:, :, 0]).min(1) > .45) & (np.abs(p['pos'][p['tris']][:, :, 0]).max(1) < .83) & (p['pos'][p['tris']][:, :, 1].min(1) > 1.25)])] if len(q['tris'])]          # the mod's gap between hood and fender: the car's own hood below it, not black
K['lmh_hood'] = mid + under + [backs(p) for p in mid] + [clip(p, CUT, False) for p in low] + [arches(p, ROOM_F)[0] for p in split(UNDER, lambda p: (np.abs(p['pos'][p['tris']].mean(1)[:, 0]) < .43) & (np.abs(p['pos'][p['tris']].mean(1)[:, 1] - 1.46) < .27))[1]]          # not under its vent, which is deeper: painted, it came through the black
# above its crease the wide side lies below the car's own; on the Spyder, which is lower there, that part stood up like spikes
a = split([p for p in K['lmh_body'] if p['tag'].startswith('kit_r8_flank')], lambda p: p['pos'][p['tris']][:, :, 2].max(1) < .50)[0]; a = wide(a, SS, x=.74); liner = [dict(p, kind='trim') for p in K['lmh_body'] if 'wheelhouse' in p['tag']]; up = {}
SILL = -.17          # the skirts of the Le Mans reach up behind the front wheel and in front of the rear one: above the sill that's fender
for s in 'lr': a2, K['lmh_skirt_' + s] = split(solid(K['lmh_skirt_' + s]), lambda p: p['pos'][p['tris']][:, :, 2].min(1) > SILL); up[s] = a2; K['lmh_skirt_' + s] += [backs(p) for p in K['lmh_skirt_' + s]]
F['lmh_fenr'] = finish(a) + finish(up['l'] + up['r'], 0) + liner + [backs(p) for p in liner]
# the hard top of the Le Mans: its rear window, wider rear arches. The car's own tail stays, so any rear bumper fits; the Le Mans' own, with the deck that belongs to it, lies over it
gone = ('r8_trunklid_glass',); out = cKDTree(np.concatenate([p['pos'][p['tris']].mean(1) for p in HARD['parts'] if p['tag'].startswith(gone)])); H = []
for p in HARD['parts'] + [dict(p, bone=0) for p in HARD['bumper']]:
    if p['tag'].startswith(gone): continue
    if p['tag'] == 'inside': p = dict(p, tris=p['tris'][out.query(p['pos'][p['tris']].mean(1))[0] > .004])
    H.append(arches(p, ROOM_R)[0] if p['kind'] != 'window' and p['tag'].startswith(('r8_flank', 'inside')) else p)
deck = [p for p in K['lmh_body'] if 'valance_lmh' in p['tag']]; tail = cloud(tri([p for p in HARD['parts'] if p['tag'].startswith(('r8_rear_valance', 'louvre'))] + HARD['bumper']), None, .003)[0]; skin = [p for p in K['lmh_rear'] if p['tag'] != 'inside' and p['kind'] == 'paint'] + deck
cell = lambda q: [tuple(x) for x in np.floor(q[:, :2] / .005).astype(int)]; z = {}
for c, h in zip(cell(q := cloud(tri(skin), None, .002)[0]), q[:, 2]): z[c] = max(z.get(c, -9), h)
z = np.array([z.get(c, 9.) for c in cell(tail)]); k = (tail[:, 2] - z > -.0015) & (tail[:, 2] - z < .012); poke, by = tail[k], (tail[:, 2] - z)[k] + .0025; near = cKDTree(poke[:, :2]); O = []; most = 0
for p in [p for p in K['lmh_rear'] if p['tag'] != 'inside'] + deck:          # lifted where the car's own tail would come through
    if p['kind'] == 'paint':
        q = p['pos'].copy(); up = np.array([max([by[j] * (1 - np.hypot(*(poke[j, :2] - a[:2])) / .12) for j in J if abs(poke[j, 2] - a[2]) < .035], default=0.) if J else 0. for a, J in zip(q, near.query_ball_point(q[:, :2], .10))]) * (p['nrm'][:, 2] > .2); q[:, 2] += up; most = max(most, up.max()); p = dict(p, pos=q)
    O.append(p)
print('the tail came through the deck of the Le Mans at %d of %d points; lifted by at most %.1f mm' % (k.sum(), len(k), most * 1e3))
K['lmh_rear'] = O + [p for p in K['lmh_rear'] if p['tag'] == 'inside'] + [backs(p) for p in deck]; K['lmh_body'] = H + [p for p in K['lmh_body'] if 'trunklid_glass_lmh' in p['tag']]
for k in ('chr_hood', 'y16_chrear', 'chr_body', 'c20_trim', 'wid_hood', 'wid_body', 'wid_lip'): del K[k]          # versions of a trim, and what was only the car's own piece with an arch on it
K.update(F); K['gt_front'], K['gt_skirt_l'], K['gt_skirt_r'], K['gt_wing'] = (G[k] for k in ('front', 'skirt_l', 'skirt_r', 'wing'))
def tidy(p):
    """the points a cut piece no longer uses"""
    if isinstance(p['bone'], np.ndarray) or len(np.unique(p['tris'])) == len(p['pos']): return p
    u, j = np.unique(p['tris'], return_inverse=True); return dict(p, tris=j.reshape(-1, 3), **{k: v[u] for k, v in p.items() if k != 'tris' and isinstance(v, np.ndarray) and len(v) == len(p['pos'])})
CAR['parts'] = [tidy(p) for p in D if len(p['tris'])]; HARD['parts'] = [tidy(p) for p in HARD['parts'] if len(p['tris'])]; os.makedirs(new, exist_ok=True)
for k in K: K[k] = [lean(p) for p in K[k] if len(p['tris'])]
for k in F: print(f'{k}: {sum(len(p["tris"]) for p in K[k])} triangles, |x| y z from {box(solid(K[k]))[0]} to {box(solid(K[k]))[1]}')
for k in ('lmh_hood', 'lmh_body', 'lmh_skirt_l', 'alp_hood', 'alp_front', 'alp_rear', 'wid_wing', 'wid_rear'): print(f'{k}: {sum(len(p["tris"]) for p in K[k])} triangles')
print('renumbered, cm2:', {k: round(v) for k, v in sorted(DONE.items())}); print(len(K), 'shapes:', *K)
for n, v in (('parts.pkl', CAR), ('coupe-parts.pkl', HARD), ('kits.pkl', K)): pickle.dump(v, open(new + '/' + n, 'wb'))
