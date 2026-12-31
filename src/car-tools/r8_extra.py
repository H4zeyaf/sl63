"""The pieces of the BeamNG mod that r8_kits.py left out (found by r8_audit.py), and those of the versions with chrome trim, the US car, the 2016 with a splitter.
python -I r8_extra.py <folder with parts.pkl, coupe-parts.pkl, kit.pkl, kits.pkl> <folder with the configurations' .pkl> <car model _hi> <GT badge picture> <out .pkl: only the shapes that are new or changed>

Badges go into the bumper or hood that hides the car's own. What the car itself has in black and a version wants in chrome lies .8 mm over the black one.
The donor has pieces for six more parts only: abt_hood, chr_hood, y16_chrear, spl_lip, chr_body, c20_trim. chr_body is the hard top and the panel between the lamps in one."""
import sys, os; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collections, pickle, re; import numpy as np; from scipy.spatial import cKDTree; from zft import Zft; from r8_kit import Place, S, lean; from r8_build import own_end; from r8_kits import SURF, DROP, backs, over_tyre
folder, conf, model, picture, out = sys.argv[1:6]; load = lambda p: pickle.load(open(p, 'rb')); D = load(folder + '/parts.pkl')['parts']; HARD = load(folder + '/coupe-parts.pkl'); GT = load(folder + '/kit.pkl'); K = load(folder + '/kits.pkl'); base = load(conf + '/audi_r8_2023_spyder.pkl')
nm = [b['name'] for b in Zft(model, 415568).bones]; at = Place(D, base); own = [dict(p) for p in D]; own_end(own, nm); cache = {}; O = collections.OrderedDict(); count = lambda L: sum(len(p['tris']) for p in L)
def mine(joint, tags, kind=None):
    """the car's own pieces that hang on a joint"""
    L = [dict(p, bone=0) for p in own if p['tag'] in tags and (p['bone'] == nm.index(joint) if not isinstance(p['bone'], np.ndarray) else (p['bone'] == nm.index(joint)).all())]; assert {p['tag'] for p in L} == set(tags), (joint, tags, {p['tag'] for p in L}); return [dict(p, kind=kind or ('paint' if p['kind'] == 'paint' else 'trim')) for p in L]
def mod(cfg, mesh, mats=None, surf=None, kind=None, grow=0.):
    """pieces of a configuration, laid on our car; mats: only these materials"""
    P = cache.setdefault(cfg, None) or load(f'{conf}/{cfg}.pkl'); cache[cfg] = P; L = []
    for p in P:
        if not re.fullmatch(mesh, p['mesh']) or mats and p['mat'] not in mats: continue
        if not mats and p['mat'] in DROP: continue
        q = at(np.asarray(p['pos'], float).reshape(-1, 3)); g = np.asarray(p['nrm'], float).reshape(-1, 3) / S; g /= np.linalg.norm(g, axis=1)[:, None] + 1e-12; t = np.arange(len(q)).reshape(-1, 3); k = np.linalg.norm(np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]), axis=1) > 1e-9; paint = p['mat'] in ('r8_paint', 'r8')
        L.append(dict(kind=kind or ('paint' if paint else 'trim'), surf=surf or ('00' if paint else SURF.get(p['mat'], '09')), bone=0, pos=q + g * grow, nrm=g, tris=t[k], tag='kit_' + p['mesh'], w=None))
    assert L, (cfg, mesh, mats); return L
def badge(cfg, name='r8_gtlogo'):
    """the GT sign: the letters of the mod's picture, cut in strips, on the two triangles that carry it"""
    from PIL import Image; I = np.asarray(Image.open(picture).convert('RGB')).min(2) > 128; h, w = I.shape; p = next(p for p in load(f'{conf}/{cfg}.pkl') if p['mesh'] == name); q = at(np.asarray(p['pos'], float).reshape(-1, 3)); uv = np.asarray(p['uv'], float).reshape(-1, 2); n = np.asarray(p['nrm'], float).reshape(-1, 3) / S; n = n.mean(0) / np.linalg.norm(n.mean(0))
    M = np.linalg.lstsq(np.c_[uv, np.ones(len(uv))], q, rcond=None)[0]; assert np.abs(np.c_[uv, np.ones(len(uv))] @ M - q).max() < .003; r0, r1 = int((1 - uv[:, 1].max()) * h), int((1 - uv[:, 1].min()) * h); c0, c1 = int(uv[:, 0].min() * w), int(uv[:, 0].max() * w); V = []
    for r in range(r0, r1):
        x = np.r_[0, I[r, c0:c1].astype(int), 0]; e = np.diff(x)
        for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0]): V.append([((c0 + a) / w, 1 - r / h), ((c0 + b) / w, 1 - r / h), ((c0 + b) / w, 1 - (r + 1) / h), ((c0 + a) / w, 1 - (r + 1) / h)])
    V = np.array(V); assert len(V) > 40, len(V); P = np.concatenate([V.reshape(-1, 2), np.ones((len(V) * 4, 1))], 1) @ M + n * .0012; i = np.arange(len(V))[:, None] * 4; t = np.concatenate([i + (0, 1, 2), i + (0, 2, 3)]); f = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]); t = np.where(((f @ n) < 0)[:, None], t[:, ::-1], t)
    return [dict(kind='trim', surf='1f', bone=0, pos=P, nrm=np.tile(n, (len(P), 1)), tris=t, tag='kit_' + name, w=None)]
rings = lambda: mine('bumper_r', ('r8_rear_bumper_black',), 'trim'); front = lambda: mine('boot_mesh', ('r8_hoodblack',), 'trim'); C16, C20 = 'audi_r8_2016_spec_2751831', 'audi_r8_2020_spec_1940138'; GLOSS = ('R8_2016_logo_silver',)
# badges on what hides the car's own
for k in ('y16_rear', 'alp_rear', 'wid_rear'): O[k] = K[k] + rings()
O['vor_rear'] = K['vor_rear'] + mod('audi_r8_2016_vorsteiner_kit', 'r8_rear_bumper_chrome', ('r8_chrome2', 'r8_bumpersymrear'), '1f'); O['gt_rear'] = GT['rear'] + rings() + badge('audi_r8_2023_gt_spec_1')
for k in ('alp_hood', 'wid_hood'): O[k] = K[k] + front()
# hoods: the ABT's without rings, the chrome one's with chrome rings
hood = mine('boot_mesh', ('r8_hood', 'r8_hoodunder', 'inside')); O['abt_hood'] = hood; O['chr_hood'] = [dict(p) for p in hood] + mod(C20, 'r8_hoodchrome', surf='1f')
# the Le Mans' own wheel arches, the widebody's bottles, turbos and their pipes in place of the plain intake pipe
liner = mod('ffasfsdas', r'r8_rear_wheelhouse_stock_[LR]_lmh', surf='0a', kind='bay'); O['lmh_body'] = K['lmh_body'] + liner + [dict(backs(p), kind='bay', surf='0a') for p in liner]
W = 'widebody_gt_2023'; O['wid_body'] = [p for p in K['wid_body'] if p['tag'] != 'r8_intake_pipe_na'] + mod(W, r'r8_(turbo|intake_pipe_turbo|downpipe_turbo)', surf='5b', kind='bay')
# the bottles stand outside on the rear fenders, as in the mod's own picture (blue there; a part has no blue). With the wing, so that another wing takes them off
O['wid_wing'] = K['wid_wing'] + mod(W, r'r8_bottle2?', surf='17')
# the splitter without the widebody's flares; the 2016's rear with chrome tips and badges. (The US car's side reflectors can't be made: a part has no red or amber surface, only the car's lamp glass has.)
O['y16_chrear'] = [p for p in K['y16_rear'] if 'exhaust' not in p['tag']] + mod(C16, 'r8_exhaust_tips_2016chr') + mod(C16, 'r8_rear_bumper_chrome', ('r8_chrome2', 'r8_bumpersymrear'), '1f'); lip = mod('audi_r8_2016_custom', 'r8_splitter'); O['spl_lip'] = lip + [backs(p) for p in lip]
# chrome: sides of the hard top (whole pieces), V10 signs and the rear badges over the black ones; for the 2020 also the edges of bumpers and skirts
gone = ('r8_flank_', 'r8_quartgrill', 'r8_tankcap'); H = [p for p in HARD['parts'] if not p['tag'].startswith(gone)]; old = cKDTree(np.concatenate([p['pos'][p['tris']].mean(1) for p in HARD['parts'] if p['tag'].startswith(gone)])); rest = []
for p in H:
    if p['tag'] == 'inside': p = dict(p, tris=p['tris'][old.query(p['pos'][p['tris']].mean(1))[0] > .004])
    rest.append(p)
O['chr_body'] = rest + [dict(p, bone=0) for p in HARD['bumper']] + mod(C20, r'(r8_flank_[LR]_chrome|r8_tankcap|r8_quartgrill2?)') + mod(C20, 'r8_v10chrome', surf='1f', grow=.0008) + mod(C20, 'r8_rear_bumper_chrome', ('r8_chrome2', 'r8_bumpersymrear'), '1f', grow=.0008)
O['c20_trim'] = mod(C20, r'r8_(front|rear)_bumper_stock_chrome', GLOSS, '1f', grow=.0008) + mod(C20, r'r8_sideskirt_stock_(L|R_)chrome', GLOSS, '1f', grow=.0008)
for k in O: O[k] = [lean(p) for p in O[k] if len(p['tris'])]; v = np.concatenate([p['pos'] for p in O[k]]); print(f'{k}: {count(O[k])} triangles (was {count(K[k]) if k in K else 0}), box {v.min(0).round(2).tolist()} {v.max(0).round(2).tolist()}')
pickle.dump(O, open(out, 'wb'))
