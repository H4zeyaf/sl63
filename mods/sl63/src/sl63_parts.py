"""Step 1 of the SL63: every piece of the BeamNG car in the Zion Cabrio's place, with its surface and joint.

  python -I mods/sl63/src/sl63_parts.py <open.pkl> <closed.pkl> <out parts.pkl>

The body is that of the open config (SL63.pc), the soft top that of the closed one (SL63 US.pc), cut into the three panels that fold
(see sl63_roof.py). The flat cover of the open config waits COVER_DROP under its place and rises when the top is down.
"""
import collections, json, os, pickle, sys; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); ROOT = os.path.abspath(HERE + '/../../..').replace('\\', '/')
sys.path[:0] = [ROOT + '/src/car-tools', ROOT + '/mods/amg-gt63/src', HERE]
import numpy as np
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
from zft import Zft
from crash_joints import places
from gt63_parts import people, specks, front_sheet, largest
import sl63_top
from sl63_frame import S, MOVE, TURN, game, gy, gz, DONOR, VIRT, COVER_DROP, JOINT, FOLD, LEVELS, parked

HIDE = ('wheel', 'tire', 'caliper', 'brake_disc', 'hub_', 'lowerarm', 'upperarm', 'tierod', 'steeringbox', 'swaybar', 'shock', 'spring', 'strut_', 'halfshaft', 'driveshaft', 'subframe', 'transmission', 'transfercase',
        'fueltank', 'radsupport', 'gauges_screen1_needle', 'gauges_screen1_symbols', 'headup', 'windshield_int', 'wipers', 'roof')
HIDE_ONE = ('diff', 'diff_F')
PICTURE = ('intsymbs', 'intsymbs_static', 'stitches', 'enginesymbs')
# material -> surface, outside and in the cabin
OUT = dict(paint='00', plastic='09', glossy_rough='09', glossy='09', silver_rough='1f', carbon='09', main='09', metal='1f', exttrim='1f', logo='1f', grille_hexa='09', heatshield='1f',
           engine_block='08', engine_etk='08', mechanical_vivace='08', vivace_engine='08', darkred='30', red='30', etk_common_acc='09', leather_black='2c', glass='09', roof_fabric='d5')
IN = dict(plastic='2c', glossy_rough='2c', glossy='2c', silver_rough='1f', carbon='2c', metal='1f', leather_black='2c', interior_leather='2c', inttrim='1f', speaker='1f', cabin='2c', seatbelt='09',
          hazard='09', red='30', logo='1f', grille_hexa='09', perfo='2c', esc_switch='1f', exh_switch='1f', paint='00', main='09')
CABIN_MATS = ('interior_leather', 'leather_black', 'inttrim', 'speaker', 'cabin', 'seatbelt', 'hazard')          # in the body's one mesh these are inside

def cabin_surface(mesh, mat):
    if mesh == 'steeringwheel' and mat in ('interior_leather', 'leather_black', 'perfo'): return 'b5'
    if mesh.startswith('seat_') and mat == 'interior_leather': return '2e'
    return IN.get(mat, '2c')

def metal(uv):
    """which triangles of the car's underside are bare metal in the mod's own picture (its materials point there)"""
    from PIL import Image; m = np.asarray(Image.open(ROOT + '/mods/sl63/source/mod/vehicles/SL63/textures/shared/etkc/main/etkc_main_m.data.DDS').convert('L')); u = uv.mean(1); return m[((1 - u[:, 1]) % 1 * m.shape[0]).astype(int) % m.shape[0], (u[:, 0] % 1 * m.shape[1]).astype(int) % m.shape[1]] > 100

def shells(v):
    """the separate pieces of a shape: (which piece each triangle is in)"""
    _, i = np.unique(np.round(v.reshape(-1, 3) * 2e3).astype(int), axis=0, return_inverse=True); i = i.reshape(-1, 3); m = i.max() + 1
    return connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 2]])), (m, m)), False)[1][i[:, 0]]

def split(v, n, f):
    """cut triangles (t x 3 x 3) where f (of a point) changes sign. -> (below), (above), each (v, n)"""
    s = f(v.reshape(-1, v.shape[2])).reshape(-1, 3); out = []
    for sg in (-1, 1):
        d = sg * s; whole = (d >= 0).all(1); cross = ~whole & (d > 0).any(1); V, N = [v[whole]], [n[whole]]; nv, nn = [], []
        for i in np.flatnonzero(cross):
            P, Q = [], []
            for k in range(3):
                a, b = k, (k + 1) % 3
                if d[i, a] >= 0: P.append(v[i, a]); Q.append(n[i, a])
                if (d[i, a] >= 0) != (d[i, b] >= 0): t = d[i, a] / (d[i, a] - d[i, b]); P.append(v[i, a] + (v[i, b] - v[i, a]) * t); q = n[i, a] + (n[i, b] - n[i, a]) * t; Q.append(q / (np.linalg.norm(q) + 1e-12))
            for k in range(1, len(P) - 1): nv.append((P[0], P[k], P[k + 1])); nn.append((Q[0], Q[k], Q[k + 1]))
        if nv: V.append(np.array(nv)); N.append(np.array(nn))
        out.append((np.concatenate(V), np.concatenate(N)))
    return out

def finer(v, n, most):
    """triangles cut in halves until no edge is longer than most (metres): cloth has to bend"""
    while True:
        e = np.linalg.norm(v - np.roll(v, -1, 1), axis=2); k = e.argmax(1); i = np.arange(len(v)); b = e.max(1) > most
        if not b.any(): return v, n
        r = (i[:, None], (k[:, None] + np.arange(3)) % 3); V, N = v[r][b], n[r][b]; m = (V[:, 0] + V[:, 1]) / 2; q = N[:, 0] + N[:, 1]; q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12; s = lambda a, b_, c: np.stack([a, b_, c], 1)
        v = np.concatenate([v[~b], s(V[:, 0], m, V[:, 2]), s(m, V[:, 1], V[:, 2])]); n = np.concatenate([n[~b], s(N[:, 0], q, N[:, 2]), s(q, N[:, 1], N[:, 2])])

FACES = ROOT + '/mods/sl63/work/screens/faces.npz'
def screens(src):
    """the two displays: the mod's own pictures as shapes (sl63_face.py), where its own places on them put them. The printed sheet 1 mm before the pane, layer over layer, and 1.4 mm before that the live one, which the game draws on"""
    F = np.load(FACES); out = []; B = {(p['mesh'], p['mat']): p for p in pickle.load(open(src, 'rb'))}
    for name, key in (('gauges', ('SL63_gauges_screen1', 'SL63_gauges_screen1')), ('middle', ('SL63_GPS_screen', 'SL63_GPS_overlay'))):
        p = B[key]; v = game(p['pos'].reshape(-1, 3)); uv = np.asarray(p['uv'], float).reshape(-1, 2); A, *_ = np.linalg.lstsq(np.c_[uv, np.ones(len(uv))], v, rcond=None); d = np.linalg.norm(np.c_[uv, np.ones(len(uv))] @ A - v, axis=1); k = d < .003; A, *_ = np.linalg.lstsq(np.c_[uv, np.ones(len(uv))][k], v[k], rcond=None); d = np.linalg.norm(np.c_[uv, np.ones(len(uv))] @ A - v, axis=1)[k].max(); assert k.mean() > .45 and d < .002, (name, k.mean(), d)
        n = np.cross(A[0], A[1]); n /= np.linalg.norm(n); n *= -np.sign(n[1]); print('%s: %.1f x %.1f cm a picture, off the pane at most %.1f mm, faces %s' % (name, 100 * np.linalg.norm(A[0]), 100 * np.linalg.norm(A[1]), 1000 * d, n.round(2)))
        for far in ('', '_far'):
            f = lambda x: F[f'{name}{far}_{x}']; W, H = f('size'); on = lambda q, gap: np.c_[q[:, 0] / W, 1 - q[:, 1] / H, np.ones(len(q))] @ A + np.outer(gap, n)
            for q, t, u, gap, live in ((f('pos'), f('tris'), f('uv'), .0010 + .00005 * f('layer'), False), (f('live_pos'), f('live_tris'), f('live_uv'), np.full(len(f('live_pos')), .0024), True)):
                q = on(q, gap); q[:, 0] = np.clip(q[:, 0], v[:, 0].min() + .0005, v[:, 0].max() - .0005); w = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]) @ n; out.append(dict(pos=q, nrm=np.tile(n, (len(q), 1)), tris=np.where((w < 0)[:, None], t[:, ::-1], t), uv=u, live=live, far=bool(far)))
    return out
def main():
    src_open, src_closed, out = sys.argv[1:4]; UV = {}; bake = None; P = []; lamps = collections.defaultdict(list); left_out = collections.Counter(); seen = set()
    def put(kind, surf, bone, v, n, tag):
        """v, n: (triangles x 3 x 3) in the game's frame"""
        if not len(v): return
        q = v.reshape(-1, 3); P.append(dict(kind=kind, surf=surf, bone=bone, pos=q, nrm=n.reshape(-1, 3), tris=np.arange(len(q)).reshape(-1, 3), tag=tag))
    def emit(joint, v, n, tag):
        if len(v): put('emit', 'ff', joint, v, n, tag); lamps[joint].append(v.reshape(-1, 3))
    told = collections.defaultdict(lambda: np.zeros(2, int))
    def shine(joint, v, n, level, tag):
        """a glowing shape whose triangles have a brightness of their own: one part per step of LEVELS"""
        k = np.abs(np.log(np.maximum(level, 1e-3))[:, None] - np.log(LEVELS)).argmin(1)
        for i in np.unique(k): put('emit', 'L%d' % i, joint, v[k == i], n[k == i], tag)
    def load(path, only=None):
        for p in pickle.load(open(path, 'rb')):
            m = p['mesh'].replace('SL63_', ''); mat = p['mat'].replace('SL63_', '').split('.')[0]
            if only and m not in only: continue
            v = p['pos'].astype(float); f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); l = np.linalg.norm(f, axis=1); ok = l > 1e-10; v, f, l = v[ok], f[ok], l[ok]
            if not len(v): continue
            key = (p['mesh'], p['mat'], len(v), round(float(v.sum()), 2))
            if key in seen: continue
            seen.add(key)
            if p['nrm'] is None: n = np.repeat((f / l[:, None])[:, None], 3, 1)
            else: n = p['nrm'][ok] / (np.linalg.norm(p['nrm'][ok], axis=2)[:, :, None] + 1e-12)
            flip = (f[:, None] * n).sum((1, 2)) < 0; v[flip] = v[flip][:, ::-1]; n[flip] = n[flip][:, ::-1]          # a triangle's front is where its normals point
            u = None if p.get('uv') is None else p['uv'][ok].copy()
            if u is not None: u[flip] = u[flip][:, ::-1]
            UV['now'] = u; yield m, mat, v, n          # still in BeamNG's frame; UV: the same triangles' places in the material's picture
    G = lambda v, n: (game(v), n * TURN)

    # ---- the body shape is one mesh for inside and outside: which of its pieces belong to the cabin
    body = [(*x, UV['now']) for x in load(src_open, ('body',))]; V = np.concatenate([x[2] for x in body]); k = shells(V); lo, hi = np.full((k.max() + 1, 3), 9.), np.full((k.max() + 1, 3), -9.)
    np.minimum.at(lo, k, V.min(1)); np.maximum.at(hi, k, V.max(1)); inner = ((lo[:, 0] > -.80) & (hi[:, 0] < .80) & (lo[:, 1] > -.85) & (hi[:, 1] < 1.30) & (lo[:, 2] > .15) & (hi[:, 2] < 1.20))[k]
    at = 0
    for m, mat, v, n, uv in body:
        i = inner[at:at + len(v)]; at += len(v); gv, gn = G(v, n)
        if mat in PICTURE: left_out[m] += len(v); continue
        if mat == 'lighttexture': emit('interiorlight', gv, gn, 'domelight'); continue
        if mat == 'speaker':          # the one in the boot's side wall is a black cover, not metal
            r = v.mean(1)[:, 1] > 1.5; put('cabin', '2c', 'interior', gv[r], gn[r], 'interior'); gv, gn = gv[~r], gn[~r]
        if mat in CABIN_MATS: put('cabin', cabin_surface('body', mat), 'interior', gv, gn, 'interior'); continue
        if i.any(): s = cabin_surface('body', mat); put('paint' if s == '00' else 'cabin', s, 'interior', gv[i], gn[i], 'interior')
        if (~i).any(): s = OUT.get(mat, '09'); put('paint' if s == '00' else 'trim', s, 'bodyshell', gv[~i], gn[~i], 'floor' if mat == 'main' else 'body')
        if mat == 'main' and (~i).any(): f = metal(uv[~i]); q = P.pop(); [put('trim', '09', 'bodyshell', gv[~i][k], gn[~i][k], t) for t, k in (('floor', ~f), ('floor_metal', f))]          # the underside: underseal and bare metal, see sl63_wreck.py

    seats = collections.defaultdict(list)
    for m, mat, v, n in load(src_open):
        if m == 'body': continue
        if m == 'roof_closed':          # the flat cover over the folded top
            gv, gn = G(v, n)
            if mat == 'roof_fabric': put('trim', 'd5', 'roof_cover', gv - [0, 0, COVER_DROP], gn, 'roofcover'); continue
            for s, k in (('l', v.mean(1)[:, 0] > 0), ('r', v.mean(1)[:, 0] <= 0)): put('trim', OUT.get(mat, '09'), JOINT['flap_' + s], gv[k], gn[k], 'softtop')          # the two flaps beside the rear seats: parts of their own on the real car too
            continue
        if m.startswith(HIDE) or m in HIDE_ONE or mat in PICTURE or m.endswith('_int'): left_out[m] += len(v); continue
        v, n = G(v, n); c = v.mean(1); sd = 'l' if c[:, 0].mean() < 0 else 'r'; side = 'dside_f' if sd == 'l' else 'pside'
        def parts(mask): return v[mask], n[mask]
        def by_side(mask=None):
            for s, k in (('l', c[:, 0] < 0), ('r', c[:, 0] >= 0)):
                if mask is not None: k = k & mask
                if k.any(): yield s, v[k], n[k]
        def trim(bone, surf=None, tag=None):
            s = surf or OUT.get(mat, '09'); put('paint' if s == '00' else 'trim', s, bone, v, n, tag or m)
        def cabin(bone, surf=None):
            s = surf or cabin_surface(m, mat); put('paint' if s == '00' else 'cabin', s, bone, v, n, m)

        if m == 'windshield': put('glass', '', 'windscreen', v, n, m)
        elif m.startswith('doorglass_'): put('glass', '', f'window_{sd}f', v, n, m)
        elif m.startswith('sideglass_'):
            if mat == 'glass': put('glass', '', f'window_{sd}r', v, n, m)
            else: trim(f'window_{sd}r', '09')
        # ---- lamps
        elif m.startswith('headlightglass_'):
            k = largest(v) & front_sheet(v, n, c, False); put('lamp_glass', (2, 4), f'headlight_{sd}_glass', *parts(k), m)
        elif m.startswith('headlightframe_'): trim(f'headlightcase_{sd}f', '17' if mat == 'silver_rough' else '09', 'headlightframe'); P[-1]['kind'] = 'lamp'
        elif m.startswith('headlight_'):
            if mat in ('lowhigh_F', 'fog_F'): emit(f'headlight_{sd}', v, n, m)
            elif mat == 'high_F': emit(f'headlight_hi_{sd}', v, n, m)
            elif mat == 'run_F': emit(f'drlight_{sd}f', v, n, m)
            elif mat.startswith('runsig'):          # the strip that is daytime light and blinker at once: its outer part blinks
                x = np.abs(c[:, 0]); o = x > np.percentile(x, 45); emit(f'indicator_{sd}f', *parts(o), m); emit(f'drlight_{sd}f', *parts(~o), m)
            else: put('lamp', '09', f'headlightcase_{sd}f', v, n, m)
        elif m.startswith('taillightglass_'):
            red = mat == 'glass_red'
            if red: v, n = specks(v, n); c = v.mean(1)
            k = front_sheet(v, n, c, True); put('lamp_glass', (14 if red else 2, 5), f'taillight_{sd}_glass', *parts(k), m)
        elif m.startswith('taillightframe_'): put('lamp', {'logo': '82'}.get(mat, '07'), 'bodyshell', v, n, m)
        elif m.startswith('taillight_'):
            if mat in ('brake', 'runbrake'):          # as on the real car (the author's photos): the upper row is the tail light and brightens on the brakes, the lower one is dark until then
                j = f'taillight_{sd}' if mat == 'runbrake' else f'brakelight_{sd}'; f = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-12; to_eye = np.array([-.45 if sd == 'l' else .45, -.85, .28]); shine(j, v, n, .18 + .82 * np.clip(f @ to_eye, 0, 1) ** 1.5, 'prism'); lamps[j].append(v.reshape(-1, 3))          # prisms: their faces to the back bright, their sides dim
            elif mat in ('rearlights_runbrake_bake', 'rearlights_brake_bake'):          # the housing: how much of the light falls on it is painted in the mod's own picture
                if 'brake_bake' in mat and 'run' not in mat:          # only around the brakes, where the real one is a pool of red. Behind the upper row it was a slab that filled the gaps (build 08 and 09): .18 of the segments is the least the game's picture can show
                    if bake is None: from PIL import Image; from scipy.ndimage import gaussian_filter; bake = (np.asarray(Image.open(ROOT + '/mods/sl63/source/mod/vehicles/SL63/textures/main/exterior/lights/bakes/SL63_lights_R_bake.png').convert('RGB'))[:, :, 0] / 255.) ** 2.2; m_ = (bake > .003).astype(float); bake = gaussian_filter(bake * m_, 5) / np.maximum(gaussian_filter(m_, 5), .02)          # smoothed inside each painted piece, the black between them left out
                    a, b = finer(np.concatenate([v, UV['now'] * 1e-6], 2), n, .006); uv = a[..., 3:] * 1e6; x = bake[np.clip(((1 - uv[..., 1]) % 1 * 1024).astype(int), 0, 1023), np.clip((uv[..., 0] % 1 * 1024).astype(int), 0, 1023)]          # the place in the picture is cut along with the triangles, too small to count as length
                    q = np.concatenate([a[..., :3], x[..., None]], 2); far_ = len(q); _, (a, b) = split(q.reshape(-1, 3, 4), b, lambda _, x=x: x.reshape(-1) - .035); told[mat] += np.array([len(a), far_])          # cut along the line where the light ends: no ragged edge
                    shine(f'brakelight_{sd}', a[..., :3] + b * .0007, b, np.clip(.18 + (a[..., 3].mean(1) - .045) * .5, .18, .25), 'housing')
                put('lamp', '07', 'bodyshell', v, n, m)          # the glow lies .7 mm above it
            elif mat.startswith('runsig'): emit(f'indicator_{sd}r', v, n, m)
            elif mat == 'reverse': emit(f'reversinglight_{sd}', v, n, m)
            else: put('lamp', '07', 'bodyshell', v, n, m)
        # ---- the boot lid and what is on it
        elif m.startswith(('trunk', 'spoiler')):
            if mat == 'brake':          # third brake light
                for s, a, b in by_side(): emit_to = 'brakelight_m1'; put('emit', 'ff', emit_to, a, b, 'chmsl'); lamps[emit_to].append(a.reshape(-1, 3))
            elif mat == 'glass_red': put('lamp_glass', (14, 5), 'boot_mesh', v, n, 'chmsl')
            elif mat == 'leather_black': put('cabin', '31', 'boot_mesh', v, n, m)
            elif m.startswith('spoiler'): s = OUT.get(mat, '09'); put('paint' if s == '00' else 'trim', s, 'spoiler', v, n, m)          # turns by itself, with its arms: src/car-tools/spoiler.h
            else:          # in the mod the gas struts and the hinges' arms are part of the lid and swing out through the wings with it. Here their lower ends stay on the body: sl63_build.stretched()
                j = shells(v); q = (v - MOVE) / S * TURN; q[..., 0] = np.abs(q[..., 0]); lo, hi = np.full((j.max() + 1, 3), 9.), np.full((j.max() + 1, 3), -9.); np.minimum.at(lo, j, q.min(1)); np.maximum.at(hi, j, q.max(1))
                small = (m == 'trunk') & (lo[:, 0] > .55) & (hi[:, 0] < .62) & (lo[:, 1] > 1.63) & (hi[:, 2] < .925); strut = (small & (lo[:, 2] < .65))[j]; arm = (small & (hi[:, 1] < 1.74) & (lo[:, 2] > .65))[j]; s = OUT.get(mat, '09')
                put('trim', s, 'boot_mesh', v[strut], n[strut], 'strut'); put('trim', '1f', 'boot_mesh', v[arm], n[arm], 'hinge'); r = ~strut & ~arm; put('paint' if s == '00' else 'trim', s, 'boot_mesh', v[r], n[r], m)
                if strut.any() or arm.any(): print('stays between body and boot lid:', mat, 'strut', int(strut.sum()), 'arm', int(arm.sum()))
        elif m.startswith('hood'): trim('bonnet_mesh')
        elif m.startswith(('fender_', 'fenderbadge_')): trim(f'wing_{sd}f')
        elif m.startswith('bumper_F'): trim('bumper_f')
        elif m.startswith(('bumper_R', 'exhausttips')):
            if mat == 'glass_red': put('lamp_glass', (14, 5), 'bumper_r', v, n, m)
            else: trim('bumper_r', '0f' if m.startswith('exhausttips') and mat == 'silver_rough' else None)
        elif m.startswith('mirrorsignal_') or m.startswith('mirrorglass_'): trim(f'mirror_{sd}', '17')          # the Zion has no blinkers in the mirrors
        elif m.startswith('mirror_mirror'): trim(f'mirror_glass_{sd}', '22')
        elif m.startswith('mirror_'): trim(f'mirror_{sd}')
        elif m == 'intmirror': put('trim', 'ab', 'mirror', v, n, m)
        elif m.startswith('door_'):
            if mat in ('interior_leather', 'leather_black', 'inttrim', 'speaker'): cabin(f'doorcard_{side}')
            elif mat == 'paint': trim(f'door_{"dside" if sd == "l" else "pside"}_f')
            else:          # black plastic and metal: of the card where it lies inward
                k = np.abs(c[:, 0]) < .76 * S; put('cabin', cabin_surface(m, mat), f'doorcard_{side}', *parts(k), m); put('trim', OUT.get(mat, '09'), f'door_{"dside" if sd == "l" else "pside"}_f', *parts(~k), m)
        elif m == 'steeringwheel': cabin('steeringwheel')
        elif m == 'signalstalk': cabin('steeringcolumn')
        elif m == 'brakepedal': cabin('brake', '1f' if mat == 'silver_rough' else '09')
        elif m == 'gaspedal': cabin('gas', '1f' if mat == 'silver_rough' else '09')
        elif m.startswith('seat_'): seats[sd].append((m, mat, v, n))
        elif m.startswith(('gauges_screen', 'GPS_screen')): cabin('interior', '09'); P[-1]['tag'] = 'gauges_screen1' if m.startswith('gauges') else 'gps_screen'
        elif m == 'shifter': cabin('interior')
        else: trim('chassis')          # engine, engine bay, exhaust, floor, arches

    # ---- seats: cushion and backrest only touch; whole pieces go to the one or the other
    for sd, L in seats.items():
        v = np.concatenate([x[2] for x in L]); k = shells(v); top = np.full(k.max() + 1, -9.); np.maximum.at(top, k, v[..., 2].max(1)); back = (top[k] > gz(.56)); at = 0
        for m, mat, a, b in L:
            j = back[at:at + len(a)]; at += len(a); s = cabin_surface(m, mat)
            if j.any(): put('cabin', s, f'seat_back_{sd}f', a[j], b[j], 'seats')
            if (~j).any(): put('cabin', s, f'seat_base_{sd}f', a[~j], b[~j], 'seats')

    # ---- the soft top, from the closed config, cut into its three folding panels
    roof = list(load(src_closed, ('roof', 'backlight'))); V = np.concatenate([x[2] for x in roof if x[0] == 'roof']); k = shells(V); canvas = k == np.bincount(k).argmax(); at = 0
    ylo, zhi = np.full(k.max() + 1, 9.), np.full(k.max() + 1, -9.); np.minimum.at(ylo, k, V[..., 1].min(1)); np.maximum.at(zhi, k, V[..., 2].max(1)); cen = np.array([V[k == i].reshape(-1, 3).mean(0) for i in range(k.max() + 1)])
    total = collections.Counter()
    for m, mat, v, n in roof:
        if m == 'backlight':
            gv, gn = G(v, n)
            if mat == 'glass': put('glass', 'windscreen_r', 'windscreen_r', gv, gn, 'backlight')
            else: put('trim', OUT.get(mat, '09'), JOINT['window'], gv, gn, 'softtop')
            continue
        j = k[at:at + len(v)]; c = canvas[at:at + len(v)]; at += len(v); surf = dict(roof_fabric='d5', leather_black='2c', silver_rough='1f', plastic='09').get(mat, '09'); kind = 'cabin' if mat == 'leather_black' else 'trim'
        if c.any():          # the cloth: cut along the two folds
            surf = '1e' if surf == '09' else surf; a, b = finer(v[c], n[c], .06)
            for y in np.linspace(*FOLD, 5): a, b = (np.concatenate(x) for x in zip(*split(a, b, lambda q: q[:, 1] - y)))          # rows of corners where it bends over
            f = a.mean(1)[:, 1] < .42; total['cloth'] += int(c.sum())
            if f.any(): put(kind, surf, JOINT['front'], *G(a[f], b[f]), 'softcloth')
            if (~f).any(): put('trim', 'd5' if surf == '2c' else surf, JOINT['front'], *G(a[~f], b[~f]), 'softcloth')          # the lining as black as the cloth where it folds          # which joints take each point along: sl63_roof.skin()
        for i in np.unique(j[~c]):          # the frame's small pieces: what reaches up moves with its panel, the rest sits in the well
            x = (~c) & (j == i); y = cen[i, 1]; who = '' if zhi[i] < .93 else 'front' if y < .45 else 'rear of it' if y < .80 else 'window' if y > 1.30 else 'frame'
            if who: surf = '09'          # black on the real car (video), and it must not shine through a fold
            put(kind, surf, JOINT.get(who, 'chassis'), *G(v[x], n[x]), 'softtop' if who else 'roofframe'); total[who or 'stays in the well'] += int(x.sum())
    for q in sl63_top.build():          # the linkage at both sides (the BeamNG car has none): sl63_top.py
        for sd in (1, -1):
            a, b = q['v'] * [sd, 1, 1], q['n'] * [sd, 1, 1]
            if sd < 0: a, b = a[:, ::-1], b[:, ::-1]
            r = q['role'] + ('_l' if sd > 0 else '_r') if q['role'] in ('flap', 'farm') else q['role']; put('trim', q['surf'], 'chassis' if r == 'body' else JOINT[r], *G(a, b), 'softfine' if q['small'] else 'softrig'); total['linkage'] += len(a)
    for p in [p for p in P if p['bone'] in (JOINT['flap_l'], JOINT['flap_r']) and p['tag'] == 'softtop']:          # the flaps swing past the eye: the mod's have no underside
        v, n = p['pos'][p['tris']], p['nrm'][p['tris']]; up = n[..., 2].mean(1) > .3; put('trim', '09', p['bone'], (v[up] - [0, 0, .009])[:, ::-1], -n[up][:, ::-1], 'softtop'); total['underside of the flaps'] += int(up.sum())
    for p in P:          # all drawn in the closed flap's place: now to where it waits
        if p['bone'] in (JOINT['flap_l'], JOINT['flap_r']): sd = 1 if p['bone'] == JOINT['flap_l'] else -1; p['pos'] = game(parked((p['pos'] - MOVE) / S * TURN, sd)); p['nrm'] = parked(p['nrm'] * TURN, sd, True) * TURN
    print('soft top, triangles:', dict(total)); print('lamp housing, small triangles that glow, of all:', {k: v.tolist() for k, v in told.items()})

    z = Zft(DONOR + '/zion2_hi.zft', VIRT[1]); W = places(z); ix = {b['name']: b['i'] for b in z.bones}; was = lambda j: W[ix[j]].copy()
    all_of = lambda f: np.concatenate([p['pos'] for p in P if f(p)])
    P, SHIFT = people(P, z, was)
    # ---- where the joints have to go
    front, rear = gy(-1.31) - was('sus_mp_car_lf')[1], gy(1.295) - was('sus_mp_car_lr')[1]
    move = [('sus_mp_car_lf', (0, front, 0)), ('sus_mp_car_rf', (0, front, 0)), ('sus_mp_car_lr', (0, rear, 0)), ('sus_mp_car_rr', (0, rear, 0)), ('interior', SHIFT),
            ('door_droop_dside_f', (0, gy(-.57) - was('door_dside_f')[1] + .02, 0)), ('door_droop_pside_f', (0, gy(-.57) - was('door_pside_f')[1] + .02, 0))]
    move += [(f'wiper_{k}_{s}f_parent', (0, -.20, -.03)) for k in ('arm', 'blade') for s in 'lr']
    to = {'boot': np.array([0, gy(1.56), gz(.98)]), 'bonnet': np.array([0, gy(-.56), gz(.89)])}
    for j in ('dials', 'handbrake_mover', 'interiorlight', 'mirror_mount', 'mod_shifter_head_attach', 'shifter_head', 'sunvisor_l_mover', 'sunvisor_r_mover'): to[j] = was(j)          # hang on 'interior' too, and stay
    at = lambda j: np.concatenate(lamps[j]).mean(0)
    for j in lamps:
        if j in ix and j != 'interiorlight': to[j] = at(j)
    lamp_front = all_of(lambda p: p['bone'] in ('headlight_l_glass', 'headlight_r_glass'))
    for s, x in (('l', -1), ('r', 1)):          # the light itself just behind the lens, or it lights the car from inside
        for j in (f'headlight_{s}', f'headlight_hi_{s}'):
            q = at(j); g = lamp_front[(lamp_front[:, 0] * x > 0) & (np.abs(lamp_front[:, 0] - q[0]) < .05)]; to[j] = np.array([q[0], g[:, 1].max() - .025, q[2]])
    for s, x in (('l', -1), ('r', 1)): to[f'mirror_{s}'] = np.array([x * .84 * S, gy(-.22), gz(.92)])
    # number plates: flat on the bumpers, at the height of the real car's
    def face(bone, z_, sg):
        q = all_of(lambda p: p['bone'] == bone and p['kind'] != 'lamp_glass'); q = q[(np.abs(q[:, 0]) < .12) & (np.abs(q[:, 2] - z_) < .05)]; return sg * (sg * q[:, 1]).max()
    to['plate_r'] = np.array([0, face('bumper_r', gz(.57), -1) - .008, gz(.57)]); to['plate_f'] = np.array([0, face('bumper_f', gz(.38), 1) + .008, gz(.38)])
    for j in ('platelight', 'platelight1'): to[j] = was(j) - was('plate_r') + to['plate_r']
    tips = all_of(lambda p: p['tag'].startswith('exhausttips'))
    for j in ('exhaust', 'exhaust_2', 'exhaust_3', 'exhaust_4'):
        x = 1 if was(j)[0] > 0 else -1; q = tips[tips[:, 0] * x > 0]; to[j] = (q.min(0) + q.max(0)) / 2
    front_ = all_of(lambda p: p['bone'] == 'bumper_f'); rear_ = all_of(lambda p: p['bone'] == 'bumper_r')
    print('rear end y %.3f, front end y %.3f | plates %s %s' % (rear_[:, 1].min(), front_[:, 1].max(), to['plate_f'].round(3).tolist(), to['plate_r'].round(3).tolist()))
    pickle.dump(dict(parts=P, screens=screens(sys.argv[1]), move=[(a, np.asarray(b, float)) for a, b in move], to=to, lamps={k: np.concatenate(v) for k, v in lamps.items()}), open(out, 'wb'))
    t = collections.Counter(); b = collections.Counter()
    for p in P: t[p['kind']] += len(p['tris']); b[p['bone']] += len(p['tris'])
    print('triangles', dict(t), sum(t.values())); print('joints', dict(b.most_common())); print('left out', dict(left_out.most_common()))
    print('joints the Zion lacks:', sorted({p['bone'] for p in P if p['bone'] not in ix}))
    A = np.concatenate([p['pos'] for p in P]); print('box', A.min(0).round(3).tolist(), A.max(0).round(3).tolist())
    print('lamps', {k: at(k).round(2).tolist() for k in lamps})
if __name__ == '__main__': main()
