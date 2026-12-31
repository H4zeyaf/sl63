"""Pictures of a car model with the game's own materials: colour, metal and roughness of every surface number, and the detail sheets.

  python -I game_look.py <model.zft> <virt> <folder with the sheets as png> <surfaces.json> <out prefix> <blender.exe> "x,y,z,tx,ty,tz,lens;..." [--hide bone,bone] [--open bone:angle:y:z] [--level 0]

surfaces.json: from the game's _common/ tables (presetmaterialtemplate -> materialpresetpalettes -> materialpalettes and albedopalettes).
Close to the game, not the same: no dirt, no wear, and what the game does with uncoloured plastic is a guess.
"""
import argparse, json, os, subprocess, sys; sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
SIDE = r'''
import bpy, sys, numpy as np, json; from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; D = np.load(a[0], allow_pickle=False); views = a[1]; out = a[2]; G = json.loads(str(D['groups'])); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
for i, g in enumerate(G):
    P, N, U, C, M = (D['%s%d' % (k, i)] for k in 'PNUCM'); n = len(P); me = bpy.data.meshes.new('m'); me.vertices.add(n); me.vertices.foreach_set('co', P.ravel()); me.loops.add(n); me.loops.foreach_set('vertex_index', np.arange(n)); me.polygons.add(n // 3); me.polygons.foreach_set('loop_start', np.arange(0, n, 3)); me.update(); uv = me.uv_layers.new(name='u'); uv.data.foreach_set('uv', U.ravel()); me.polygons.foreach_set('use_smooth', np.ones(n // 3, bool)); me.normals_split_custom_set(N.tolist())
    for k, v in (('c', C), ('m', M)): at = me.color_attributes.new(k, 'FLOAT_COLOR', 'CORNER'); at.data.foreach_set('color', np.c_[v, np.ones(n)].astype('f').ravel())
    ob = bpy.data.objects.new('o', me); sc.collection.objects.link(ob); mt = bpy.data.materials.new('x'); mt.use_nodes = True; mt.use_backface_culling = True; me.materials.append(mt); T = mt.node_tree; nd, ln = T.nodes, T.links; b = nd['Principled BSDF']; attr = lambda s: (lambda q: (setattr(q, 'attribute_name', s), q)[1])(nd.new('ShaderNodeAttribute')); c, m = attr('c'), attr('m'); sep = nd.new('ShaderNodeSeparateColor'); ln.new(m.outputs['Color'], sep.inputs[0])
    if g['glass']: b.inputs['Alpha'].default_value, b.inputs['Base Color'].default_value = {'red': (.55, (.30, .002, .002, 1)), 'amber': (.45, (.35, .10, .0, 1))}.get(g['glass'], (.25, (.02, .03, .03, 1))); b.inputs['Roughness'].default_value = .03; mt.surface_render_method = 'BLENDED'; continue
    ln.new(sep.outputs[0], b.inputs['Metallic']); base = c.outputs['Color']; rough = nd.new('ShaderNodeMath'); rough.operation = 'ADD'; rough.inputs[1].default_value = 0; ln.new(sep.outputs[1], rough.inputs[0]); um = nd.new('ShaderNodeUVMap'); um.uv_map = 'u'
    def tex(f): t = nd.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(f, check_existing=True); t.image.colorspace_settings.name = 'Non-Color'; ln.new(um.outputs[0], t.inputs[0]); s = nd.new('ShaderNodeSeparateColor'); ln.new(t.outputs[0], s.inputs[0]); return t, s
    if g['normal']:
        t, s = tex(g['normal']); inv = nd.new('ShaderNodeMath'); inv.operation = 'SUBTRACT'; inv.inputs[0].default_value = 1; ln.new(s.outputs[1], inv.inputs[1]); cb = nd.new('ShaderNodeCombineColor'); ln.new(s.outputs[0], cb.inputs[0]); ln.new(inv.outputs[0], cb.inputs[1]); ln.new(s.outputs[2], cb.inputs[2]); nm = nd.new('ShaderNodeNormalMap'); nm.uv_map = 'u'; ln.new(cb.outputs[0], nm.inputs['Color']); ln.new(nm.outputs[0], b.inputs['Normal'])
    if g['detail']:          # third channel: how open a place is
        t, s = tex(g['detail']); mx = nd.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.inputs[0].default_value = 1; ln.new(base, mx.inputs[6]); g2 = nd.new('ShaderNodeCombineColor'); [ln.new(s.outputs[2], g2.inputs[k]) for k in range(3)]; ln.new(g2.outputs[0], mx.inputs[7]); base = mx.outputs[2]
        ad = nd.new('ShaderNodeMath'); ad.operation = 'MULTIPLY_ADD'; ln.new(s.outputs[0], ad.inputs[0]); ln.new(sep.outputs[2], ad.inputs[1]); ln.new(sep.outputs[1], ad.inputs[2]); rough = ad
    else: q = nd.new('ShaderNodeMath'); q.operation = 'MULTIPLY_ADD'; q.inputs[0].default_value = .5; ln.new(sep.outputs[2], q.inputs[1]); ln.new(sep.outputs[1], q.inputs[2]); rough = q
    ln.new(base, b.inputs['Base Color']); ln.new(rough.outputs[0], b.inputs['Roughness'])
    ge, tr, mx2 = (nd.new('ShaderNode' + k) for k in ('NewGeometry', 'BsdfTransparent', 'MixShader')); ln.new(ge.outputs['Backfacing'], mx2.inputs[0]); ln.new(b.outputs[0], mx2.inputs[1]); ln.new(tr.outputs[0], mx2.inputs[2]); ln.new(mx2.outputs[0], next(x for x in nd if x.type == 'OUTPUT_MATERIAL').inputs[0])          # fronts only, as the game draws. Cycles doesn't know use_backface_culling
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; wn = w.node_tree; tc = wn.nodes.new('ShaderNodeTexCoord'); sx = wn.nodes.new('ShaderNodeSeparateXYZ'); wn.links.new(tc.outputs['Generated'], sx.inputs[0]); r = wn.nodes.new('ShaderNodeValToRGB'); mr = wn.nodes.new('ShaderNodeMapRange'); mr.inputs[1].default_value = -1; wn.links.new(sx.outputs[2], mr.inputs[0]); wn.links.new(mr.outputs[0], r.inputs[0]); e = r.color_ramp.elements; e[0].position = .0; e[0].color = (.10, .09, .08, 1); e[1].position = 1; e[1].color = (.35, .55, .95, 1)
for p, col in ((.485, (.16, .15, .13, 1)), (.51, (.95, .97, 1, 1)), (.62, (.65, .8, 1, 1))): q = e.new(p); q.color = col
wn.links.new(r.outputs[0], wn.nodes['Background'].inputs[0]); wn.nodes['Background'].inputs[1].default_value = .9
s = bpy.data.lights.new('s', 'SUN'); s.energy = 3.2; s.angle = .05; so = bpy.data.objects.new('s', s); sc.collection.objects.link(so); cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = .02
sc.render.engine = 'CYCLES'; sc.cycles.samples = 40; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 5; sc.render.resolution_x, sc.render.resolution_y = 1100, 700; sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'
try:
    pr = bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type = 'OPTIX'; pr.get_devices(); [setattr(d, 'use', True) for d in pr.devices]; sc.cycles.device = 'GPU'
except Exception as x: print('no graphics card for this:', x)
for i, v in enumerate(views.split(';')):
    q = [float(x) for x in v.split(',')]; co.location = q[:3]; d = Vector(q[3:6]) - co.location; co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler(); cam.lens = q[6]; f = Vector((d.x, d.y, 0)).normalized(); so.rotation_euler = (Vector((f.x + f.y * .8, f.y - f.x * .8, -1.1))).to_track_quat('-Z', 'Y').to_euler(); sc.render.filepath = out + '%d.png' % i; bpy.ops.render.render(write_still=True)
'''
def surfaces(path): return {int(k): v for k, v in json.load(open(path)).items()}
def look(s, S, paint=(.35, .02, .02)):
    """colour, metal, roughness (low, range)"""
    o = S.get(int(s)); lin = lambda c: tuple(((x / 255) / 12.92 if x < 11 else ((x / 255 + .055) / 1.055) ** 2.4) for x in c)
    if s in (0, 1, 2, 3, 5, 59, 60, 62, 80): return paint, (0, .12, .05)
    if o is None: return (.08,) * 3, (0, .4, .2)
    m = (o['metal'][0] + o['metal'][1]) / 2; none = tuple(o['col']) == (115, 75, 36); c = ((.56, .55, .54) if m > .5 else (.13, .125, .12)) if none else tuple(max(x, .012) for x in lin(o['col'])); return c, (m, o['rough'][0], o['rough'][1] - o['rough'][0])
def main():
    from zft_write import Zft, decode, single_bone
    a = argparse.ArgumentParser(); [a.add_argument(x) for x in ('model', 'virt', 'sheets', 'surfaces', 'out', 'blender', 'views')]; a.add_argument('--hide', default=''); a.add_argument('--open', default=''); a.add_argument('--level', type=int, default=0); a.add_argument('--wheels', help='.npz with stand-in wheels: P, N (three points a triangle), C colour, M metal roughness range'); a = a.parse_args(); z = Zft(a.model, int(a.virt)); nm = [b['name'] for b in z.bones]; S = surfaces(a.surfaces); hide = [nm.index(b) for b in a.hide.split(',') if b]; G = {}
    for i, g in enumerate(z.lod[a.level]):
        m = z.mats[g['mat']]; sh = m['shader']; d = decode(z, g); t = d['tris']
        if len(t) < 2 or sh not in (0x4aa38282, 0x476ac73a, 0x03b27476, 0x389206d1, 0xfa9cc069, 0x4d2b05e7, 0x29648098): continue
        glass = sh in (0x389206d1, 0xfa9cc069); b = d['bone'][t[:, 0]] if 'bone' in d else np.full(len(t), single_bone(z, g)); t = t[~np.isin(b, hide)]
        if not len(t): continue
        tint = d['c25'][t[:, 0], 0] if sh == 0x389206d1 and 'c25' in d else np.zeros(len(t), int); whole = t
        for kind, t in [(k, whole[m]) for k, m in (('red', tint == 14), ('amber', tint == 10), ('clear' if glass else False, (tint != 14) & (tint != 10))) if m.any()]:
            f = lambda k: next((os.path.join(a.sheets, '%016x.png' % v[1]) for q, v in m['tex'].items() if q == k and v and os.path.exists(os.path.join(a.sheets, '%016x.png' % v[1]))), ''); key = (f(0x84c69350), f(0x4d56d7fe), kind); s = d['c24'][t[:, 0], 3]; C = np.zeros((len(t), 3)); M = np.zeros((len(t), 3))
            for u in np.unique(s): c, r = look(u, S); C[s == u] = c; M[s == u] = r
            if glass and sh == 0x389206d1: C[:] = (.4, .02, .02)
            U = d['uv28'][t].reshape(-1, 2).astype(float) * [1, -1] + [0, 1]; G.setdefault(key, []).append((d['pos'][t].reshape(-1, 3), d['nrm'][t].reshape(-1, 3), U, np.repeat(C, 3, 0), np.repeat(M, 3, 0)))
    if a.wheels: w = np.load(a.wheels); G['', '', False] = G.get(('', '', False), []) + [(w['P'], w['N'], np.zeros((len(w['P']), 2)), w['C'], w['M'])]
    o = {}; L = []
    for i, (k, v) in enumerate(G.items()): L.append(dict(normal=k[0], detail=k[1], glass=k[2])); [o.__setitem__('PNUCM'[j] + str(i), np.concatenate([x[j] for x in v]).astype('f')) for j in range(5)]
    f = a.out + '.npz'; np.savez(f, groups=json.dumps(L), **o); py = a.out + '_view.py'; open(py, 'w').write(SIDE); r = subprocess.run([a.blender, '-b', '--factory-startup', '--python', py, '--', f, a.views, a.out], capture_output=True, text=True); print(r.stdout[-300:] if 'Error' in r.stdout + r.stderr else 'ok', [x for x in (r.stdout + r.stderr).split('\n') if 'Error' in x or 'no graphics' in x][:4])
if __name__ == '__main__': main()
