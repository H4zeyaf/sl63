"""The right tail lamp of parts.pkl, glowing: every triangle as bright as LEVELS says, times a strength per joint, through the game's tone curve (fitted to the author's pictures: this red turns pink when it is too strong).
  python -I mods/sl63/src/lamp_view.py <parts.pkl> <out.png> <strength tail> <strength brake> ..."""
import os, pickle, subprocess, sys; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); BLENDER = 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe'
def in_blender(src, out, k):
    import bpy, numpy as np; from mathutils import Vector
    D = pickle.load(open(src, 'rb')); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.engine = 'BLENDER_EEVEE'; sc.view_settings.view_transform = 'Standard'; sc.render.resolution_x = 1300; sc.render.resolution_y = 520
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.12, .13, .15, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .6
    for i, (key, v, col, glow) in enumerate(D):
        me = bpy.data.meshes.new(key); me.vertices.add(len(v) * 3); me.vertices.foreach_set('co', v.astype('f4').ravel()); me.loops.add(len(v) * 3); me.loops.foreach_set('vertex_index', np.arange(len(v) * 3)); me.polygons.add(len(v)); me.polygons.foreach_set('loop_start', np.arange(len(v)) * 3); me.update(calc_edges=True)
        m = bpy.data.materials.new(key); m.use_nodes = True; m.use_backface_culling = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = .35
        if glow is not None: b.inputs['Base Color'].default_value = (0, 0, 0, 1); b.inputs['Emission Color'].default_value = (*glow, 1); b.inputs['Emission Strength'].default_value = 1; b.inputs['Specular IOR Level'].default_value = 0
        me.materials.append(m); sc.collection.objects.link(bpy.data.objects.new(key, me))
    cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; cam.lens = 85; p, t = (.95, -4.0, .95), (.60, -2.05, .40); co.location = p; co.rotation_euler = (Vector(t) - Vector(p)).to_track_quat('-Z', 'Y').to_euler(); sc.render.filepath = out; bpy.ops.render.render(write_still=True)
def tone(r):
    """a red (1, .004, .002) times r -> the picture's colour, linear: red bends at 1, a share of it crosses into green and blue"""
    import numpy as np; f = lambda x: x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14); return np.clip([f(.62 * r), f(.045 * r), f(.035 * r)], 0, 1)
def main():
    import numpy as np; sys.path[:0] = [HERE]; from sl63_frame import LEVELS
    P = pickle.load(open(sys.argv[1], 'rb'))['parts']; k = {'taillight_r': float(sys.argv[3]), 'brakelight_r': float(sys.argv[4])}; L = []
    for i, p in enumerate(P):
        v = p['pos'][p['tris']]
        if v[..., 0].max() < .2 or v[..., 1].min() > -1.5: continue
        if p['kind'] == 'emit': r = LEVELS[int(p['surf'][1:])] * k.get(p['bone'], 0) if p['surf'][0] == 'L' else 0; g = tone(r) if r else (.02, .004, .004)
        elif p['kind'] == 'lamp_glass': continue
        else: g = None
        L.append((str(i), v, {'paint': (.5, .5, .52), 'lamp': (.05, .004, .004)}.get(p['kind'], (.03, .03, .03)), None if g is None else tuple(map(float, g))))
    tmp = os.path.abspath(sys.argv[2]) + '.pkl'; pickle.dump(L, open(tmp, 'wb')); r = subprocess.run([BLENDER, '-b', '--factory-startup', '--python', os.path.abspath(__file__), '--', tmp, os.path.abspath(sys.argv[2]).replace('\\', '/')], capture_output=True, text=True, errors='replace'); os.remove(tmp)
    if 'Traceback' in r.stdout + r.stderr: print((r.stdout + r.stderr)[-1500:])
if __name__ == '__main__':
    if '--' in sys.argv: a = sys.argv[sys.argv.index('--') + 1:]; in_blender(a[0], a[1], None)
    else: main()
