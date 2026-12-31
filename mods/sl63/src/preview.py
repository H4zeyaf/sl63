"""Pictures of the built close model, as the game gets it, with the soft top posed by the built clip itself (read back from the .zcd).

  python -I mods/sl63/src/preview.py <zion2_hi.zft> <va_sl63.zcd> <out folder> view@seconds ...

Wheels are stand-ins: the game puts the donor's on. The folder must be given from the project folder or in full.
"""
import json, os, subprocess, sys

BLENDER = 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe'
VIEWS = {          # name: (camera, looks at, lens in mm, doors open)
    'front_quarter': ((3.4, 4.6, 1.3), (0, .1, .05), 50), 'rear_quarter': ((-3.3, -4.6, 1.5), (0, -.3, .1), 50), 'side': ((8.0, -.3, .55), (0, -.3, .35), 55),
    'top': ((0, -.3, 8.0), (0, -.299, 0), 55), 'rear': ((0, -6.2, .75), (0, 0, .15), 60), 'front': ((0, 6.2, .55), (0, 0, .1), 60), 'above_rear': ((-2.2, -3.6, 2.4), (0, -.9, .3), 50),
    'driver': ((-.36, -.55, .72), (-.22, .8, .36), 20), 'headlight': ((1.55, 3.3, .6), (.55, 2.0, .1), 70), 'taillight': ((-1.5, -3.4, .8), (-.45, -2.0, .2), 70),
}
def in_blender(a):
    import bpy
    from mathutils import Matrix, Vector
    glb, info, out = a[0], json.load(open(a[1])), a[2]
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb); sc = bpy.context.scene
    car = [o for o in sc.objects if o.type == 'MESH']; rest = {o.name: o.matrix_world.copy() for o in car}
    try: sc.render.engine = 'BLENDER_EEVEE'
    except Exception: sc.render.engine = 'BLENDER_EEVEE_NEXT'
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (.62, .66, .72, 1); bg.inputs[1].default_value = .75
    def add(o): sc.collection.objects.link(o); return o
    for rot, e in (((.75, .25, .55), 2.6), ((1.0, -.3, -2.3), 1.4)):
        l = bpy.data.lights.new('s', 'SUN'); l.energy = e; l.angle = .2; add(bpy.data.objects.new('s', l)).rotation_euler = rot
    def mat(name, col, rough, metal=0):
        m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal; return m
    ground = mat('ground', (.36, .37, .39), .9); tyre = mat('tyre', (.012, .012, .012), .85); rim = mat('rim', (.18, .18, .19), .35, .8)
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, -.41)); bpy.context.object.data.materials.append(ground)
    for x in (-.81, .81):
        for y in (1.363, -1.333):
            for r, d, m in ((.355, .27, tyre), (.265, .285, rim), (.07, .30, tyre)):
                bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=r, depth=d, location=(x, y, -.049), rotation=(0, 1.5707963, 0)); bpy.context.object.data.materials.append(m)
    for m in bpy.data.materials:          # surfaces the viewer has no colour for
        new = {'2e': ((.028, .026, .025), .5), 'd5': ((.012, .012, .013), .95), '30': ((.09, .006, .006), .5), '31': ((.03, .03, .033), .95)}.get(m.name[:2])
        if new and ' metal ' in m.name: b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*new[0], 1); b.inputs['Roughness'].default_value = new[1]; b.inputs['Metallic'].default_value = 0
    cam = bpy.data.cameras.new('c'); co = add(bpy.data.objects.new('c', cam)); sc.camera = co; cam.clip_start = .02
    sc.render.resolution_x = 1280; sc.render.resolution_y = 760; sc.view_settings.view_transform = 'AgX'
    for shot in info['shots']:
        pos, at, lens = VIEWS[shot['view']]
        for o in car:
            T = shot['moves'].get(o.name.split('|')[0]); o.matrix_world = Matrix(T) @ rest[o.name] if T else rest[o.name]
        co.location = pos; co.rotation_euler = (Vector(at) - Vector(pos)).to_track_quat('-Z', 'Y').to_euler(); cam.lens = lens
        sc.render.filepath = f"{out}/{shot['name']}.png"; bpy.ops.render.render(write_still=True)

def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.dont_write_bytecode = True; sys.path[:0] = [root + '/src/car-tools', root + '/mods/sl63/src']
    import numpy as np; from scipy.spatial.transform import Rotation
    from zft import Zft; from make_addon import joaat; from roof_anim import Clip, read_all
    from sl63_frame import VIRT
    src, clip, out = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3]).replace('\\', '/')
    os.makedirs(out, exist_ok=True); tmp = root + '/mods/sl63/work/view'; os.makedirs(tmp, exist_ok=True); glb, info = tmp + '/preview.glb', tmp + '/preview.json'
    subprocess.run([sys.executable, '-I', root + '/src/car-tools/model_view.py', src, str(VIRT[1]), glb, 'plain'], check=True, capture_output=True)
    z = Zft(src, VIRT[1]); inv = [np.frombuffer(z.d, '<f4', 16, z.p(z.u64(z.skel + 0x30)) + 64 * i).reshape(4, 4).astype(float) for i in range(z.nb)]
    W = lambda i: (inv[i][:3, :3], -inv[i][3, :3] @ np.linalg.inv(inv[i][:3, :3])); code = {joaat(b['name']): b['i'] for b in z.bones}
    c = Clip(open(clip, 'rb').read(), 0x3b80); R = read_all(c); local = {}
    for ti, (h, kind, fmt) in enumerate(c.tracks):
        if fmt in (0, 2): local.setdefault(code[h], {})[fmt] = R[ti]
    shots = []
    for a in sys.argv[4:]:
        view, t = a.split('@'); f = min(c.frames - 1, int(round(float(t) * 30))); moves = {}
        for i, q in local.items():
            (Rw, tw), (Rp, tp) = W(i), W(z.bones[i]['parent']); Rn = Rp @ Rotation.from_quat(q[0][f]).as_matrix(); tn = Rp @ q[2][f] + tp; M = np.eye(4); M[:3, :3] = Rn @ Rw.T; M[:3, 3] = tn - M[:3, :3] @ tw
            if np.abs(M - np.eye(4)).max() < 1e-4: continue
            todo = [i]
            while todo:          # with everything that hangs on the joint
                j = todo.pop(); moves[z.bones[j]['name']] = M.tolist(); todo += [b['i'] for b in z.bones if b['parent'] == j]
        shots.append(dict(view=view, name=f'{view}_{int(round(float(t) * 10)):02d}', moves=moves))
    json.dump(dict(shots=shots), open(info, 'w'))
    r = subprocess.run([BLENDER, '-b', '--factory-startup', '--python', os.path.abspath(__file__), '--', glb, info, out], capture_output=True, text=True, errors='replace')
    done = [s for s in shots if os.path.exists(f"{out}/{s['name']}.png")]; print(f'{len(done)} of {len(shots)} pictures in {out}; moved joints:', sorted({k for s in shots for k in s['moves']}))
    if len(done) < len(shots) or 'Traceback' in r.stdout + r.stderr: print((r.stdout + r.stderr)[-3000:])

if __name__ == '__main__':
    in_blender(sys.argv[sys.argv.index('--') + 1:]) if '--' in sys.argv else main()
