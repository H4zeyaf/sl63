"""Pictures of the raw Mansory model: every piece in a colour of its own, or only some pieces.   blender -b --factory-startup --python mods/sl63/src/mansory_look.py -- <raw.pkl> <out prefix> <ids or all or -ids> <view,view> [plain]"""
import colorsys, pickle, sys, os
import bpy, numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; P = pickle.load(open(a[0], 'rb')); sel = a[2]; ids = {int(x) for x in sel.strip('-').split('+')} if sel != 'all' else set(); keep = lambda p: sel == 'all' or (p['id'] in ids) != sel.startswith('-')
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.engine = 'BLENDER_WORKBENCH'; sh = sc.display.shading; sh.light = 'STUDIO'; sh.color_type = 'MATERIAL'; sh.show_cavity = True; sc.render.resolution_x, sc.render.resolution_y = 1400, 800
for p in P:
    if not keep(p): continue
    v = p['pos'].reshape(-1, 3)[:, [0, 2, 1]] * [1, -1, 1]; me = bpy.data.meshes.new(str(p['id'])); me.from_pydata(v.tolist(), [], np.arange(len(v)).reshape(-1, 3).tolist()); h = (p['id'] * .61803) % 1; c = (.55, .55, .58) if 'plain' in a else colorsys.hsv_to_rgb(h, .35 + .6 * ((p['id'] * 7) % 3) / 2, .55 + .4 * ((p['id'] * 5) % 4) / 3); m = bpy.data.materials.new(str(p['id'])); m.diffuse_color = (*c, 1); me.materials.append(m); sc.collection.objects.link(bpy.data.objects.new(str(p['id']), me))
V = dict(front=((-2.6, 5.2, 1.0), (0, 1.2, -.05)), rear=((-2.8, -5.6, 1.2), (0, -1.3, 0)), side=((-7, -.1, .5), (0, -.1, .05)), top=((0, -.2, 8), (0, -.1, 0)), low=((-1.8, 5, -.35), (0, 1.4, -.2)), back=((0, -6.2, .5), (0, -2, 0)), nose=((0, 6, .4), (0, 2, 0)), diff=((-1.2, -4.6, -.7), (0, -2, -.2)))
cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; cam.lens = 55
for n in a[3].split(','): p, t = V[n]; co.location = p; co.rotation_euler = (Vector(t) - Vector(p)).to_track_quat('-Z' , 'Y').to_euler(); sc.render.filepath = os.path.abspath(a[1] + n + '.png'); bpy.ops.render.render(write_still=True)
