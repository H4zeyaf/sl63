"""Pictures of an assembled BeamNG configuration (beamng.py's .pkl), colours by material name.
  blender -b --factory-startup -P view_pkl.py -- car.pkl <out prefix> view,view [only:word,word] [hide:word,word] [cut]"""
import bpy, sys, math, pickle, mathutils
import numpy as np
a = sys.argv[sys.argv.index('--') + 1:]; src, out, views = a[0], a[1], a[2].split(',')
only = next((x[5:].split(',') for x in a[3:] if x.startswith('only:')), None); hide = next((x[5:].split(',') for x in a[3:] if x.startswith('hide:')), [])
cut = 'cut' in a[3:]
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
C = dict(paint=(.42, .46, .5), roof_fabric=(.02, .02, .022), glass=(.25, .4, .5), leather=(.18, .09, .05), plastic=(.035, .035, .04), glossy=(.012, .012, .015), silver=(.55, .55, .57), carbon=(.05, .05, .06), red=(.4, .01, .01), main=(.12, .12, .12), tire=(.01, .01, .01), metal=(.5, .5, .5))
mats = {}
def mat(n):
    if n not in mats:
        m = bpy.data.materials.new(n); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; c = next((v for k, v in C.items() if k in n.lower()), (.2, .2, .22))
        b.inputs['Base Color'].default_value = (*c, 1); b.inputs['Roughness'].default_value = .3 if 'paint' in n or 'glossy' in n else .6; b.inputs['Metallic'].default_value = .5 if ('silver' in n or 'paint' in n or 'metal' in n) else 0
        if n.lower().endswith('glass') or n.endswith('glass_int'): b.inputs['Alpha'].default_value = .35; m.surface_render_method = 'BLENDED'
        mats[n] = m
    return mats[n]
for i, p in enumerate(pickle.load(open(src, 'rb'))):
    key = (p['mesh'] + ' ' + p['part']).lower()
    if only and not any(w.lower() in key for w in only): continue
    if any(w.lower() in key for w in hide if w): continue
    v = p['pos'].reshape(-1, 3); nr = p['nrm']
    if cut: k = p['pos'][:, :, 0].mean(1) < .12; v = p['pos'][k].reshape(-1, 3); nr = None if nr is None else nr[k]          # cut: a section, the near half taken off
    if not len(v): continue
    me = bpy.data.meshes.new(p['mesh']); me.from_pydata(v.tolist(), [], np.arange(len(v)).reshape(-1, 3).tolist()); me.materials.append(mat(p['mat']))
    if nr is not None: me.normals_split_custom_set_from_vertices(nr.reshape(-1, 3).tolist())
    sc.collection.objects.link(bpy.data.objects.new(p['mesh'], me))
try: sc.render.engine = 'BLENDER_EEVEE'
except Exception: sc.render.engine = 'BLENDER_EEVEE_NEXT'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (.75, .8, .9, 1); bg.inputs[1].default_value = .9
for r in ((.7, .3, .5), (.9, -.5, 3.6)):
    s = bpy.data.lights.new('s', 'SUN'); s.energy = 2; o = bpy.data.objects.new('s', s); o.rotation_euler = r; sc.collection.objects.link(o)
cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co
sc.render.resolution_x = 1200; sc.render.resolution_y = 700; sc.view_settings.view_transform = 'AgX'
# BeamNG frame: front at -Y
V = dict(side=((7, .1, .9), (0, .1, .6), 55), rear=((3.2, 4.6, 2.3), (0, .6, .7), 50), front=((3.6, -4.8, 1.9), (0, -.1, .6), 50), top=((0, .6, 8), (0, .61, 0), 55),
         roofq=((2.4, 3.2, 2.5), (0, .8, 1.0), 50), rooftop=((0, .9, 4.5), (0, .91, 0), 60), roofside=((4.5, .9, 1.1), (0, .9, 1.05), 60), wide=((8, .5, 1.4), (0, .5, 1.15), 70), roofunder=((1.8, -1.4, .2), (0, .9, 1.15), 40))
for n in views:
    p, t, l = V[n]; co.location = p; co.rotation_euler = (mathutils.Vector(t) - mathutils.Vector(p)).to_track_quat('-Z', 'Y').to_euler(); cam.lens = l; cam.clip_start = .01
    sc.render.filepath = f'{out}_{n}.png'; bpy.ops.render.render(write_still=True)
