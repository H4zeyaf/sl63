"""Pictures of a written model as the game draws it: fronts only, every point moved by its joints and weights, boot lid (hood, doors) open and the top where the clip has it.
Shows what a closed car hides: missing insides, ragged edges, parts that stay behind or stick through.

  python -I mods/sl63/src/open_view.py <model.zft> <virt> <va_sl63.zcd> <out prefix> view[+boot][+bonnet][+doors]@seconds ... [mark:joint,joint]          mark: these joints' parts in magenta
"""
import collections, json, os, subprocess, sys; sys.dont_write_bytecode = True
BLENDER = 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe'
VIEWS = {'game': ((0, -4.05, 1.62), (0, -1.55, .30), 30), 'trunk': ((0, -3.1, 1.35), (0, -1.65, .25), 28), 'wall': ((.55, -2.75, .95), (-.55, -1.75, .22), 40), 'trunk_l': ((-1.5, -3.2, 1.3), (0, -1.6, .3), 32), 'lid': ((.5, -3.6, .35), (0, -1.6, .75), 32), 'over': ((1.6, -3.2, 1.9), (0, -1.2, .4), 35),
         'hood': ((0, 4.2, 1.6), (0, 1.5, .3), 30), 'quarter': ((-3.3, -4.6, 1.5), (0, -.3, .1), 50), 'front': ((3.4, 4.6, 1.3), (0, .1, .05), 50), 'cabin': ((1.6, .3, 1.5), (-.2, -.2, .2), 24), 'side': ((8., -.3, .55), (0, -.3, .35), 55)}
def in_blender(src, out):
    import bpy, numpy as np; from mathutils import Vector
    D = np.load(src, allow_pickle=True); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.engine = 'BLENDER_EEVEE'
    C = {'00': ((.62, .62, .62), .25, .1), '1f': ((.45, .45, .47), .35, 1), '08': ((.3, .3, .3), .5, .6), '17': ((.7, .7, .72), .2, 1), '0f': ((.6, .6, .62), .2, 1), '22': ((.8, .8, .85), .05, 1), '31': ((.05, .05, .055), .95, 0), 'glass': ((.05, .07, .07), .1, 0), 'lamp_glass': ((.4, .02, .02), .1, 0), 'mark': ((1, 0, 1), .5, 0), 'emit': ((1, .1, .05), .5, 0)}
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.7, .75, .8, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 1.
    for r, e in (((.7, .3, .5), 2.5), ((.9, -.5, 3.6), 1.5)): s = bpy.data.lights.new('s', 'SUN'); s.energy = e; o = bpy.data.objects.new('s', s); o.rotation_euler = r; sc.collection.objects.link(o)
    cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = .02; sc.render.resolution_x = 1400; sc.render.resolution_y = 788; sc.view_settings.view_transform = 'AgX'
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, -.41)); mats = {}
    def mat(n):
        if n not in mats:
            c, r, me = C.get(n, ((.05, .05, .055), .6, 0)); m = bpy.data.materials.new(n); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*c, 1); b.inputs['Roughness'].default_value = r; b.inputs['Metallic'].default_value = me; m.use_backface_culling = True
            if n in ('glass', 'lamp_glass'): b.inputs['Alpha'].default_value = .4; m.surface_render_method = 'BLENDED'
            mats[n] = m
        return mats[n]
    for i, name in enumerate(D['shots']):
        made = []
        for k in D['mats']:
            v, n = D[f'{i}|{k}|v'], D[f'{i}|{k}|n']; me = bpy.data.meshes.new(k); me.vertices.add(len(v) * 3); me.vertices.foreach_set('co', v.ravel()); me.loops.add(len(v) * 3); me.loops.foreach_set('vertex_index', np.arange(len(v) * 3)); me.polygons.add(len(v)); me.polygons.foreach_set('loop_start', np.arange(len(v)) * 3); me.update(calc_edges=True)
            me.materials.append(mat(k)); me.normals_split_custom_set_from_vertices(n.reshape(-1, 3)); o = bpy.data.objects.new(k, me); sc.collection.objects.link(o); made.append(o)
        p, t, l = VIEWS[name.split('@')[0].split('+')[0]]; co.location = p; co.rotation_euler = (Vector(t) - Vector(p)).to_track_quat('-Z', 'Y').to_euler(); cam.lens = l
        sc.render.filepath = f"{out}_{name.replace('+', '-').replace('@', '_')}.png"; bpy.ops.render.render(write_still=True); [bpy.data.objects.remove(o) for o in made]
def main():
    HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); ROOT = os.path.abspath(HERE + '/../../..').replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools', HERE]
    import numpy as np; from scipy.spatial.transform import Rotation; from zft import Zft, decode; from zft_write import Mesh; from make_addon import joaat; from roof_anim import Clip, read_all
    z = Zft(sys.argv[1], int(sys.argv[2])); c = Clip(open(sys.argv[3], 'rb').read(), 0x3b80); A = read_all(c); out = os.path.abspath(sys.argv[4]).replace('\\', '/'); shots = [a for a in sys.argv[5:] if '@' in a]; mark = next((a[5:].split(',') for a in sys.argv[5:] if a.startswith('mark:')), [])
    ix = {b['name']: b['i'] for b in z.bones}; code = {joaat(n): i for n, i in ix.items()}; inv = [np.frombuffer(z.d, '<f4', 16, z.p(z.u64(z.skel + 0x30)) + 64 * i).reshape(4, 4).astype(float) for i in range(z.nb)]; rest = [(m[:3, :3], -m[3, :3] @ np.linalg.inv(m[:3, :3])) for m in inv]
    local = collections.defaultdict(dict)
    for t, (h, _, fmt) in enumerate(c.tracks):
        if fmt in (0, 2): local[code[h]][fmt] = A[t]
    def joints(f, turn):
        now = {}
        def w(i):
            if i in now: return now[i]
            p = z.bones[i]['parent']; r, t = rest[i]
            if p is not None:
                (Pr, Pt), (pr, pt) = w(p), rest[p]; L = Rotation.from_quat(local[i][0][f]).as_matrix() if 0 in local[i] else np.linalg.inv(pr) @ r; T = local[i][2][f] if 2 in local[i] else np.linalg.inv(pr) @ (t - pt); r, t = Pr @ L, Pr @ T + Pt
            if i in turn: r = turn[i] @ r
            now[i] = r, t; return now[i]
        M = [w(i) for i in range(z.nb)]; return np.array([m[0] @ np.linalg.inv(rest[i][0]) for i, m in enumerate(M)]), np.array([m[1] - m[0] @ np.linalg.inv(rest[i][0]) @ rest[i][1] for i, m in enumerate(M)])
    G = []
    for g in z.lod[0]:
        sh = z.mats[g['mat']]['shader']
        if sh in (0xbd71bdbf, 0x4d2b05e7): continue
        d = decode(z, g)
        if len(d['tris']) < 2: continue
        m = Mesh.of(z, g); s = d['c24'][:, 3] if 'c24' in d else np.zeros(d['n'], int); n = len(m.pos)
        if 20 in m.raw and 16 in m.raw and m.raw[20].shape[1] == 8: b = m.raw[20].copy().view('<u2').reshape(n, -1).astype(int); w = m.raw[16][:, :4] / 255.
        else: b = m.bone[:, None].astype(int); w = np.ones((n, 1))
        G.append((np.asarray(d['pos']), np.asarray(d['nrm']), d['tris'], b, w / np.maximum(w.sum(1, keepdims=True), 1e-9), {0x389206d1: 'lamp_glass', 0xfa9cc069: 'glass'}.get(sh), s))
    R = lambda ax, a: Rotation.from_euler(ax, a, degrees=True).as_matrix(); O = {}; names = set(); marked = {ix[k] for k in mark}
    for i, a in enumerate(shots):
        view, t = a.split('@'); on = view.split('+')[1:]; turn = {}
        if 'boot' in on: turn[ix['boot']] = R('x', -65)
        if 'bonnet' in on: turn[ix['bonnet']] = R('x', 55)
        if 'doors' in on: turn[ix['door_dside_f']] = R('z', -60); turn[ix['door_pside_f']] = R('z', 60)
        r, sh_ = joints(min(c.frames - 1, int(round(float(t) * 30))), turn); acc = collections.defaultdict(list)
        for p, n, T, b, w, kind, s in G:
            q = sum(w[:, k, None] * (np.einsum('nij,nj->ni', r[b[:, k]], p) + sh_[b[:, k]]) for k in range(b.shape[1])); m = sum(w[:, k, None] * np.einsum('nij,nj->ni', r[b[:, k]], n) for k in range(b.shape[1])); key = s[T[:, 0]]; mk = np.isin(b[T[:, 0], 0], list(marked))
            for x in np.unique(key): j = (key == x) & ~mk; acc[kind or '%02x' % x].append((q[T[j]], m[T[j]]))
            if mk.any(): acc['mark'].append((q[T[mk]], m[T[mk]]))
        for k, L in acc.items(): O[f'{i}|{k}|v'] = np.concatenate([x[0] for x in L]).astype('f4'); O[f'{i}|{k}|n'] = np.concatenate([x[1] for x in L]).astype('f4'); names.add(k)
    tmp = out + '_tmp.npz'; np.savez(tmp, shots=np.array(shots), mats=np.array(sorted(names)), **O); r = subprocess.run([BLENDER, '-b', '--factory-startup', '--python', os.path.abspath(__file__), '--', tmp, out], capture_output=True, text=True, errors='replace'); os.remove(tmp)
    if 'Traceback' in r.stdout + r.stderr: print((r.stdout + r.stderr)[-2500:])
    print(sum(len(g[2]) for g in G), 'triangles,', len(shots), 'pictures', out)
if __name__ == '__main__':
    if '--' in sys.argv: in_blender(*sys.argv[sys.argv.index('--') + 1:])
    else: main()
