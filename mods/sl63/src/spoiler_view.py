"""Pictures of a written SL63 with the spoiler up, and with the boot lid open, in the game's materials.

  python -I mods/sl63/src/spoiler_view.py <build folder> <out folder> [level]          level: 1 = the middle model's far one
Turns the points that hang on the joint `spoiler` as src/car-tools/spoiler.h does, then all of the lid.
"""
import os, re, subprocess, sys; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); ROOT = os.path.abspath(HERE + '/../../..').replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools']
import numpy as np
from zft import Zft
from zft_write import Mesh, Writer
from crash_joints import places
B = 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe'; REAR, TOP, SIDE = '1.3,-4.0,1.05,.1,-1.9,.42,50', '-1.6,-.7,1.35,0,-2.0,.5,48', '2.6,-2.6,.75,0,-2.0,.45,55'
def main():
    folder, out = sys.argv[1:3]; far = len(sys.argv) > 3; os.makedirs(out, exist_ok=True); z = Zft(folder + ('/models/zion2_mid.zft' if far else '/models/zion2_hi.zft'), 476640 if far else 402240); W = places(z); ix = {b['name']: b['i'] for b in z.bones}; L = 1 if far else 0
    v = [float(x) for x in re.search(r'\{0, (.*)\}', open(folder + '/models/own_spoiler.h').read().replace('{', '', 0)).group(1).replace('{', '').replace('}', '').replace('f', '').split(',')]; parent, at, cruise, brake = int(v[0]), np.array(v[1:4]), v[4], v[5]
    assert z.bones[parent]['name'] == 'boot_mesh' and np.abs(W[parent] + at - W[ix['spoiler']]).max() < 2e-4, 'the hinge is not the joint'
    lid = {ix['boot']}
    for _ in range(9): lid |= {b['i'] for b in z.bones if b['parent'] in lid}
    def turn(p, c, a): q = p - c; k, s = np.cos(a), np.sin(a); return np.stack([q[:, 0], q[:, 1] * k - q[:, 2] * s, q[:, 1] * s + q[:, 2] * k], 1) + c
    jobs = []
    for name, up, open_, views in (('down', 0, 0, f'{REAR};{TOP}'), ('cruise', cruise, 0, f'{REAR};{TOP}'), ('brake', brake, 0, f'{REAR};{SIDE}')) if far else (('down', 0, 0, f'{REAR};{TOP}'), ('cruise', cruise, 0, f'{REAR};{TOP}'), ('brake', brake, 0, f'{REAR};{SIDE}'), ('open', 0, 1.1, REAR)):
        w = Writer(z)
        for i, g in enumerate(z.lod[L]):
            m = Mesh.of(z, g)
            if len(m.tris) < 3: continue
            q = m.pos.copy(); k = m.bone == ix['spoiler']; q[k] = turn(q[k], W[ix['spoiler']], -up); k = np.isin(m.bone, list(lid)); q[k] = turn(q[k], W[ix['boot']], -open_); w.replace(L, i, Mesh(q, m.tris, m.bone, m.raw))
        f = f'{out}/{name}.zft'; w.save(f); jobs.append((f, subprocess.Popen([sys.executable, '-I', ROOT + '/src/car-tools/game_look.py', os.path.abspath(f), '476640' if far else '402240', ROOT + '/mods/amg-gt63/work/sheets', ROOT + '/src/car-tools/surfaces.json', os.path.abspath(f'{out}/{name}_'), B, views, '--level', str(L)], stdout=subprocess.DEVNULL)))
    for f, j in jobs: j.wait(); os.remove(f)
    [os.remove(out + '/' + x) for x in os.listdir(out) if x.endswith(('.npz', '.py'))]; print(sorted(os.listdir(out)))
if __name__ == '__main__': main()
