"""Pictures of the SL63 after a crash, as crash_sim.py works it out, and with what comes off taken away.

  python -I mods/sl63/src/crash_view.py <build folder> <far model's virtual size> <out folder> [front|rear|corner|pole|none] ...

The GT63's wreck_view.py: drawn with the game's materials (src/car-tools/game_look.py), top closed. "none": not bent, to see what is behind the bumpers and panels.
"""
import os, subprocess, sys; sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); ROOT = os.path.abspath(HERE + '/../../..').replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools']
import numpy as np
from zft import Zft
from zft_write import Mesh, Writer
import crash_sim as C
OFF = 'bumper_f', 'bumper_r', 'bonnet_mesh', 'wing_lf', 'wing_rf'
REAR, FRONT, UNDER = '2.4,-3.7,.7,.2,-1.7,.05,44;0,-4.3,.35,0,-2.2,.08,50', '2.0,4.2,.9,.1,1.7,-.05,46;-1.7,3.7,.3,-.1,1.8,.0,46', '1.7,-3.5,-1.3,0,-1.5,-.1,40;.3,-.2,-3.0,0,-.3,0,24'
VIEW = dict(front=FRONT, pole=FRONT, corner=FRONT, rear=REAR, none=REAR + ';' + FRONT + ';' + UNDER)
B = 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe'; SHEETS = ROOT + '/mods/amg-gt63/work/sheets'
def main():
    folder, virt, out = sys.argv[1:4]; hits = sys.argv[4:] or list(VIEW); os.makedirs(out, exist_ok=True)
    far, car = Zft(folder + '/models/zion2.zft', int(virt)), Zft(folder + '/models/zion2_hi.zft', 402240); gone = [b['i'] for b in car.bones if b['name'] in OFF]; jobs = []; made = []
    for hit in hits:
        meshes = [None] if hit == 'none' else C.run(far, car, hit)[1]
        for name, hide in ((('off', gone),) if hit == 'none' else (('on', []), ('off', gone))):
            w = Writer(car); k = iter(meshes)
            for i, g in enumerate(car.lod[0]):
                m = Mesh.of(car, g)
                if len(m.tris) < 3: continue
                q = m.pos if hit == 'none' else next(k)[1]; t = m.tris[~np.isin(m.bone[m.tris[:, 0]], hide)]
                if len(t): w.replace(0, i, Mesh(q, t, m.bone, m.raw))
                else: w.empty(0, i)
            f = f'{out}/{hit}_{name}.zft'; w.save(f); made.append(f)
            jobs.append(subprocess.Popen([sys.executable, '-I', ROOT + '/src/car-tools/game_look.py', os.path.abspath(f), '402240', SHEETS, ROOT + '/src/car-tools/surfaces.json', os.path.abspath(f'{out}/{hit}_{name}_'), B, VIEW[hit]], stdout=subprocess.DEVNULL))
    print('exit codes', [j.wait() for j in jobs]); [os.remove(f) for f in made]; [os.remove(out + '/' + x) for x in os.listdir(out) if x.endswith(('.npz', '.py'))]
if __name__ == '__main__': main()
