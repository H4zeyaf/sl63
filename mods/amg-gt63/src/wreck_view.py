"""Pictures of the GT63 after a crash, with the game's materials: python -I mods/amg-gt63/src/wreck_view.py <build folder> <out folder> <folder with the sheets as png> [front|rear|corner]

Pushes the crash zones in (src/car-tools/crash_sim.py), writes the bent model into a copy and hands it to game_look.py: once with everything on, once with what breaks off gone.
"""
import os, subprocess, sys; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.path[:0] = [ROOT + '/src/car-tools']
import numpy as np
from zft import Zft
from zft_write import Mesh, Writer
import crash_sim as C
from crash_joints import table
B = 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe'; GONE = 'bumper_f,splitter_f,bumper_r,bonnet_mesh,wing_lf,wing_rf,mirror_l,mirror_r,mirrorglass_l,mirrorglass_r,indicator_lm,indicator_rm'
VIEW = {'front': '2.0,4.4,1.1,.1,1.6,-.05,46;-2.6,2.9,.7,-.4,1.3,.0,44', 'rear': '2.4,-3.6,.6,.3,-1.6,.05,44;-1.8,-4.4,.9,-.05,-1.7,.0,46', 'radiator': '.0,3.6,.35,0,2.0,-.08,62;1.3,3.3,.6,.05,2.0,-.08,62', 'corner': '2.6,3.7,1.0,.4,1.5,.0,46;.9,4.6,.5,.35,1.8,.0,48'}
def main():
    folder, out, sheets = sys.argv[1:4]; hits = sys.argv[4:] or list(VIEW); os.makedirs(out, exist_ok=True); far, car = Zft(folder + '/models/drafter.zft', 645488), Zft(folder + '/models/drafter_hi.zft', 405136); jobs = []
    for hit in hits:
        _, meshes = C.run(far, car, 'pole' if hit == 'radiator' else hit); w = Writer(car); at = {id(m): q for _, q, m in meshes}; k = iter(meshes)
        for i, g in enumerate(car.lod[0]):
            m = Mesh.of(car, g)
            if len(m.tris) >= 3: q = next(k)[1]; w.replace(0, i, Mesh(q, m.tris, m.bone, m.raw))
        f = f'{out}/{hit}.zft'; w.save(f)
        for name, hide in (('on', 'reversinglight_m'), ('off', GONE)): jobs.append(subprocess.Popen([sys.executable, '-I', ROOT + '/src/car-tools/game_look.py', f, '405136', sheets, ROOT + '/src/car-tools/surfaces.json', f'{out}/{hit}_{name}_', B, VIEW[hit], '--hide', hide]))
        [j.wait() for j in jobs]; os.remove(f)
    [os.remove(out + '/' + x) for x in os.listdir(out) if x.endswith(('.npz', '_view.py'))]
if __name__ == '__main__': main()
