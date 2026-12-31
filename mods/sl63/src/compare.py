"""Which convertible donor is closest to the SL63? Wheel places, size, and the joints of its folding roof.  python -I mods/sl63/src/compare.py"""
import glob, json, os, sys; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/')
sys.path.insert(0, ROOT + '/src/car-tools')
import numpy as np
from zft import Zft
from zft_write import Mesh
from crash_joints import places
for d in sorted(glob.glob(ROOT + '/mods/sl63/work/donors/*')):
    car = os.path.basename(d); v = json.load(open(d + '/donor.json'))['virt']
    z = Zft(f'{d}/{car}_hi.zft', v[1]); P = places(z); B = {b['name']: b['i'] for b in z.bones}
    M = [Mesh.of(z, g) for g in z.lod[0]]; A = np.concatenate([m.pos for m in M if len(m.pos)])
    n = np.zeros(z.nb, int)
    for m in M:
        if len(m.tris): n += np.bincount(m.bone[m.tris[:, 0]], minlength=z.nb)[:z.nb]
    f, r = P[B['hub_lf']], P[B['hub_lr']]
    print(f'{car:12s} wheelbase {f[1]-r[1]:.3f}  track f {2*abs(f[0]):.3f} r {2*abs(r[0]):.3f}  front hub y {f[1]:+.3f} z {f[2]:.3f}  box x {A[:,0].min():+.2f}..{A[:,0].max():+.2f} y {A[:,1].min():+.2f}..{A[:,1].max():+.2f} z {A[:,2].min():+.2f}..{A[:,2].max():+.2f}')
    print('    triangles on: ' + '  '.join(f'{k}:{n[B[k]]}' for k in ('bonnet', 'boot', 'door_dside_f', 'windscreen', 'window_lf', 'window_lr', 'engine', 'steeringwheel', 'seat_dside_r') if k in B))
    roof = [b for b in z.bones if any(w in b['name'].lower() for w in ('roof', 'softtop', 'top_frame', 'tension', 'frame_base', 'convertible'))]
    print('    roof joints: ' + '  '.join(f"{b['name']}:{n[b['i']]}" for b in roof))
