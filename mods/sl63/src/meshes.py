"""The donor's meshes: section, material, shader, size and the joints they mostly use.  python -I mods/sl63/src/meshes.py [suffix]"""
import sys, collections, json, os; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.path.insert(0, ROOT + '/src/car-tools')
import numpy as np
from zft import Zft; from zft_write import Mesh
D = ROOT + '/mods/sl63/work/donors/zion2'; virt = dict(zip(('', '_hi', '_mid'), json.load(open(D + '/donor.json'))['virt']))
for s in sys.argv[1:] or ['_hi']:
    z = Zft(f'{D}/zion2{s}.zft', virt[s]); names = [b['name'] for b in z.bones]; print('---', s or 'far', virt[s])
    for L, geos in enumerate(z.lod):
        for i, g in enumerate(geos):
            try: m = Mesh.of(z, g)
            except Exception as e: print(L, i, 'unreadable', e); continue
            sh = z.mats[g['mat']]['shader']; top = collections.Counter(np.asarray(m.bone)[m.tris[:, 0]].tolist()).most_common(3) if len(m.tris) else []
            print(L, i, 'sec', g['model'], 'mat', g['mat'], '%08x' % sh, 'v', len(m.pos), 't', len(m.tris), 'dent' if 33 in m.raw else '', [(names[b], n) for b, n in top])
