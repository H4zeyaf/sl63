"""What the SL63's entry in the shared list of car models would cost, packed, with fewer glow points or coarser places.  python -I mods/sl63/src/list_room.py <game files> <lamps.json>"""
import json, os, subprocess, sys, zlib; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.path.insert(0, ROOT + '/src/car-tools')
import make_addon as M
game, lamps = sys.argv[1], json.load(open(sys.argv[2])); V = 'levels/americas/vehicles/'; G = {}
for k, ar in (('src', 'vehicles_cars_convertible'), ('dst', 'vehicles_cars_compact')):
    o = f'{ROOT}/mods/sl63/work/sheets/list_{k}.bin'
    if not os.path.exists(o): subprocess.run([ROOT + '/tools/s21carloader-1.3/mods/s21carloader/s21build.exe', '--get', game, 'levels.rpf', '%x' % M.mm3(V + ar), '%x' % M.mm3(ar), o], check=True, capture_output=True)
    G[k] = open(o, 'rb').read()
M.print = lambda *a: None
def cost(most, grid):
    L = {k: [[round(c * grid) / grid for c in p] for p in v] if grid and k != 'rest' else v for k, v in lamps.items()}
    return len(zlib.compress(M.model_fragment(G['src'], G['dst'], 'zion2', 'sl63', most, L), 9))
for most in (2, 12, 24, 40, 64, 96, 1000):
    print('%4d points a lamp at most:' % most, ', '.join('%s %d' % (n, cost(most, g)) for n, g in (('as made', 0), ('2 mm grid', 512), ('4 mm grid', 256), ('8 mm grid', 128))))
