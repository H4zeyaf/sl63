"""Fewer glow points, on a coarse grid: all add-on cars share one packed list of car models with 41,408 bytes of room, and the points take most of it.
  python -I mods/sl63/src/thin_lamps.py <lamps.json> <out.json> [s21models to write too <game files>]
The budget below is what fits beside the R8 and the GT63 as they are installed."""
import json, os, sys, zlib; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.path.insert(0, ROOT + '/src/car-tools')
GRID = 256          # points per metre: 4 mm
MOST = {'taillight': 14, 'brakelight_l': 10, 'brakelight_r': 10, 'drlight': 10, 'indicator': 6, 'brakelight': 5, 'reversinglight': 3}          # by the start of the joint's name; every other lamp: 1
def thin(lamps):
    out = {}
    for k, v in lamps.items():
        if k == 'rest' or not isinstance(v[0], list): out[k] = v; continue
        most = next((n for s, n in MOST.items() if k.startswith(s)), 1)
        P = v if len(v) <= most else [v[int((i + .5) * len(v) / most)] for i in range(most)]          # evenly along the bar, not crowded at its ends
        out[k] = [[round(c * GRID) / GRID for c in p] for p in P]
    return out
L = thin(json.load(open(sys.argv[1]))); json.dump(L, open(sys.argv[2], 'w'))
if len(sys.argv) > 3 and sys.argv[3] == '--plugin':          # all of them, for the car's plugin (car_plugin.c, -DGLOW): it hands them to the game in memory, where there is room
    from make_addon import joaat
    full = json.load(open(sys.argv[1])); rows = [(k, v) for k, v in full.items() if k != 'rest' and not k.startswith(('taillight', 'brakelight')) and          # those glow by themselves: their one point is hidden, pack.sh --hide-points
             isinstance(v[0], list) and len(v) > 1]; at = 0; o = []; pts = []
    for k, v in rows: o.append('{0x%08x, %d, %d}' % (joaat(k), at, len(v))); at += len(v); pts += ['{%.4ff, %.4ff, %.4ff, %.5ff}' % (*p, (i + .5) / len(v)) for i, p in enumerate(v)]
    open(sys.argv[4], 'w').write('/* written by thin_lamps.py: do not edit. The lamps\' points of light: lamp (code of its joint\'s name), first point, how many; a point: place in metres, how far along the bar */\nstatic const Bar BARS[] = {%s};\nstatic const float SPOTS[][4] = {%s};\n' % (', '.join(o), ',\n'.join(pts))); print('for the plugin:', {k: len(v) for k, v in rows}, at); sys.exit()
print('glow points:', {k: len(v) for k, v in L.items() if k != 'rest' and isinstance(v[0], list) and len(v) > 1})
if len(sys.argv) > 3:
    import make_addon as M
    d = lambda n: open(f'{ROOT}/mods/sl63/work/sheets/list_{n}.bin', 'rb').read()          # written by list_room.py
    M.print = lambda *a: None; f = M.model_fragment(d('src'), d('dst'), 'zion2', 'sl63', 1000, L); open(sys.argv[3], 'wb').write(f); print('entry: %d bytes, packed about %d' % (len(f), len(zlib.compress(f, 9))))
