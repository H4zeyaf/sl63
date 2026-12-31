"""The handling numbers of cars of the game, side by side, for every path named in a --tune file.  python -I mods/sl63/src/handling_look.py <game files> <tune.json> car [car ...]"""
import json, os, subprocess, sys; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.path.insert(0, ROOT + '/src/car-tools')
import make_addon as M
game, js, cars = sys.argv[1], sys.argv[2], sys.argv[3:]; raw = ROOT + '/mods/sl63/work/sheets/handling.bin'
if not os.path.exists(raw):
    subprocess.run([ROOT + '/tools/s21carloader-1.3/mods/s21carloader/s21build.exe', '--get', game, 'data.rpf', '0', '%x' % 0xffa84d3f6db63be3, raw], check=True, capture_output=True)
data = open(raw, 'rb').read(); want = {k: v[0] for k, v in json.load(open(js, encoding='utf8'))['set'].items()}; table = {}; car = None; errors = {}
def show(x): return ' '.join('%.4g' % y for y in x) if isinstance(x, tuple) else '%.4g' % x
def read(P, F, B, S, row, changes):          # in place of the writer: tune() says what stood there before
    for path, v in changes.items():
        try: table[car][path] = ' '.join(show(was) for _, was, _ in real({t: bytearray(x) for t, x in P.items()}, F, B, S, row, {path: v}))
        except Exception as e: table[car][path] = '-'; errors[type(e).__name__ + ': ' + str(e)] = path
real = M.tune; M.tune = read; M.print = lambda *a: None
for car in cars: table[car] = {}; M.handling_own(data, car, 'xx', want)
for path, v in want.items():
    print('%-44s %-30s' % (path, ' '.join(map(str, v.values())) if isinstance(v, dict) else v), ' | '.join('%s %s' % (c, table[c][path]) for c in cars))
for e, p in list(errors.items())[:5]: print('failed:', p, e)
