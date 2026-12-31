"""A checked build into an install that runs on Valet: the car keeps the item of its own there, valet.ini and valet_glow.txt stay.

  python -I mods/sl63/src/install_valet.py mods/sl63/builds/NN-name ["<mods folder>"]

Close the game first. What was there is kept in mods/sl63/work/valet-before-<build>. If own_glow.h changed since the test car was made, valet_glow.txt has to be made anew (mods/car-loader/tests/valet_test_car.py, glow_text)."""
import json, os, re, shutil, struct, subprocess, sys
b = sys.argv[1].rstrip('/'); mods = sys.argv[2] if len(sys.argv) > 2 else '<mods folder>'; src, dst = b + '/mods/sl63', mods + '/sl63'; keep = 'mods/sl63/work/valet-before-' + os.path.basename(b)
OLD, NEW, ITEM = struct.pack('<I', 0x0f59b7a3), struct.pack('<I', 0xaa267395), ('vehicleinfo.zmt', 'sl63.s21reg')
assert not re.search(r'^(tequila|larp|darner|vodka-continued|hustler\w*)\.exe', subprocess.run(['tasklist'], capture_output=True, text=True).stdout.lower(), re.M), 'GAME RUNNING, not installed'
assert os.path.exists(mods + '/valet.dll') and os.path.exists(dst + '/valet.ini'), 'no Valet set-up here'
same = open(b + '/models/own_glow.h').read() == open('mods/sl63/builds/10-steady-tail/models/own_glow.h').read(); assert same, 'points of light changed: valet_glow.txt is old'
if not os.path.exists(keep): shutil.copytree(dst, keep)
for f in os.listdir(src):
    d = open(f'{src}/{f}', 'rb').read()
    if f in ITEM: assert d.count(OLD) == 1, f; d = d.replace(OLD, NEW)
    open(f'{dst}/{f}', 'wb').write(d); assert open(f'{dst}/{f}', 'rb').read() == d, f
sp = b + '/models/own_spoiler.h'
if os.path.exists(sp):          # [spoiler] of valet.ini from the build's own numbers (Valet from its build 04 on)
    assert b'spoiler: %s' in open(mods + '/valet.dll', 'rb').read(), 'this Valet does not know [spoiler] yet: mods/car-loader/builds/04-spoiler'
    v = [float(x) for x in re.findall(r'-?\d+\.?\d*(?=f|,)', open(sp).read().split('{', 1)[1])]; parent, hinge, cruise, brake, up, down, air = int(v[1]), v[2:5], *v[5:7], *v[7:10]; deg = 57.29577951
    ini = open(dst + '/valet.ini', newline='').read().replace('\r\n', '\n'); ini = re.sub(r'\[spoiler\]\n(?:[^\[\n].*\n)*', '', ini); ini = ini.rstrip('\n') + '\n[spoiler]\nparent=%d\nhinge=%.5f %.5f %.5f\ncruise=%.1f\nbrake=%.1f\nup=%.0f\ndown=%.0f\nair=%.0f\n' % (parent, *hinge, cruise * deg, brake * deg, up * 3.6, down * 3.6, air * 3.6)
    open(dst + '/valet.ini', 'w', newline='').write(ini.replace('\n', '\r\n')); print(ini[ini.index('[spoiler]'):])
sys.path.insert(0, 'src/car-tools'); from zft import Zft; from crash_joints import table          # [dents]: the car is known by its undamaged corners (Valet from its build 11 on)
far = Zft(src + '/sl63.zft', 654768); t = table(far); print_ = 2166136261
for x in struct.unpack_from('<%dI' % (3 * t[3]), far.d, t[1]): print_ = (print_ ^ x) * 16777619 & 0xffffffff
assert b'dents: %s' in open(mods + '/valet.dll', 'rb').read(), 'this Valet does not know [dents] yet: mods/car-loader/builds/11-firm-bodies'
mine = open('mods/sl63/src/sl63.ini').read(); block = mine[mine.index('[dents]'):].split('\n\n')[0].rstrip() + '\n'; ends, middle = (re.search(r'^%s=([\d.]+)' % k, block, re.M)[1] for k in ('ends', 'middle'))
ini = open(dst + '/valet.ini', newline='').read().replace('\r\n', '\n'); ini = re.sub(r'\[dents\]\n(?:[^\[\n].*\n)*\n*', '', ini).rstrip('\n') + f'\n\n[dents]\nprint={print_:08x}\nends={ends}\nmiddle={middle}\n'
open(dst + '/valet.ini', 'w', newline='').write(ini.replace('\n', '\r\n')); print(ini[ini.index('[dents]'):]); at = mods + '/sl63.ini'
if os.path.exists(at) and '[dents]' not in open(at, newline='').read(): os.path.exists(keep + '.sl63.ini') or shutil.copyfile(at, keep + '.sl63.ini'); was = open(at, newline='').read(); e = '\r\n' if '\r\n' in was else '\n'; open(at, 'w', newline='').write(was.rstrip() + e + e + block.replace('\n', e))
from hinges import groups          # [keep]: parts the model marks with strength -2 never come off, for this car alone (Valet from its build 15 on)
g, n_parts = groups(far); kept = [far.u16(g + 112 * k) for k in range(n_parts) if struct.unpack_from('<H', far.d, g + 112 * k + 86)[0] == 0xc000]
ini = open(dst + '/valet.ini', newline='').read().replace('\r\n', '\n'); ini = re.sub(r'\[keep\]\n(?:[^\[\n].*\n)*\n*', '', ini).rstrip('\n') + '\n'
if kept: assert b'kept parts: %s' in open(mods + '/valet.dll', 'rb').read(), 'this Valet does not know [keep] yet'; ini += f'\n[keep]\nprint={print_:08x}\njoints={" ".join(map(str, kept))}\n'; print('[keep] joints', kept)
open(dst + '/valet.ini', 'w', newline='').write(ini.replace('\n', '\r\n'))
vl = b + '/models/valet_lights.txt'
if os.path.exists(vl): assert b'%f %f %f %f %d %f %f %f' in open(mods + '/valet.dll', 'rb').read(), 'this Valet does not know lamps by place yet: mods/car-loader/builds/09-lamp-bars'; shutil.copyfile(vl, dst + '/valet_lights.txt')
sh = b + '/models/shop_ids.json'
if os.path.exists(sh):          # the mod shop parts' items: [part1].. of valet.ini (Valet from its build 07 on)
    assert b'part%d' in open(mods + '/valet.dll', 'rb').read(), 'this Valet does not know [part1] yet: mods/car-loader/builds/07-shop-parts'
    ini = open(dst + '/valet.ini', newline='').read().replace('\r\n', '\n'); ini = re.sub(r'\[part\d+\]\n(?:[^\[\n].*\n)*\n*', '', ini); ini = ini.rstrip('\n') + '\n' + ''.join('\n[part%d]\nid=%s\npart=%s\ncopy=%s\nname=%s\n' % (i, x['id'], x['part'], x['like'], x['words']) for i, x in enumerate(json.load(open(sh)).values(), 1))
    open(dst + '/valet.ini', 'w', newline='').write(ini.replace('\n', '\r\n')); print(ini[ini.index('[part1]'):])
ini = open(dst + '/valet.ini', newline='').read().replace('\r\n', '\n'); live = re.search(r'\[gauges\]\n(?:;.*\n)*on=(\d)', open('mods/sl63/src/sl63.ini').read())[1]          # live gauges since build 16; the player's sl63.ini goes before valet.ini
ini, n = re.subn(r'(\[gauges\]\non=)\d', r'\g<1>' + live, ini); assert n == 1; open(dst + '/valet.ini', 'w', newline='').write(ini.replace('\n', '\r\n')); mine = mods + '/sl63.ini'
if os.path.exists(mine): was = open(mine, newline='').read(); os.path.exists(keep + '.sl63.ini') or open(keep + '.sl63.ini', 'w', newline='').write(was); now, n = re.subn(r'(\[gauges\]\r?\n(?:;.*\r?\n)*on=)\d', r'\g<1>' + live, was); assert n == 1; open(mine, 'w', newline='').write(now)
if os.path.exists(vl) and os.path.exists(mine) and re.search(r'\[lights\]\r?\n(?:;.*\r?\n)*on=0', open(mine, newline='').read()): print('NOTE: [lights] on=0 in', mine, '- the tail lamps keep the short lights')
print('gauges on =', live)
print('INSTALLED', len(os.listdir(src)), 'files in', dst, '| kept:', sorted(set(os.listdir(dst)) - set(os.listdir(src))))
