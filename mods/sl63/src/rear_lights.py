"""The real lights of the tail lamps, for smoke, road and body: one bar along each lamp instead of the Zion's 5 cm spots, which lit smoke from one point and threw a cone on the boot (the author, 30 December 2026).
  python -I mods/sl63/src/rear_lights.py <models folder>          writes rear_lights.json (make_addon.py --own-lights) and valet_lights.txt
A preset can't be changed, so Valet gives the copy for this car its length (build 09 on: it knows the light by lamp and place, and leaves smoke alone unless told).
A light shines along -z and lies along -x of its own axes; its preset puts it 10 cm behind the joint, seen the way it shines: inside the car. The offset takes that back."""
import json, sys; import numpy as np
LAMPS = {          # lamp code (what switches it): joint, preset, the lamp's middle on the glass, which way out, which way the lamp runs, length, lumens, reach
    'df57adc1': ('brakelight_l', '31491b42', (-.652, -2.062, .392), (-.66, -.75, .02), (.75, -.66, 0), .50, 15, 5),
    '0785fe1d': ('brakelight_r', '31491b42', (.650, -2.062, .392), (.66, -.75, .02), (-.75, -.66, 0), .50, 15, 5),
    'd6d0ca57': ('brakelight_m1', '179ee099', (0, -2.007, .556), (0, -.94, .34), (1, 0, 0), .36, 10, 1)}
# kind: field ea42cb63 of the game's own rows for these lamps
OUT = .045          # so far outside the glass
def quat(R):
    w = np.sqrt(max(0, 1 + np.trace(R))) / 2
    if w > .1: return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], 4 * w * w]) / (4 * w)
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3; s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2; q = np.zeros(4); q[i] = s / 4; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s; q[3] = (R[k, j] - R[j, k]) / s; return q
def rot(q, v): u, w = np.array(q[:3]), q[3]; v = np.array(v, float); return 2 * u.dot(v) * u + (w * w - u.dot(u)) * v + 2 * w * np.cross(u, v)
def main():
    sys.path.insert(0, 'src/car-tools'); from zft import Zft; from crash_joints import places
    z = Zft(sys.argv[1] + '/zion2_hi.zft', 402240); at = dict(zip([b['name'] for b in z.bones], places(z))); rows, txt = [], ['# the lights of the tail lamps: lamp, group, lumens, reach, along, across, lights smoke, and where on its joint (so that no other car\'s lamp is meant)', 'group rear']
    for lamp, (joint, preset, mid, out, run, length, lm, reach) in LAMPS.items():
        d = np.array(out, float); d /= np.linalg.norm(d); t = np.array(run, float); t -= d * t.dot(d); t /= np.linalg.norm(t); Z, X = -d, -t; q = quat(np.stack([X, np.cross(Z, X), Z], 1)); assert np.allclose(rot(q, [0, 0, -1]), d, atol=1e-6) and np.allclose(rot(q, [-1, 0, 0]), t, atol=1e-6)
        want = np.array(mid) + d * OUT; off = want - at[joint] - rot(q, [0, 0, .1]); off = np.round(off, 4); rows.append(dict(kind='3941af2b67973bd3', lamp=lamp, joint=joint, preset=preset, turn=[float(x) for x in q], at=[float(x) for x in off])); txt.append('lamp %s 0 %g %g %g 0 1 %.4f %.4f %.4f' % (lamp, lm, reach, length, *off)); print(joint, 'light at', want.round(3), 'shines', d.round(2), 'offset', off)
    json.dump(dict(name='sl63', instead='2c8e4080', jobs=[], rows=rows, raw_lamps=True), open(sys.argv[1] + '/rear_lights.json', 'w'), indent=1); open(sys.argv[1] + '/valet_lights.txt', 'w', newline='\n').write('\n'.join(txt) + '\n')
if __name__ == '__main__': main()
