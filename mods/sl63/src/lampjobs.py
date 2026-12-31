"""Which light settings ("jobs") of the donor light which lamp joint, and whether that joint rides on the boot lid.

  python -I mods/amg-gt63/src/lampjobs.py [our zion2_hi.zft]          (from the project folder; needs work/register.sheet and the donor)
"""
import collections, struct, sys; sys.dont_write_bytecode = True; sys.path.insert(0, 'src/car-tools')
from make_addon import Sheet, joaat, KEY
from zft import Zft
U = struct.unpack_from; D = 'mods/sl63/work/donors/zion2'; JOB, FIX, CAR, SLOT = 0x0f93517e, 0x865400aa, 0xda592d57, 0x37a6f9ef
S = [Sheet(open(p, 'rb').read()) for p in ('mods/sl63/work/register.sheet', 'mods/sl63/work/common.sheet', D + '/lights.sheet', D + '/vehicleinfo.sheet')]
def field(z, t, a, h): return a + {f[0]: f[1] for f in z.schemas[t][1]}[h]
def arr(z, a):
    n, _, q = U('<IIQ', z.d, a)
    if not n: return 0, 0
    b, o = z.loc(q); return n, z.rows[b][2] + o
every = {(t, U('<I', z.d, field(z, t, a, KEY))[0]): (z, a) for z in S for _, t, a in z.structs() if t in (JOB, FIX)}
car = [(z, a) for z in (S[3], S[2]) for _, t, a in z.structs() if t == CAR]; print('car records', len(car)); z, a = car[0]          # the car's own, not those of the register
def worn(h): n, p = arr(z, field(z, CAR, a, h)); return [U('<I', z.d, p + 4 * i)[0] for i in range(n)]
joint = {}          # lamp code -> joint code
for k in worn(0xdd466dfe):
    y, x = every[FIX, k]; n, p = arr(y, field(y, FIX, x, 0x804fdca7))
    for i in range(n): la, jo = U('<II', y.d, p + 64 * i); joint.setdefault(la, jo)
jobs = collections.defaultdict(set)          # joint code -> slots of the jobs that light it
for k in worn(0x1ff6a884):
    if (JOB, k) not in every: continue
    y, x = every[JOB, k]; slot = U('<I', y.d, field(y, JOB, x, SLOT))[0]; n, p = arr(y, field(y, JOB, x, 0xd3d4919b))
    for i in range(n):
        la = U('<I', y.d, p + 24 * i)[0]; c, q = arr(y, p + 24 * i + 8)
        if la in joint and any(y.d[q + 4 * j + 2] for j in range(c)): jobs[joint[la]].add(slot)
NAMES = ['Alarm', 'Hazard', 'Left Indicator', 'Right Indicator', 'Braking', 'Daytime', 'Nighttime', 'HighBeam', 'Parking Lights', 'Lights Off', 'Reversing', 'Reverse']
say = {joaat(n.lower().replace(' ', '')): n for n in NAMES} | {joaat(n): n for n in NAMES}
m = Zft(sys.argv[1] if len(sys.argv) > 1 else D + '/zion2_hi.zft', 402240); B = m.bones; boot = next(b['i'] for b in B if b['name'] == 'boot')
def on_boot(i):
    while i is not None:
        if i == boot: return True
        i = B[i]['parent']
    return False
for b in B:
    n = b['name']
    if any(w in n for w in ('light', 'indicator', 'glow')) and not n.endswith(('_glass', '_parent')):
        J = jobs.get(joaat(n), set()); print('%-20s %-14s lit by %d jobs: %s' % (n, 'on the boot' if on_boot(b['i']) else 'on the body', len(J), ', '.join(sorted(say.get(s, '%08x' % s) for s in J))))
