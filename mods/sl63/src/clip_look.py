"""What a donor's roof clip holds: frames, blocks, tracks (joint, kind, format).  python -I clip_look.py <va_car.zcd> <car_hi.zft> <virt>"""
import struct, sys, os; sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')).replace('\\', '/'); sys.path.insert(0, ROOT + '/src/car-tools')
from make_addon import joaat; from zft import Zft
U = struct.unpack_from; B = 0x50000000; d = open(sys.argv[1], 'rb').read(); z = Zft(sys.argv[2], int(sys.argv[3])); J = {joaat(b['name']): b['name'] for b in z.bones}
print(len(d), 'bytes, name', d[0x38:0x38 + (d[0x47] & 0x7f)])
# the animation: two arrays {pointer, u16 count} 16 bytes apart, blocks then tracks, the frame count 0x2c before
for a in range(0x100, len(d) - 32, 8):
    p, n = U('<QH', d, a); q, m = U('<QH', d, a + 16)
    if not (B < p < B + len(d) and B < q < B + len(d) and 0 < n < 32 and 0 < m < 400): continue
    T = [U('<3I', d, q - B + 12 * i) for i in range(m) if q - B + 12 * i + 12 <= len(d)]
    if len(T) == m and sum(t[0] in J for t in T) > m * .6:
        print('animation at %#x, frames %d, %d blocks, %d tracks' % (a, U('<H', d, a - 0x2c)[0], n, m))
        for i, (h, k, f) in enumerate(T): print('  %2d %-28s kind %d format %d' % (i, J.get(h, '%08x' % h), k, f))
        for i in range(n):
            b = U('<Q', d, p - B + 8 * i)[0] - B; fn, stride, bits = U('<H', d, b + 0x16)[0], U('<H', d, b + 0x18)[0], U('<H', d, b + 0x1c)[0]; c = U('<11H', d, b + 0x20 + U('<I', d, b + 0x0c)[0] + stride * fn); print('  block at %#x: %d frames, stride %d, lists %s' % (b, fn, stride, c))
