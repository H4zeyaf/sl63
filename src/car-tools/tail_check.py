"""Does any mesh of a model lie across the start of the last, partly filled 64 KB of its file? The game loads that part apart: such a mesh is torn to shards (seen: SL63 build 18, hood and front bumper).
  python -I src/car-tools/tail_check.py <model.zft> <virtual size> [<model.zft> <virtual size> ...]          ends with "tails ok" or "TORN"; exit 1 when torn"""
import os, struct, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zft import Zft
def torn(path, virt):
    z = Zft(path, virt); n = len(z.d) - virt; line = n // 65536 * 65536; r = []
    if n < 65536 or n == line: return r
    for L in range(4):
        for i, g in enumerate(z.lod[L]):
            v = z.p(z.u64(g['off'] + 8)); b = z.p(z.u64(z.p(z.u64(g['off'] + 0x40))))
            for what, at in (('points', v), ('triangles', b)):
                o, size = z.u64(at + 0x18) - 0x60000000, z.u32(at + 8) * 4
                if o < line < o + size: r.append('level %d mesh %d %s: %d bytes past the line' % (L, i, what, o + size - line))
                if o + size > n: r.append('level %d mesh %d %s: past the end of the file' % (L, i, what))
    return r
if __name__ == '__main__':
    bad = 0
    for path, virt in zip(sys.argv[1::2], sys.argv[2::2]):
        t = torn(path, int(virt)); bad += bool(t); [print('TORN', os.path.basename(path), x) for x in t]
    print('TORN: %d models' % bad if bad else 'tails ok: %d models' % (len(sys.argv) // 2)); sys.exit(bad > 0)
