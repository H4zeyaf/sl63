"""The virtual size of a model (where its second section starts), checked against every mesh: the headers of the triangle groups must add up to their blob's length.

  python -I mods/amg-gt63/src/virt.py <donor folder>          prints what fits and writes it into donor.json
"""
import json, os, struct, sys
U = struct.unpack_from
def meshes(d):
    q = lambda o: U('<Q', d, o)[0]; p = lambda x: x - 0x50000000; draw = p(q(0x18)); out = []
    for L in range(4):
        if not q(draw + 0x50 + 8 * L): continue
        v = p(q(draw + 0x50 + 8 * L)); ma = p(q(v))
        for mi in range(U('<H', d, v + 8)[0]):
            M = p(q(ma + 8 * mi)); ga = p(q(M + 8))
            for gi in range(U('<H', d, M + 0x10)[0]):
                G = p(q(ga + 8 * gi)); ml = p(q(p(q(G + 0x40))))
                out.append((q(ml + 0x18) - 0x60000000, U('<I', d, ml + 8)[0] * 4, q(G + 0x68) - 0x60000000))
    return out
def fits(d, v, M):
    for o, n, _ in M:
        a = v + o
        if a + n > len(d) or n < 12: return False
        nm, fl, nt, nr = U('<HHII', d, a)
        if not (0 < nm and 0 < nt < 200000 and 12 + 16 * nm + 4 * nt + 2 * nr <= n < 12 + 16 * nm + 4 * nt + 2 * nr + 128 and fl >= 0xc000): return False
    return True
def size(d): M = meshes(d); return [v for v in range(16, len(d), 16) if fits(d, v, M)]
if __name__ == '__main__':
    D = sys.argv[1]; car = os.path.basename(D.rstrip('/\\')); j = json.load(open(D + '/donor.json')); new = []
    for k, s in enumerate(('', '_hi', '_mid')):
        d = open(f'{D}/{car}{s}.zft', 'rb').read(); good = size(d); o, n, vb = meshes(d)[0]
        print(f'{car}{s}: said {j["virt"][k]}, fits {good[:4]}, file {len(d)}, list counts {d[U("<Q", d, 8)[0] - 0x50000000 + 8:][:2].hex()}'); new.append(good[0] if len(good) == 1 else j['virt'][k])
    j['virt'] = new; json.dump(j, open(D + '/donor.json', 'w'), indent=1)
