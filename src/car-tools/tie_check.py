"""Does every crash zone lie where its tie says? In a crash the game works each zone out from the one it hangs on; one that lies elsewhere jumps there at the first touch (SL63 to build 20: mirrors 10 cm, seats 38 cm, seen in the game).
  python -I src/car-tools/tie_check.py <far model.zft> <virtual size> [<the donor's> <its virtual size>]          with the donor: also whether zones that come in twos still lie together. Ends with "ties ok" or "JUMPS"; exit 1 then"""
import collections, os, struct, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from zft import Zft; from crash_joints import table, families, weights
def off(z):
    """{first zone of a part: (mm its corners would jump, middle, joints in it)}"""
    J, NA, ZA, nn, nz = table(z); h = z.p(z.u64(0xa0)); N = np.frombuffer(z.d, '<f4', 3 * nn, NA).reshape(-1, 3).astype(float); Z = np.frombuffer(z.d, '<u2', 16 * nz, ZA).reshape(-1, 16)[:, :8].astype(int); fam = families(Z); body = len({int(c) for q in fam[0] for c in Z[q]}); at = z.p(z.u64(h + 0x70)); o = {}; who = collections.defaultdict(list)
    for b in z.bones:
        q = struct.unpack_from('<h', z.d, J + 48 * b['i'] + 8)[0]
        if q >= 0: who[fam[q][0]].append(b['name'])
    for f in {tuple(f) for f in fam}:
        c = [x for x in {int(x) for q in f for x in Z[q]} if x >= body]; d = [np.linalg.norm(weights(np.array(t[1:]) / 65535) @ N[Z[t[0]]] - N[x]) for x in c if (t := struct.unpack_from('<4H', z.d, at + 8 * (x - body)))[0] < nz]
        if d: o[f[0]] = (1e3 * max(d), N[c].mean(0), who[f[0]])
    return o
def twins(z, d):
    """[(zone, zone, mm apart)] of the donor's pairs that are no longer together"""
    r = []; read = lambda x: (lambda t: (np.frombuffer(x.d, '<f4', 3 * t[3], t[1]).reshape(-1, 3).astype(float), np.frombuffer(x.d, '<u2', 16 * t[4], t[2]).reshape(-1, 16)[:, :8].astype(int)))(table(x)); (N, Z), (M, Y) = read(d), read(z); f = sorted({tuple(q) for q in families(Z)}); c = [sorted({int(k) for q in a for k in Z[q]}) for a in f]
    for i in range(len(f)):
        for j in range(i + 1, len(f)):
            if len(c[i]) == len(c[j]) and np.abs(N[c[i]] - N[c[j]]).max() < 2e-4 and (g := np.abs(M[c[i]] - M[c[j]]).max()) > .003: r.append((f[i][0], f[j][0], 1e3 * g))
    return r
if __name__ == '__main__':
    o = off(Zft(sys.argv[1], int(sys.argv[2]))); bad = {k: v for k, v in o.items() if v[0] > 3}
    for k, v in sorted(bad.items(), key=lambda x: -x[1][0]): print('zone %d at %s jumps %.0f mm %s' % (k, v[1].round(2).tolist(), v[0], v[2][:3]))
    apart = twins(Zft(sys.argv[1], int(sys.argv[2])), Zft(sys.argv[3], int(sys.argv[4]))) if len(sys.argv) > 4 else []
    for a, b, g in apart: print('zones %d and %d belong together and lie %.0f mm apart' % (a, b, g)); bad[a] = bad.get(a, 0)
    print('JUMPS: %d parts' % len(bad) if bad else 'ties ok: %d parts, %.1f mm at most' % (len(o), max(v[0] for v in o.values()))); sys.exit(bool(bad))
