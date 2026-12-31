"""Change a car's roof animation (.zcd) in place: the moving values that are stored as plain packed numbers.

  python -I roof_anim.py <va_comet7.zcd> <new dictionary name> <out.zcd> --lift 0.40 [--check <comet7_hi.glb from SixNG>]

--lift: how many metres higher the engine lid floats while it is open. Get the .zcd with s21build --get (see make_addon.py).

What a clip dictionary holds, as far as needed (one clip, checked against SixNG's export of the same clip):
  0x38 name (15 letters at most, last byte 0x80 | length), 0x68 its joaat. Clips and animations hang in tables of 11 places; the clip's
  place is ((joaat(dictionary) << 32) | joaat(clip)) % 11. Tracks: 12 bytes each, bone, kind, format. The frames come in blocks that share one
  frame. A block: 32 bytes of header, still values, moving values, then lists that say which is which. A value's number is 4 * track + axis.
  Moving values of kind 4: {bits, step, lowest}, then per frame all of them packed, first one in the lowest bits.
"""
import argparse, os, struct, sys; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from make_addon import joaat
U = struct.unpack_from; B = 0x50000000
class Clip:
    def __init__(s, d, a=0x1920):
        s.d = bytearray(d); s.a = a          # where the animation's lists of blocks and tracks are: 0x1920 in va_comet7, 0x3b80 in va_zion2
        bl, nb = U('<Q', d, a)[0] - B, U('<H', d, a + 8)[0]; tr, nt = U('<Q', d, a + 16)[0] - B, U('<H', d, a + 24)[0]; s.frames = U('<H', d, a - 0x2c)[0]; s.tracks = [U('<3I', d, tr + 12 * i) for i in range(nt)]; s.blocks = []
        for b in (U('<Q', d, bl + 8 * i)[0] - B for i in range(nb)):
            n, stride, bits = U('<H', d, b + 0x16)[0], U('<H', d, b + 0x18)[0], U('<H', d, b + 0x1c)[0]; frames = b + 0x20 + U('<I', d, b + 0x0c)[0]; lists = frames + stride * n; c = U('<11H', d, lists); at = lists + 22; ids = []
            for k in range(8): ids.append(list(U('<%dH' % c[k], d, at))); at += 2 * (c[k] + -c[k] % 4)
            s.blocks.append(dict(at=b, n=n, stride=stride, bits=bits, count=c, ids=ids, frames_at=frames))
def find_packed(s, b):
    """where the kind 4 headers and frames of a block are"""
    d = s.d; k = b['count'][4]
    c = b['count']; p = b['at'] + 0x20 + 12 * c[0] + 12 * c[1] + 4 * c[2]; w = [U('<I', d, p + 12 * i)[0] for i in range(k)]; assert all(1 <= x <= 24 for x in w) and sum(w) == b['bits'], w; return p, w
def values(s, b):
    d = s.d; p, w = find_packed(s, b); f = b['frames_at']; o = {}; b['head'], b['w'] = p, w
    for i, idn in enumerate(b['ids'][4]):
        sh = sum(w[:i]); st, lo = U('<2f', d, p + 12 * i + 4); o[idn] = np.array([(int.from_bytes(d[f + b['stride'] * t:f + b['stride'] * (t + 1)], 'little') >> sh & (1 << w[i]) - 1) * st + lo for t in range(b['n'])])
    return o
def put(s, b, idn, v):
    i = b['ids'][4].index(idn); w = b['w'][i]; sh = sum(b['w'][:i]); lo, hi = float(np.min(v)), float(np.max(v)); st = max((hi - lo) / ((1 << w) - 1), 1e-9); struct.pack_into('<2f', s.d, b['head'] + 12 * i + 4, st, lo); st, lo = U('<2f', s.d, b['head'] + 12 * i + 4)
    for t, x in enumerate(v):
        a = b['frames_at'] + b['stride'] * t; z = int.from_bytes(s.d[a:a + b['stride']], 'little'); q = min(max(round((x - lo) / st), 0), (1 << w) - 1); s.d[a:a + b['stride']] = (z & ~((1 << w) - 1 << sh) | q << sh).to_bytes(b['stride'], 'little')
def rename(s, old, new):
    d = s.d; assert len(new) <= 13; o, n = struct.pack('<I', joaat(old)), struct.pack('<I', joaat(new)); hit = 0
    for suffix in ('', '-0'):
        w = (old + suffix).encode(); i = d.find(w.ljust(15, b'\0') + bytes([0x80 | len(w)])); assert i > 0; v = (new + suffix).encode(); d[i:i + 16] = v.ljust(15, b'\0') + bytes([0x80 | len(v)])
    i = d.find(o)
    while i >= 0: d[i:i + 4] = n; hit += 1; i = d.find(o, i + 4)
    # the clip's place in the table depends on the dictionary's name
    t, cnt = U('<Q', d, 0x48)[0] - B, U('<H', d, 0x50)[0]; row = [U('<Q', d, t + 8 * i)[0] for i in range(cnt)]; used = [i for i, x in enumerate(row) if x]; assert len(used) == 1; node = row[used[0]]; key = U('<Q', d, node - B)[0]; assert key >> 32 == joaat(new)
    assert used[0] == ((joaat(old) << 32) | key & 0xffffffff) % cnt, 'the table is not laid out as expected'; to = key % cnt; struct.pack_into('<Q', d, t + 8 * used[0], 0); struct.pack_into('<Q', d, t + 8 * to, node); print(f'{old} -> {new}: {hit} name codes, clip moved from place {used[0]} to {to} of {cnt}')
def write_all(s, rot, pos, still=1e-6):
    """replace the whole movement. rot: {track: frames x 4 (x, y, z, w)}, pos: {track: frames x 3}; tracks that aren't given keep their first value.
    New blocks go to the end of the file, with every moving value stored plainly. The fields were checked on 429 blocks of the game's"""
    d = s.d; first = {}; b = s.blocks[0]; c = b['count']; p = b['at'] + 0x20
    for i in b['ids'][0]: v = U('<3f', d, p); first[i >> 2] = np.array([*v, max(0, 1 - sum(x * x for x in v)) ** .5]); p += 12
    for i in b['ids'][1]: first[i >> 2] = np.array(U('<3f', d, p)); p += 12
    one = {}
    for i in b['ids'][2]: one[i] = U('<f', d, p)[0]; p += 4
    N = s.frames; at = 0; new = []
    for bi, b in enumerate(s.blocks):
        n = b['n']; K = [[], [], [], [], [], [], [], []]; F0, F1, F2, M = {}, {}, {}, {}
        for ti, (h, kind, fmt) in enumerate(s.tracks):
            if fmt == 0:
                q = np.array(rot.get(ti, np.tile(first[ti], (N, 1)) if ti in first else np.tile([0, 0, 0, 1.], (N, 1))))[at:at + n]; q = q / np.linalg.norm(q, axis=1)[:, None]
                for k in range(1, n):
                    if q[k] @ q[k - 1] < 0: q[k] = -q[k]
                if np.ptp(q, axis=0).max() < still:
                    v = q[0] * (1 if q[0, 3] >= 0 else -1); K[0].append(4 * ti); F0[4 * ti] = v[:3]; continue
                g = int(np.argmax(np.abs(q).min(0))); q = q * np.sign(q[0, g]); assert q[:, g].min() > .05, (ti, g, q[:, g].min()); K[7].append(4 * ti + g)      # the biggest part is worked out from the other three
                for slot, ax in enumerate(a for a in range(4) if a != g): vals = q[:, ax]; i = 4 * ti + slot; (K[2].append(i), F2.__setitem__(i, float(vals[0]))) if np.ptp(vals) < still else (K[4].append(i), M.__setitem__(i, vals))
            elif fmt == 2:
                v = np.array(pos.get(ti, np.tile(first[ti] if ti in first else [one.get(4 * ti + a, 0.) for a in range(3)], (N, 1))))[at:at + n]
                if np.ptp(v, axis=0).max() < still: K[1].append(4 * ti); F1[4 * ti] = v[0]; continue
                for a in range(3): i = 4 * ti + a; (K[2].append(i), F2.__setitem__(i, float(v[0, a]))) if np.ptp(v[:, a]) < still else (K[4].append(i), M.__setitem__(i, v[:, a]))
            else: K[2].append(4 * ti); F2[4 * ti] = one[4 * ti]
        K = [sorted(x) for x in K]; bits = [min(16, max(4, int(np.ceil(np.log2(np.ptp(M[i]) / 5e-5 + 1))))) for i in K[4]]; tot = sum(bits); stride = (tot + 31) // 32 * 4; body = b''.join(struct.pack('<3f', *F0[i]) for i in K[0]) + b''.join(struct.pack('<3f', *F1[i]) for i in K[1]) + b''.join(struct.pack('<f', F2[i]) for i in K[2]); Q = []
        for i, w in zip(K[4], bits): lo = float(np.float32(M[i].min())); st = float(np.float32(max(np.ptp(M[i]) / ((1 << w) - 1), 1e-9))); body += struct.pack('<Iff', w, st, lo); Q.append(np.clip(np.round((M[i] - lo) / st), 0, (1 << w) - 1).astype(int).tolist())
        frames = b''.join(sum(q[k] << sum(bits[:j]) for j, q in enumerate(Q)).to_bytes(stride, 'little') for k in range(n)); lists = struct.pack('<11H', *map(len, K), 0, 0, 0)
        for x in K: lists += struct.pack('<%dH' % (len(x) + -len(x) % 4), *x, *[4 * len(s.tracks)] * (-len(x) % 4))
        size = 0x20 + len(body) + len(frames) + len(lists); new.append(struct.pack('<5I6H', U('<I', d, b['at'])[0], size - 0x20, 0, len(body), size, 2, n, stride, 0, tot, 11) + body + frames + lists); at += n - 1
    bl = U('<Q', d, s.a)[0] - B; biggest = 0
    for i, x in enumerate(new): d.extend(bytes(-len(d) % 16)); struct.pack_into('<Q', d, bl + 8 * i, B + len(d)); d.extend(x); biggest = max(biggest, len(x))
    d.extend(bytes(-len(d) % 16)); struct.pack_into('<I', d, s.a - 8, biggest); assert len(d) < 65536; return Clip(d, s.a)
def read_all(s):
    """every track over all frames: {track: frames x 4 or x 3}. Only for clips without closely packed values (kind 5)"""
    out = {}; at = 0
    for b in s.blocks:
        assert b['count'][5] == 0, 'closely packed values'; d = s.d; V = values(s, b) if b['count'][4] else {}; n = b['n']; p = b['at'] + 0x20; A = {}
        for i in b['ids'][0]: v = U('<3f', d, p); A[i >> 2] = np.tile([*v, max(0, 1 - sum(x * x for x in v)) ** .5], (n, 1)); p += 12
        for i in b['ids'][1]: A[i >> 2] = np.tile(U('<3f', d, p), (n, 1)); p += 12
        for i in b['ids'][2]: V[i] = np.full(n, U('<f', d, p)[0]); p += 4
        g = {i >> 2: i & 3 for i in b['ids'][7]}
        for ti, (h, k, f) in enumerate(s.tracks):
            if ti in A: continue
            if f == 0: q = np.stack([V[4 * ti + a] for a in range(3)], 1); A[ti] = np.insert(q, g[ti], np.sqrt(np.clip(1 - (q ** 2).sum(1), 0, None)), axis=1)
            elif f == 2: A[ti] = np.stack([V[4 * ti + a] for a in range(3)], 1)
            else: A[ti] = V[4 * ti][:, None]
        for ti, v in A.items(): out.setdefault(ti, []).append(v if at == 0 else v[1:])
        at += n - 1
    return {k: np.concatenate(v) for k, v in out.items()}
def whole(s, idn, V): return np.concatenate([V[0][idn]] + [v[idn][1:] for v in V[1:]])
def main():
    a = argparse.ArgumentParser(); [a.add_argument(x) for x in ('src', 'name', 'out')]; a.add_argument('--lift', type=float, default=0); a.add_argument('--check'); a = a.parse_args(); src = open(a.src, 'rb').read(); s = Clip(src); old = src[0x38:0x38 + (src[0x47] & 0x7f)].decode(); V = [values(s, b) for b in s.blocks]; T = {joaat(n): n for n in ('roof_cover_ctrl', 'frame_base', 'top_frame_mid', 'top_frame_front')}
    print(old, s.frames, 'frames in blocks of', [b['n'] for b in s.blocks], '| plain moving values', [[f"{T.get(s.tracks[i >> 2][0], '%08x' % s.tracks[i >> 2][0])}.{'pos' if s.tracks[i >> 2][2] == 2 else 'rot'}.{'xyzw'[i & 3]}" for i in b['ids'][4]] for b in s.blocks]); assert sum(b['n'] for b in s.blocks) == s.frames + len(s.blocks) - 1
    lid = next(i for i, t in enumerate(s.tracks) if t[0] == joaat('roof_cover_ctrl') and t[2] == 2); y, z = 4 * lid + 1, 4 * lid + 2
    if a.check:
        from roof_clip import Glb, channels
        g = Glb(a.check); an = [x for x in g.j['animations'] if x['name'].endswith('/roof')][0]; e = next(v for n, p, k, v, ip in channels(g, an) if g.nodes[n].get('name') == 'roof_cover_ctrl' and p == 'translation'); print('against SixNG, lid position: off by at most %.3f mm' % (1000 * max(np.abs(whole(s, z, V) - e[:, 1]).max(), np.abs(-whole(s, y, V) - e[:, 2]).max())))
    Z, Y = whole(s, z, V), whole(s, y, V); open_ = np.clip((Y[0] - Y) / (Y[0] - Y.min()), 0, 1); up = open_ ** 2 * (3 - 2 * open_) * a.lift; new = Z + up; at = 0       # follows the lid's own way back
    for b in s.blocks: put(s, b, z, new[at:at + b['n']]); at += b['n'] - 1
    rename(s, old, a.name); open(a.out, 'wb').write(s.d); r = Clip(open(a.out, 'rb').read()); R = [values(r, b) for b in r.blocks]; other = max(np.abs(R[i][k] - V[i][k]).max() for i in range(len(V)) for k in V[i] if k != z)
    print('read back: lid height off by at most %.2f mm, every other plain value changed by %.6f' % (1000 * np.abs(whole(r, z, R) - new).max(), other)); assert len(s.d) == len(src) and other == 0 and np.abs(whole(r, z, R) - new).max() < 5e-4
    f = 30.; print('lid height over time (s, old, new):', [(round(i / f, 1), round(float(Z[i]), 2), round(float(whole(r, z, R)[i]), 2)) for i in range(0, s.frames, 16)]); ch = [i for i in range(len(src)) if src[i] != s.d[i]]; print(len(ch), 'of', len(src), 'bytes changed')
if __name__ == '__main__': main()
