"""Put new shapes into a .zft car model. Everything else of the file (skeleton, materials, physics) stays as it is.

    z = Zft(path, virt); w = Writer(z); w.replace(lod, mesh number, Mesh); w.empty(lod, mesh number); w.save(out)

The number of meshes and their materials are the donor's: a mesh that isn't needed becomes one tiny triangle, as in the
Opel mod. Vertex data is kept as raw streams, so donor parts can be carried over without loss (Mesh.take).
"""
import ctypes, os, struct
import numpy as np
from zft import Zft, decode
HERE = os.path.dirname(os.path.abspath(__file__)); _lib = None

def pack(tris, pos, key):
    """-> triangle order and triangles per group"""
    global _lib
    if _lib is None: _lib = ctypes.CDLL(os.path.join(HERE, 'meshlets.dll'))
    t = np.ascontiguousarray(tris, '<u4'); p = np.ascontiguousarray(pos, '<f4'); k = np.ascontiguousarray(key, '<i4'); o = np.zeros(len(t), '<u4'); c = np.zeros(len(t), '<u4'); f = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    n = _lib.pack(len(t), f(t), len(p), f(p), f(k), f(o), f(c)); assert n > 0
    return o.astype(np.int64), c[:n].astype(np.int64)

def normal_word(N, T, hand):
    """octahedral normal in 2 x 10 bits, the tangent's angle in 10 bits, its handedness, and the mark for this form"""
    N = np.where((np.linalg.norm(N, axis=1) < 1e-6)[:, None], [[0., 0, 1]], N)          # slivers without a direction
    N = N / (np.linalg.norm(N, axis=1)[:, None] + 1e-20); s = np.abs(N).sum(1); x, y = N[:, 0] / s, N[:, 1] / s; low = N[:, 2] < 0
    sg = lambda v: np.where(v >= 0, 1., -1.); x, y = np.where(low, (1 - abs(y)) * sg(x), x), np.where(low, (1 - abs(x)) * sg(y), y)
    q = lambda v: np.clip(np.round((v + 1) / 2 * 1023), 0, 1023).astype(np.uint32)
    X, Y, Z = N.T; g = sg(Z); a = -1 / (g + Z); b = X * Y * a; U = np.stack([1 + g * X * X * a, g * b, -g * X], 1); V = np.stack([b, g + Y * Y * a, -Y], 1)
    an = np.round(np.arctan2(-(T * V).sum(1), (T * U).sum(1)) / (2 * np.pi) * 1024).astype(np.int64) & 1023
    return q(x) | q(y) << 10 | an.astype(np.uint32) << 20 | np.where(hand < 0, 1 << 30, 0).astype(np.uint32) | np.uint32(1 << 31)
def tangent_word(T, hand):
    q = np.clip(np.round((T + 1) / 2 * 1023), 0, 1023).astype(np.uint32); return q[:, 0] | q[:, 1] << 10 | q[:, 2] << 20 | np.where(hand < 0, 0, 3).astype(np.uint32) << 30
def any_tangent(N):
    r = np.where((abs(N[:, 1]) < .9)[:, None], np.array([[0, 1., 0]]), np.array([[1., 0, 0]])); T = r - N * (r * N).sum(1)[:, None]; return T / np.linalg.norm(T, axis=1)[:, None]
def relief(pos, tris, nrm, uv):
    """which way the sheet's u runs at each vertex, and its handedness, stored as the Comet's are"""
    q, U = pos[tris], uv[tris]; e1, e2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]; a, b = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]; det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]; ok = np.abs(det) > 1e-10; s = np.sign(det)[:, None] * ok[:, None]; t, w = np.zeros((len(pos), 3)), np.zeros((len(pos), 3))
    for c in range(3): np.add.at(t, tris[:, c], (e1 * b[:, 1:2] - e2 * a[:, 1:2]) * s); np.add.at(w, tris[:, c], (e2 * a[:, 0:1] - e1 * b[:, 0:1]) * s)
    t -= nrm * (t * nrm).sum(1)[:, None]; l = np.linalg.norm(t, axis=1); no = l < 1e-14; T = np.where(no[:, None], any_tangent(np.where((np.linalg.norm(nrm, axis=1) < 1e-6)[:, None], [[0., 0, 1]], nrm)), t / (l[:, None] + 1e-30)); return T, np.where(no | ((np.cross(nrm, T) * w).sum(1) < 0), 1., -1.)
def rigid(pos, bone):
    """slot 33: 'this vertex simply follows bone N', with its place in a box of 8 m"""
    return np.c_[np.asarray(bone, np.int64) | 0x8000, np.clip(np.round((pos / 8 + .5) * 65535), 0, 65535)].astype('<u2')

class Mesh:
    """pos, tris, bone (one number per vertex, for the grouping) and raw[slot] = bytes per vertex"""
    def __init__(s, pos, tris, bone, raw): s.pos, s.tris, s.bone, s.raw = np.asarray(pos, float), np.asarray(tris, np.int64), np.asarray(bone, np.int64), raw
    @staticmethod
    def of(z, g):
        """a donor mesh, as it is"""
        o = decode(z, g); d = np.frombuffer(z.d, np.uint8); raw = {k: d[g['vb'] + a:g['vb'] + a + sz * o['n']].reshape(-1, sz) for k, (a, sz, f) in o['slots'].items() if k}
        return Mesh(o['pos'], o['tris'], o['bone'] if 'bone' in o else np.full(o['n'], single_bone(z, g)), raw)
    def take(s, tri_mask):
        """only some of the triangles"""
        t = s.tris[tri_mask]; u, inv = np.unique(t, return_inverse=True); return Mesh(s.pos[u], inv.reshape(-1, 3), s.bone[u], {k: v[u] for k, v in s.raw.items()})
    @staticmethod
    def join(ms):
        ms = [m for m in ms if len(m.tris)]; at = np.cumsum([0] + [len(m.pos) for m in ms]); return Mesh(np.concatenate([m.pos for m in ms]), np.concatenate([m.tris + a for m, a in zip(ms, at)]), np.concatenate([m.bone for m in ms]), {k: np.concatenate([m.raw[k] for m in ms]) for k in ms[0].raw})
    @staticmethod
    def new(slots, pos, nrm, tris, bone, look, weights=None, tan=None, relief=None, hand=None):
        """slots: the donor mesh's (from decode). look: {slot: bytes or (u, v)} the same for all vertices, or arrays.
        bone: one per vertex, or n x 4 with weights n x 4 (sum 1).
        relief: (tangents, handedness) of set 28, which the detail sheet's bumps follow. The word of the normal holds those of set 28, the
        word of the tangent those of set 29: tan, hand"""
        pos, nrm, bone = np.asarray(pos, float), np.asarray(nrm, float), np.asarray(bone, np.int64); n = len(pos)
        if bone.ndim == 2:      # as in every game car: the strongest bone first, no empty place before a used one, 0 in the unused ones. The game drops vertices that break this
            w = np.asarray(weights, float); q = np.floor(w * 255 + 1e-6); q[np.arange(n), np.argmax(w, 1)] += 255 - q.sum(1); o = np.argsort(-q, 1, kind='stable'); weights = np.take_along_axis(q, o, 1) / 255; bone = np.where(weights > 0, np.take_along_axis(bone, o, 1), 0)
        T = any_tangent(nrm) if tan is None else tan; hand = np.ones(n) if hand is None else hand; main = bone if bone.ndim == 1 else bone[np.arange(n), np.argmax(weights, 1)]; raw = {}
        u8 = lambda a: np.ascontiguousarray(a).view(np.uint8).reshape(n, -1)
        for k, (_, sz, f) in slots.items():
            if k == 0: continue
            if k == 4: r = u8(normal_word(nrm, *(relief or (T, hand))).astype('<u4'))
            elif k == 9: r = u8(tangent_word(T, hand).astype('<u4'))
            elif k == 20:
                assert sz in (1, 2, 8), f'slot 20 with {sz} bytes'
                if sz == 8:
                    b = np.c_[main, np.zeros((n, 3), np.int64)] if bone.ndim == 1 else bone; r = u8(b.astype('<u2'))
                else: assert bone.ndim == 1 and main.max() < 256 ** sz, 'bone number too high for this mesh'; r = u8(main.astype('u1' if sz == 1 else '<u2'))
            elif k == 16:
                w = np.tile([1., 0, 0, 0], (n, 1)) if bone.ndim == 1 else weights; r = np.round(w * 255).astype(np.uint8)
            elif k == 33: r = u8(rigid(pos, main))
            else:
                v = look[k]; v = np.asarray(v)
                if v.ndim == 1: v = np.tile(v, (n, 1))
                r = v.astype(np.uint8) if k in (24, 25, 26) else u8(np.round(v * 8192).astype('<i2')) if sz == 4 else u8(v.astype('<f4'))
            assert r.shape == (n, sz), (k, r.shape, sz); raw[k] = r
        return Mesh(pos, tris, main, raw)
def index_blob(z, g): return z.p(z.u64(z.p(z.u64(z.p(z.u64(g['off'] + 0x40)))) + 0x18))
def single_bone(z, g):
    f = z.u16(index_blob(z, g) + 2); return (f & 0x1fff) >> 1 if f >> 13 == 7 else 0   # stored doubled

class Writer:
    def __init__(s, z): s.z, s.d, s.new, s.tpl = z, bytearray(z.d[:z.virt]), {}, {}; s.swing = {}          # swing: {bone: points -> where the bone can take them}
    def unblend(s, lod, i, tz, tg):
        """store a blended mesh (4 bones per vertex) with one bone per vertex, laid out like mesh tg of model tz, which must use the
        same shader. Gives back the slots for Mesh.new"""
        z, g = s.z, s.z.lod[lod][i]; assert z.mats[g['mat']]['shader'] == tz.mats[tg['mat']]['shader']; at = lambda q, h: q.p(q.u64(q.p(q.u64(h['off'] + 8)) + 0x40)); a, b = at(z, g), at(tz, tg)
        s.d[a:a + 0x138] = tz.d[b:b + 0x138]; s.d[a + 0x138] = tz.d[b + 0x138]; s.d[z.p(z.u64(g['off'] + 0x40)) + 12] = 0x80      # 0x80: one bone per vertex, 0: blended. The game doesn't draw a mesh where this is wrong
        s.tpl[lod, i] = tz, tg; return decode(tz, tg)['slots']
    def replace(s, lod, i, mesh): s.new[lod, i] = mesh
    def empty(s, lod, i):
        """one tiny triangle inside the car, on the mesh's first bone"""
        m = Mesh.of(s.z, s.z.lod[lod][i]); p = np.zeros((3, 3)); p[1, 0] = p[2, 1] = 1e-4; r = {k: v[[0, 0, 0]].copy() for k, v in m.raw.items()}
        s.new[lod, i] = Mesh(p, [[0, 1, 2]], m.bone[[0, 0, 0]], r)
    def save(s, path):
        z, d = s.z, s.d; phys = bytearray(); P = lambda f, o, *v: struct.pack_into('<' + f, d, o, *v); report = []; allb = []
        blobs = []
        def put(b, where): blobs.append((b, where))
        for L in range(4):
            boxes, sets = {}, {}
            for i, g in enumerate(z.lod[L]):
                m = s.new.get((L, i)) or Mesh.of(z, g); G = g['off']; vbd = z.p(z.u64(G + 8)); lay = z.p(z.u64(vbd + 0x40)); disp = z.p(z.u64(G + 0x40)); ibd = z.p(z.u64(disp)); n = len(m.pos); assert 2 < n < 65536 and 0 < len(m.tris) < 65536, (L, i, n, len(m.tris)); assert m.tris.max() < n
                tz, tg = s.tpl.get((L, i), (z, g)); offs = struct.unpack_from('<52I', d, lay); size, form = d[lay + 0xd0:lay + 0x104], d[lay + 0x104:lay + 0x138]; slots = sorted((offs[k], k) for k in range(52) if size[k] or form[k]); assert set(m.raw) == {k for _, k in slots} - {0}
                # vertices: the header, then one stream after the other
                lo, hi = m.pos.min(0), m.pos.max(0); ext = np.maximum(hi - lo, 1e-5); thin = int(np.argmin(ext)); sel = {0: 0, 1: 1, 2: 2}[thin]; order = {0: (2, 1, 0), 1: (1, 2, 0), 2: (0, 1, 2)}[sel]; full = np.array([2 ** 24 - 1, 2 ** 24 - 1, 65535.])
                org, sc, q = np.zeros(3), np.zeros(3), [None] * 3
                for k in range(3): a = order[k]; org[a], sc[a] = lo[k], ext[k] / full[a]; q[a] = np.clip(np.round((m.pos[:, k] - np.float32(lo[k])) / float(np.float32(ext[k] / full[a]))), 0, full[a]).astype(np.uint64)
                w = (q[0] << np.uint64(8)) | ((q[1] >> np.uint64(8)) << np.uint64(32)) | (q[1] & np.uint64(255)) | (q[2] << np.uint64(48))
                head = bytearray(tz.d[tg['vb']:tg['vb'] + 0x80]); body = bytearray(w.astype('<u8').tobytes()); at = {0: 0x80}
                for _, k in slots:
                    if k == 0: continue
                    body.extend(bytes(-len(body) % 4)); at[k] = 0x80 + len(body); body.extend(m.raw[k].tobytes())
                body.extend(bytes(-len(body) % 4)); was = {o: k for o, k in slots}
                for j in range(24):
                    x = struct.unpack_from('<I', head, 4 * j)[0]
                    if j < 23 and x: struct.pack_into('<I', head, 4 * j, at[was[2 * (x >> 8)]] // 2 << 8 | x & 255); assert at[was[2 * (x >> 8)]] % 2 == 0
                struct.pack_into('<3fI3f', head, 0x60, *org, sel, *sc); vb = bytes(head + body)
                for k in at: P('I', lay + 4 * k, at[k])
                P('I', lay + 0x138, (4 * n) << 8 | d[lay + 0x138]); P('I', vbd + 8, len(vb) // 4); put(vb, vbd + 0x18)
                # triangles in groups
                tb = m.bone[m.tris[:, 0]]; few = np.bincount(tb, minlength=512) < 160; tb = np.where(few[tb], -1, tb); first = np.lexsort((morton(m.pos[m.tris].mean(1)), tb)); T = m.tris[first]; o, cnt = pack(T, m.pos, tb[first]); T = T[o]; nm = len(cnt); st = np.r_[0, np.cumsum(cnt)]
                rec = np.zeros((nm, 4), '<u4'); refs, words = [], []; r0 = 0
                for a in range(nm):
                    t = T[st[a]:st[a + 1]]; u, inv = np.unique(t, return_inverse=True); inv = inv.reshape(-1, 3); V = m.pos[u]
                    # The game tests a group's ball where the group lies at rest, also when its joint has turned: the lower half of the steering wheel
                    # was skipped once it had come up into view. So the ball holds every place the group can get to
                    B = m.bone[u]; V = np.concatenate([V] + [s.swing[b](V[B == b]) for b in np.unique(B).tolist() if b in s.swing]); c = np.clip(np.floor((V.min(0) + V.max(0)) / 2 * 16 + 2047.5 + .5), 0, 4095).astype(np.int64); rad = np.linalg.norm(V - (c - 2047.5) / 16, axis=1).max() * 1.002 + 1e-4
                    f = np.float16(rad); f = np.nextafter(f, np.float16(np.inf)) if f < rad else f
                    rec[a] = (len(u) - 1) | (len(t) - 1) << 7 | int(np.frombuffer(np.float16(f).tobytes(), '<u2')[0]) << 16, (r0 & 65535) | (int(st[a]) & 65535) << 16, int(c[0]) | int(c[1]) << 12, int(c[2])
                    refs.append(u); r0 += len(u); words.append(inv[:, 0] | inv[:, 1] << 7 | inv[:, 2] << 14 | (a & 2047) << 21)
                fl = tz.u16(index_blob(tz, tg) + 2)
                if fl >> 13 == 7: b = np.unique(m.bone); assert len(b) == 1, 'this mesh can only have one bone'; fl = 0xe000 | int(b[0]) << 1
                ib = struct.pack('<HHII', nm, fl, len(T), r0) + rec.tobytes() + np.concatenate(words).astype('<u4').tobytes() + np.concatenate(refs).astype('<u2').tobytes(); ib += bytes(-len(ib) % 4)
                P('I', ibd + 8, len(ib) // 4); put(ib, ibd + 0x18); old = struct.unpack_from('<I', d, disp + 12)[0]; P('HHI', disp + 8, nm, len(T) & 65535, old & 0x800000ff | r0 << 8)
                boxes.setdefault((g['model'], g['M']), []).append((lo, hi)); used = np.unique(np.concatenate([m.bone[m.tris].ravel()] + ([m.raw[20].copy().view('<u2' if m.raw[20].shape[1] == 8 else '<u4').ravel()[(m.raw[16] > 0).ravel()].astype(np.int64)] if 16 in m.raw else []))); sets.setdefault((g['model'], g['M']), []).append(used); allb.append((lo, hi)); report.append((L, i, n, len(T), nm))
            for (mi, M), B in boxes.items():
                bx = z.p(z.u64(M + 0x18)); lo, hi = np.min([b[0] for b in B], 0), np.max([b[1] for b in B], 0)
                for j, (a, b) in enumerate(([(lo, hi)] if len(B) > 1 else []) + B): P('8f', bx + 32 * j, *a, a[0], *b, b[0])
                bs = z.p(z.u64(M + 0x28))
                if bs is not None:
                    for j, u in enumerate(sets[mi, M]):
                        a = np.zeros(144, np.uint8); a[0] = 1; np.bitwise_or.at(a, u >> 3, (1 << (u & 7)).astype(np.uint8)); d[bs + 144 * j:bs + 144 * j + 144] = a.tobytes()
        # The game loads the last, partly filled 64 KB of the shapes apart from the rest, so no blob may lie across its start. The game's own
        # files leave a gap before it. Without it the end of that blob is whatever is in memory: shards that move
        # So: the big ones first, then the smallest, less than 64 KB together, from the next 64 KB line on
        blobs.sort(key=lambda x: -len(x[0])); size = [len(b) + -len(b) % 16 for b, _ in blobs]; k = len(blobs)
        while k and sum(size[k - 1:]) < 65536: k -= 1
        at, o = [], 0
        for i, n in enumerate(size): o += -o % 65536 if i == k and sum(size) > 65536 else 0; at.append(o); o += n
        for (b, where), o in zip(blobs, at): phys.extend(bytes(o - len(phys))); phys.extend(b); P('Q', where, 0x60000000 + o)
        if k == len(blobs) and len(phys) > 65536: phys.extend(bytes(-len(phys) % 65536 + 1024))          # no small ones to put there: an empty rest of its own, or the last shape is torn (seen: SL63 build 18). tail_check.py looks for it
        own = [decode(z, g)['pos'] for l in z.lod for g in l]; own = [np.min([q.min(0) for q in own], 0), np.max([q.max(0) for q in own], 0)]   # the car's box: the meshes, plus the room the donor leaves (its roof swings up)
        lo, hi = np.min([b[0] for b in allb], 0) + np.minimum(np.array(z.f(z.draw + 0x30, 3)) - own[0], 0), np.max([b[1] for b in allb], 0) + np.maximum(np.array(z.f(z.draw + 0x40, 3)) - own[1], 0); c = (lo + hi) / 2; P('3f', z.draw + 0x20, *c); P('f', z.draw + 0x2c, np.linalg.norm(hi - c)); P('3f', z.draw + 0x30, *lo); P('3f', z.draw + 0x40, *hi)
        phys.extend(bytes(-len(phys) % 16)); open(path, 'wb').write(d + phys); return report
def blocks(n): return (n >= 65536) + (n % 65536 > 0)
def block_list(d, virt):
    """The game loads a file as whole 64 KB blocks and a rest, for the first section and for the shapes, and writes one entry of 8 bytes per
    block into a list the file keeps room for (named at +8, the two counts at +8 of it). Too little room, and the last entry lands on the
    next data: a crash as soon as the model loads. Gives back the file with a list that fits, and the size of its first section"""
    d = bytearray(d); a = struct.unpack_from('<Q', d, 8)[0] - 0x50000000; have = d[a + 8] + d[a + 9]; new = virt
    for _ in range(3): need = blocks(new), blocks(len(d) - virt); new = virt if sum(need) <= have else (virt + 16 + 8 * sum(need) + 15) // 16 * 16
    if new > virt: d[virt:virt] = bytes(new - virt); d[virt:virt + 16] = d[a:a + 16]; struct.pack_into('<Q', d, 8, 0x50000000 + virt); a = virt
    d[a + 8:a + 10] = bytes(need); return bytes(d), new
def morton(c):
    q = ((c - c.min(0)) / (np.ptp(c, axis=0).max() + 1e-9) * 1023).astype(np.int64)
    def s(x): x = (x | x << 16) & 0x30000ff; x = (x | x << 8) & 0x300f00f; x = (x | x << 4) & 0x30c30c3; return (x | x << 2) & 0x9249249
    return s(q[:, 0]) | s(q[:, 1]) << 1 | s(q[:, 2]) << 2
