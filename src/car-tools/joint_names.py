"""The joints' names in a .zft lie in a small hash table: the skeleton's record has its size (a power of two) at +0x18, the number of names at +0x1c, its place at +0x20. A name's slot is code & (size - 1), or the next
one that isn't taken; free slots say ffffffff, 0. The game finds a kit piece's joint that way (47dc0 in game_scarlett_master.exe). A name in a wrong slot isn't found, the game then takes joint 0 of the car,
and asking for the parent of joint 0 crashes it when the piece breaks off (268abce, 25 December 2026).
  python -I joint_names.py <folder with models>     check every model there, as the game looks names up"""
import json, os, struct, sys
B = 0x50000000; FREE = 0xffffffff
def tables(d, virt):
    """the tables in the first section: (place of the record, size, number of names, place)"""
    out = []
    for o in range(0, virt - 0x28, 8):
        n, c, q = struct.unpack_from('<IIQ', d, o + 0x18); q -= B
        if not (n and n & n - 1 == 0 and 1 <= c <= n <= 4096 and 0 < q <= virt - 8 * n): continue
        r = [struct.unpack_from('<II', d, q + 8 * i) for i in range(n)]; full = [x for x in r if x[0] != FREE]
        if len(full) == c and all(x == (FREE, 0) for x in r if x[0] == FREE) and c < n and all(x[1] < 1024 for x in full) and 0 in [x[1] for x in full]: out.append((o, n, c, q))
    return out
def find(d, t, code):
    _, n, _, q = t; i = code & n - 1
    for _ in range(n):
        h, j = struct.unpack_from('<II', d, q + 8 * i)
        if h == code: return j
        if h == FREE: return None
        i = i + 1 & n - 1
def lost(d, virt):
    return [(hex(t[0]), '%08x' % h) for t in tables(d, virt) for i in range(t[1]) for h, j in [struct.unpack_from('<II', d, t[3] + 8 * i)] if h != FREE and find(d, t, h) != j]
def sort(h, virt):
    """put every name into its slot"""
    T = tables(h, virt); assert T, 'no table of joint names'
    for t in T:
        _, n, c, q = t; full = [x for x in (struct.unpack_from('<II', h, q + 8 * i) for i in range(n)) if x[0] != FREE]
        if not lost_in(h, t): continue
        r = [(FREE, 0)] * n
        for code, j in full:
            i = code & n - 1
            while r[i][0] != FREE: i = i + 1 & n - 1
            r[i] = (code, j)
        struct.pack_into('<%dI' % (2 * n), h, q, *(v for x in r for v in x)); assert not lost_in(h, t)
def lost_in(d, t): return [h for i in range(t[1]) for h, j in [struct.unpack_from('<II', d, t[3] + 8 * i)] if h != FREE and find(d, t, h) != j]
if __name__ == '__main__':
    M = sys.argv[1]; bad = 0; seen = 0
    for f in sorted(os.listdir(M)):
        if not f.endswith('.zft') or f.startswith('_'): continue
        k = {'_hi': 1, 'mid': 2}.get(f[-7:-4], 0); s = f[:-4]; s = s[:-3] if k == 1 else s[:-4] if k == 2 else s; j = os.path.join(M, s + '.sizes.json'); v = json.load(open(j))[k] if os.path.exists(j) else (681792, 415568, 485600)[k]
        d = open(os.path.join(M, f), 'rb').read(); T = tables(d, v); l = lost(d, v); seen += len(T); bad += bool(l) or not T; print('BAD' if l or not T else 'ok ', f, [(t[1], t[2]) for t in T], l)
    print(seen, 'tables'); print('PROBLEMS:', bad)
