"""Copy the Comet S2's three model files out of levels.rpf (which is only read), unpacked.
usage: python -I pull_comet.py <game files folder> <out folder>
The places are those of game build 1.0.2.1. Prints the virtual size the other tools ask for."""
import sys, zlib, os
AT = (('comet7', 73929601040, 374006, 681792, 296256), ('comet7_mid', 73936912400, 4004379, 485600, 8292592), ('comet7_hi', 73932115984, 4635251, 415568, 9573520))
os.makedirs(sys.argv[2], exist_ok=True)
with open(os.path.join(sys.argv[1], 'levels.rpf'), 'rb') as f:
    for name, at, stored, virt, phys in AT:
        f.seek(at); d = f.read(stored + 4096); p = 0; out = b''
        while len(out) < virt + phys:
            z = zlib.decompressobj(); out += z.decompress(d[p:]); p = len(d) - len(z.unused_data)
            if not z.eof: sys.exit(f'{name}: not where it should be (other game version?)')
            while p < len(d) and d[p] == 0: p += 1
        if len(out) != virt + phys: sys.exit(f'{name}: wrong size (other game version?)')
        open(os.path.join(sys.argv[2], name + '.zft'), 'wb').write(out); print(name, 'virtual size', virt, 'total', len(out))
