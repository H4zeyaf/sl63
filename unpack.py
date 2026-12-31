"""Puts the packed meshes back where the scripts look for them (mods/sl63/work). Run from this folder: python unpack.py"""
import lzma, os
for name in ('pkl/open.pkl', 'pkl/parts.pkl', 'mansory/kit.pkl'):
    os.makedirs(os.path.dirname('mods/sl63/work/' + name), exist_ok=True); open('mods/sl63/work/' + name, 'wb').write(lzma.decompress(open('meshes/' + name + '.xz', 'rb').read())); print(name)
