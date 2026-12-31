"""Put a BeamNG car together from its unpacked mod: which shapes a configuration uses, and where they go.

  python -I beamng.py <folder with .jbeam/.pc/.dae> <config.pc> <out.pkl>

out.pkl: list of dict(part, mesh, mat, pos (n x 3 x 3), nrm (n x 3 x 3), uv), in BeamNG's frame: metres, Z up, front at -Y.
"""
import glob, json, os, pickle, re, sys, xml.etree.ElementTree as ET
import numpy as np
def loose(t):
    """BeamNG's relaxed JSON: comments, missing and spare commas"""
    o, i, n = [], 0, len(t)
    while i < n:
        c = t[i]
        if c == '"':
            j = i + 1
            while t[j] != '"' or t[j - 1] == '\\': j += 1
            o.append(('s', t[i + 1:j])); i = j + 1
        elif t.startswith('//', i): i = t.find('\n', i) if t.find('\n', i) >= 0 else n
        elif t.startswith('/*', i): i = t.find('*/', i) + 2
        elif c in '{}[]:': o.append((c, c)); i += 1
        elif c in ', \t\r\n\ufeff': i += 1
        else: m = re.match(r'[^\s,\]\}\[\{:"/]+', t[i:]); w = m.group(0) if m else c; o.append(('v', w)); i += len(w)
    p = 0
    def val():
        nonlocal p
        k, v = o[p]; p += 1
        if k == 's': return v
        if k == 'v':
            if v in ('true', 'false'): return v == 'true'
            try: return float(v)
            except ValueError: return v
        if k == '[':
            r = []
            while p < len(o) and o[p][0] != ']': r.append(val())
            p += 1; return r
        if k == '{':
            r = {}
            while p < len(o) and o[p][0] != '}':
                a = o[p][1]; p += 1
                if p < len(o) and o[p][0] == ':': p += 1; r[a] = val()
            p += 1; return r
        return None
    return val()
def geometry(path):
    """shapes by name. BeamNG leaves out where the artist parked an object, so that is kept apart (moving parts such
    as the steering wheel do need it)"""
    ns = '{http://www.collada.org/2005/11/COLLADASchema}'; G, N = {}, {}
    for _, e in ET.iterparse(path, events=('end',)):
        if e.tag == ns + 'geometry':
            m = e.find(ns + 'mesh')
            if m is not None:
                S = {}
                for s in m.findall(ns + 'source'):
                    f = s.find(ns + 'float_array')
                    if f is not None and f.text: S[s.get('id')] = np.array(f.text.split(), float).reshape(-1, int(s.find(f'{ns}technique_common/{ns}accessor').get('stride')))
                vp = {v.get('id'): v.find(ns + 'input').get('source')[1:] for v in m.findall(ns + 'vertices')}; P = []
                for t in m.findall(ns + 'triangles') + m.findall(ns + 'polylist'):
                    I = {}
                    for i in t.findall(ns + 'input'): I.setdefault(i.get('semantic'), (int(i.get('offset')), i.get('source')[1:]))
                    n = max(int(i.get('offset')) for i in t.findall(ns + 'input')) + 1; q = t.find(ns + 'p')
                    if q is None or not q.text: continue
                    a = np.array(q.text.split(), np.int64).reshape(-1, n)
                    if t.tag == ns + 'polylist':
                        vc = np.array(t.find(ns + 'vcount').text.split(), int); st = np.r_[0, np.cumsum(vc)[:-1]]; a = a[np.array([(s, s + j, s + j + 1) for s, c in zip(st, vc) for j in range(1, c - 1)]).ravel()]
                    g = lambda k: S[I[k][1]][a[:, I[k][0]]] if k in I and I[k][1] in S else None
                    P.append((t.get('material'), S[vp[I['VERTEX'][1]]][a[:, I['VERTEX'][0]]], g('NORMAL'), g('TEXCOORD')))
                G[e.get('id')] = P
            e.clear()
        elif e.tag == ns + 'node':
            M = np.eye(4)
            for c in e:
                if c.tag == ns + 'matrix': M = np.array(c.text.split(), float).reshape(4, 4)
            g = [c.get('url')[1:] for c in e.findall(ns + 'instance_geometry')]
            if g: N[e.get('name') or e.get('id')] = (M, g)
    return {n: [(m, v @ M[:3, :3].T, M[:3, 3], None if r is None else r @ np.linalg.inv(M[:3, :3]), u) for x in g for m, v, r, u in G.get(x, [])] for n, (M, g) in N.items()}
def num(v, d=0.):
    """formulas (wheel offsets) count as the default"""
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else d
def rot(r):
    x, y, z = np.radians([num(r.get(k)) for k in 'xyz']); c, s = np.cos, np.sin
    X = np.array([[1, 0, 0], [0, c(x), -s(x)], [0, s(x), c(x)]]); Y = np.array([[c(y), 0, s(y)], [0, 1, 0], [-s(y), 0, c(y)]]); Z = np.array([[c(z), -s(z), 0], [s(z), c(z), 0], [0, 0, 1]]); return Z @ Y @ X
def main():
    root, pc, out = sys.argv[1:4]; J = {}
    for f in glob.glob(os.path.join(root, '**', '*.jbeam'), recursive=True):
        d = loose(open(f, encoding='utf-8', errors='replace').read())
        for k, v in d.items():
            if isinstance(v, dict): J[k] = v
    C = loose(open(pc, encoding='utf-8', errors='replace').read()); chosen = C.get('parts', {}); used, uses, missing = [], [], set(); mainp = next(k for k, v in J.items() if v.get('slotType') == 'main')
    def walk(name, shift):
        v = J.get(name)
        if v is None: missing.add(name); return
        used.append(name); opt = {}
        for r in v.get('flexbodies', [])[1:]:
            if isinstance(r, dict): opt.update(r); continue
            o = dict(opt); [o.update(x) for x in r if isinstance(x, dict)]; uses.append((name, r[0], o, shift))
        for r in v.get('props', [])[1:]:
            if isinstance(r, list) and len(r) > 1: uses.append((name, r[1], dict(prop=True), shift))
        for r in v.get('slots', [])[1:]:
            if isinstance(r, dict): continue
            s = chosen.get(r[0], r[1] if len(r) > 1 else ''); o = next((x for x in r if isinstance(x, dict)), {}); n = o.get('nodeOffset') or {}
            if s: walk(s, shift + np.array([num(n.get(k)) for k in 'xyz'], float) if isinstance(n, dict) else shift)
    walk(mainp, np.zeros(3)); mesh = {}
    for f in glob.glob(os.path.join(root, '**', '*.dae'), recursive=True): mesh.update(geometry(f))
    P = []; lost = []; seen = set()
    for part, m, o, sh in uses:
        if m not in mesh: lost.append((part, m)); continue
        if (part, m, str(o)) in seen: continue
        seen.add((part, m, str(o))); p = o.get('pos') or {}; r = o.get('rot') or {}; s = o.get('scale') or {}; R = rot(r); s = np.array([num(s.get(k), 1.) or 1 for k in 'xyz'], float); t = np.array([num(p.get(k)) for k in 'xyz'], float)
        for mt, v, home, n, u in mesh[m]:
            v = (v + home if o.get('prop') else (v * s) @ R.T + t); n = None if n is None else (n / s) @ R.T; P.append(dict(part=part, mesh=m, mat=(mt or '').replace('-material', ''), pos=v.reshape(-1, 3, 3), nrm=None if n is None else n.reshape(-1, 3, 3), uv=None if u is None else u.reshape(-1, 3, u.shape[1]), prop=bool(o.get('prop'))))
    pickle.dump(P, open(out, 'wb')); print(len(used), 'parts,', len(uses), 'shapes,', sum(len(p['pos']) for p in P), 'triangles; shapes not in this mod (BeamNG\'s own):', lost); print('parts not found:', sorted(missing))
if __name__ == '__main__': main()
