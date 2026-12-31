"""How much the soft top's cloth is pulled: every edge's length against the closed car, over the whole movement.   python -I mods/sl63/src/stretch.py [picture.png]
Only the outside counts, and only what is above the body (z > 1.0): what lies in the well nobody sees."""
import importlib, os, pickle, sys; sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, sl63_roof as R
D = pickle.load(open(R.PARTS, 'rb'))['parts']; T = np.arange(R.FRAMES) / R.FPS; M = R.moves(T); vt = T / R.VIDEO + 4.42
P, E = [], []; at = 0
for p in D:
    if p['tag'] != 'softcloth': continue
    t = p['tris']; e = np.unique(np.sort(np.r_[t[:, :2], t[:, 1:], t[:, ::2]], 1), axis=0); q = R.beam(p['pos']); E.append(e + at); P.append(q); at += len(q)
P, E = np.concatenate(P), np.concatenate(E); k = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) > .012; E = E[k]; X = R.posed(M, P, R.skin(P)); L0 = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1); c = P[E].mean(1)
S = np.stack([np.linalg.norm(x[E[:, 0]] - x[E[:, 1]], axis=1) / L0 for x in X]); up = np.stack([x[E, 2].max(1) > 1.0 for x in X]); S = np.where(up, S, 1.)
where = {'panel front y<.43': c[:, 1] < .43, 'panel rear .43-.80': (c[:, 1] >= .43) & (c[:, 1] < .8), 'behind it .80-1.0': (c[:, 1] >= .8) & (c[:, 1] < 1.), 'above glass 1.0-1.26': (c[:, 1] >= 1.) & (c[:, 1] < 1.26), 'glass part 1.26+': c[:, 1] >= 1.26}; side = np.abs(c[:, 0]) > .45
print('stretched more than 1.3 / 1.6 / 2 times: share of the cloth\'s length, at the worst moment'); tot = [((S > s) * L0).sum(1) / L0.sum() for s in (1.3, 1.6, 2.)]
print('   ', ' / '.join('%.1f%% (video %.2f)' % (100 * t.max(), vt[t.argmax()]) for t in tot), '| mean over the opening', ' / '.join('%.2f%%' % (100 * t[:170].mean()) for t in tot))
for n, w in where.items():
    for s, j in (('middle', w & ~side), ('sides', w & side)):
        if j.any(): q = np.percentile(S[:, j], 97, axis=1); print('   %-22s %-6s worst 3%% pulled %.2f times at video %.2f, over 1.5 from %s' % (n, s, q.max(), vt[q.argmax()], '%.2f to %.2f' % (vt[q > 1.5][0], vt[q > 1.5][-1]) if (q > 1.5).any() else 'never'))
if len(sys.argv) > 1:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    f, ax = plt.subplots(2, 4, figsize=(22, 11)); j = c[:, 0] < 0
    for a, t in zip(ax.ravel(), (4.95, 5.15, 5.35, 5.55, 5.85, 6.1, 6.4, 6.7)):
        i = int(np.abs(vt - t).argmin()); x = X[i][E[j]].mean(1); o = np.argsort(S[i, j]); a.scatter(x[o, 1], x[o, 2], c=S[i, j][o], s=4, cmap='turbo', vmin=.6, vmax=2.5); a.set_title('%.2f' % t); a.set_xlim(1.9, 0); a.set_ylim(.7, 1.8); a.set_aspect('equal'); a.axhline(.98, color='orange')
    f.tight_layout(); f.savefig(sys.argv[1], dpi=60)
