"""A side cross-section (plane x = const) of pickled shapes, BeamNG frame, front to the left.  python -I section.py out.png x car.pkl[:mesh words] ..."""
import pickle, sys
import numpy as np
from PIL import Image, ImageDraw
out, X = sys.argv[1], float(sys.argv[2]); W, H = 1800, 900; y0, y1, z0, z1 = -.4, 2.4, .2, 1.6; k = W / (y1 - y0)
im = Image.new('RGB', (W, H), (255, 255, 255)); d = ImageDraw.Draw(im)
to = lambda q: ((q[0] - y0) * k, H - 40 - (q[1] - z0) * k)
for g in np.arange(y0, y1, .1): d.line([to((g, z0)), to((g, z1))], fill=(225, 225, 225)); d.text((to((g, z0))[0] + 2, H - 30), '%.1f' % g, fill=(0, 0, 0))
for g in np.arange(z0, z1, .1): d.line([to((y0, g)), to((y1, g))], fill=(225, 225, 225)); d.text((2, to((y0, g))[1] - 6), '%.1f' % g, fill=(0, 0, 0))
colour = dict(SL63_roof=(220, 0, 0), SL63_backlight=(0, 120, 255), SL63_body=(0, 0, 0), SL63_trunk=(0, 140, 0), SL63_seat_L=(150, 80, 0), SL63_seat_R=(150, 80, 0), SL63_roof_closed=(200, 0, 200))
for n, a in enumerate(sys.argv[3:]):
    f, _, words = a.partition('::'); words = words.split(',') if words else None
    for p in pickle.load(open(f, 'rb')):
        if words and p['mesh'] not in words: continue
        v = p['pos']; s = v[..., 0] - X; hit = (s.min(1) < 0) & (s.max(1) > 0)
        for t, ds in zip(v[hit], s[hit]):
            q = []
            for i in range(3):
                a_, b_ = i, (i + 1) % 3
                if ds[a_] * ds[b_] < 0: u = ds[a_] / (ds[a_] - ds[b_]); q.append(to((t[a_] * (1 - u) + t[b_] * u)[1:]))
            if len(q) == 2: d.line(q, fill=colour.get(p['mesh'], (130, 130, 130)), width=2)
im.save(out); print(out)
