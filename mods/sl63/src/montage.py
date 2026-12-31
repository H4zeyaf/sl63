"""Pictures side by side with their names: python -I montage.py out.jpg columns width a.png b.png ..."""
import sys, os
from PIL import Image, ImageDraw
out, cols, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); F = sys.argv[4:]; I = []
for f in F:
    im = Image.open(f).convert('RGB'); im = im.resize((W, round(im.height * W / im.width)), Image.LANCZOS); d = ImageDraw.Draw(im); n = os.path.basename(f).rsplit('.', 1)[0]; d.rectangle((0, 0, 8 * len(n) + 10, 18), fill=(0, 0, 0)); d.text((5, 3), n, fill=(255, 255, 0)); I.append(im)
H = max(i.height for i in I); S = Image.new('RGB', (cols * W, -(-len(I) // cols) * H))
for k, im in enumerate(I): S.paste(im, ((k % cols) * W, (k // cols) * H))
S.save(out, quality=90)
