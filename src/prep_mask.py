# Bad Apple!! 6570 source frames -> binary drive masks at simulation resolution (1 = black silhouette = driven),
# packbits + zlib. Top-left source watermark box is filled from its surroundings (same rule as earlier BA projects).
# usage: python prep_mask.py <silfull dir> <W> <H> out.bin.z
import sys, os, zlib
import numpy as np
from PIL import Image, ImageFilter
src, w, h, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
files = sorted(f for f in os.listdir(src) if f.endswith('.png'))
assert len(files) == 6570, len(files)
s = np.zeros((6570, h, w), np.uint8)
for i, f in enumerate(files):
    im = Image.open(os.path.join(src, f)).convert('L').resize((w, h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.8))
    s[i] = np.asarray(im) > 127          # 1 = white
by, bx = int(round(31 / 336 * h)), int(round(68 / 448 * w))
ring = np.concatenate([s[:, by:by + 3, 0:bx + 4].reshape(6570, -1), s[:, 0:by + 3, bx:bx + 4].reshape(6570, -1)], 1).mean(1)
for i in range(6570):
    if ring[i] < 0.02 or ring[i] > 0.98:
        s[i, 0:by, 0:bx] = ring[i] > 0.5
    else:
        s[i, 0:by, 0:bx] = s[i, by, 0:bx][None]
s = 1 - s                                # 1 = black = driven
open(out, 'wb').write(zlib.compress(np.packbits(s, axis=-1).tobytes(), 9))
np.save(out + '.black.npy', s.reshape(6570, -1).mean(1))
print('wrote', out, s.shape)
