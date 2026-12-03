#!/usr/bin/env python3
"""Render a data folder (track.npz from practice) to a PNG: map, centerline, raceline coloured by speed.
    python3 tools/plot_track.py <data_dir> [out.png] [--crop x0 y0 x1 y1]   (needs pillow)"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from f1tenth_racing.params import Params  # noqa: E402
from f1tenth_racing.track import Track  # noqa: E402


def main():
    d = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else os.path.join(d, "track.png")
    crop = None
    if "--crop" in sys.argv:
        k = sys.argv.index("--crop")
        crop = [float(v) for v in sys.argv[k + 1:k + 5]]
    tr = Track.load(d, Params())
    vref = None
    rl = os.path.join(d, "raceline.csv")
    if os.path.isfile(rl):
        vref = np.loadtxt(rl, delimiter=",")[:, 2]
    img = np.where(tr.free_mask, 235, 40).astype(np.uint8).T[::-1]
    im = Image.fromarray(img).convert("RGB")
    H = img.shape[0]
    sc = 1.0

    def px(P):
        return [((x - tr.x0) / tr.res * sc, H - (y - tr.y0) / tr.res * sc) for x, y in P]
    dr = ImageDraw.Draw(im)
    dr.line(px(np.vstack([tr.C, tr.C[:1]])), fill=(80, 80, 255), width=1)
    P = px(tr.race_xy)
    v = vref if vref is not None and len(vref) == len(P) else tr.vref
    vmax = max(float(np.max(v)), 1.0)
    for i in range(len(P)):
        f = float(v[i]) / vmax
        dr.line([P[i], P[(i + 1) % len(P)]], fill=(int(255 * (1 - f)), int(200 * f), 0), width=2)
    dr.ellipse([P[0][0] - 4, P[0][1] - 4, P[0][0] + 4, P[0][1] + 4], outline=(255, 0, 255), width=2)
    if crop:
        a = px([(crop[0], crop[3]), (crop[2], crop[1])])
        im = im.crop((int(a[0][0]), int(a[0][1]), int(a[1][0]), int(a[1][1]))).resize(
            (int((a[1][0] - a[0][0]) * 4), int((a[1][1] - a[0][1]) * 4)), Image.NEAREST)
    im.save(out)
    print(out)


if __name__ == "__main__":
    main()
