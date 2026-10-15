# -*- coding: utf-8 -*-
"""Render a pose sequence as a stick-figure animation.

Three jobs, all essential:
  1. Label recovery. You cannot name an unlabelled sign from an array of
     numbers, but a fluent signer can usually name it from a stick figure.
     This module is what turns 52 anonymous motion classes into a vocabulary.
  2. Debugging. Every pose bug (bad normalisation, wrong joint order, a hand
     snapping to the sternum) is obvious in two seconds of animation and
     invisible in a metric.
  3. The defense backup demo, and later the before/after clip for stitching.

    python -m pose.visualise --pose data/pose/P1_S10_V1.npy --out clip.gif
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

N_BODY, N_HAND = 33, 21
LH0, RH0 = N_BODY, N_BODY + N_HAND

# MediaPipe Pose connections, upper body only. Legs are not informative for
# sign language and clutter the frame.
BODY_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (0, 11), (0, 12),
    # face: nose-eyes-ears and the mouth line. These carry head orientation,
    # which the v2 generators model explicitly (see model/joints.py).
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
]
# MediaPipe Hand connections, shared by both hands.
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

BG = (255, 255, 255)
BODY_C = (40, 40, 40)
LH_C = (200, 60, 60)
RH_C = (40, 90, 190)
MISSING_C = (210, 210, 210)


def _project(seq, size, margin=0.06):
    """Map normalised coordinates into pixel space, preserving aspect ratio."""
    # MediaPipe normalised coordinates already have y increasing downward,
    # which matches PIL's image convention. Flipping here would render the
    # signer upside down.
    xy = seq[:, :, :2].copy()
    # Frame on the joints that are actually drawn. Including the undrawn legs
    # shrank the signer into the top half of the image.
    drawn = sorted({j for e in BODY_EDGES for j in e} | set(range(LH0, RH0 + N_HAND)))
    flat = xy[:, drawn].reshape(-1, 2)
    lo = np.nanpercentile(flat, 1.0, axis=0)
    hi = np.nanpercentile(flat, 99.0, axis=0)
    span = float(max(hi[0] - lo[0], hi[1] - lo[1])) or 1.0
    usable = size * (1 - 2 * margin)
    out = (xy - (lo + hi) / 2.0) / span * usable + size / 2.0
    return out


def render_frame(pts, conf, size=520):
    img = Image.new("RGB", (size, size), BG)
    d = ImageDraw.Draw(img)

    def line(a, b, colour, w):
        d.line([tuple(pts[a]), tuple(pts[b])], fill=colour, width=w)

    for a, b in BODY_EDGES:
        line(a, b, BODY_C, 4)
    for a, b in BODY_EDGES:
        for j in (a, b):
            x, y = pts[j]
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=BODY_C)

    for base, colour in ((LH0, LH_C), (RH0, RH_C)):
        present = conf is None or conf[base] > 0.5
        c = colour if present else MISSING_C
        w = 4 if present else 1
        for a, b in HAND_EDGES:
            line(base + a, base + b, c, w)
        if present:
            for tip in (4, 8, 12, 16, 20):      # fingertips
                x, y = pts[base + tip]
                d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=c)
    return img


def render(seq, conf=None, size=520, stride=1):
    pts = _project(seq, size)
    frames = []
    for i in range(0, len(seq), stride):
        frames.append(render_frame(pts[i], None if conf is None else conf[i], size))
    return frames


def save_gif(frames, path, fps=20):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0, optimize=True)


def load_pair(npy_path):
    seq = np.load(npy_path)
    conf_path = npy_path.replace(".npy", ".conf.npy")
    conf = np.load(conf_path) if os.path.exists(conf_path) else None
    return seq, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=420)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    seq, conf = load_pair(args.pose)
    frames = render(seq, conf, args.size, args.stride)
    save_gif(frames, args.out, args.fps)
    print(f"{len(frames)} frames -> {args.out}")


if __name__ == "__main__":
    main()
