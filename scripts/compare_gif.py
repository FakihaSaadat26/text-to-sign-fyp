# -*- coding: utf-8 -*-
"""Side-by-side GIF: a real held-out clip next to samples from each generator.

    python -m scripts.compare_gif --gloss BOOK \
        --ckpts checkpoints/cvae.pt checkpoints/cvae_v2.pt checkpoints/gan.pt \
        --names "CVAE v1" "CVAE v2" GAN

Metrics say how far apart the models are; this shows what the difference looks
like. Over-smoothing reads as hands that stop short of where the real signer
reaches; mode collapse reads as every sample of a sign looking the same.
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

from model.data import MotionData
from model.generate import MotionGenerator
from pose.visualise import render, save_gif


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gloss", default="BOOK")
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--labels", nargs="+", default=["dataset/sign_labels.csv"],
                    help="add dataset/sign_labels_ai.csv for the new signs")
    ap.add_argument("--provenance", default=None,
                    help="dataset/ai_takes_provenance.csv for the new signs")
    args = ap.parse_args()

    data = MotionData(test_signers=("P5",), labels=args.labels,
                      provenance=args.provenance)
    gi = data.glosses.index(args.gloss)
    test = np.where(data.test_mask & (data.y == gi))[0]
    real = data.X[test[0]]
    dur = float(data.dur[test[0]])

    who = ("Real V5 (dictionary)" if data.source[test[0]] == "ai"
           else "Real (P5, unseen)")
    panels = [(who, real)]
    for name, path in zip(args.names, args.ckpts):
        panels.append((name, MotionGenerator(path).sample(
            args.gloss, dur, temperature=1.0, seed=args.seed)))

    # Render all panels in one pass so they share a projection: otherwise each
    # is auto-scaled to fill its box and differences in reach disappear.
    T = min(len(seq) for _, seq in panels)
    allf = render(np.concatenate([seq[:T] for _, seq in panels]), size=args.size)
    rendered = [allf[k * T:(k + 1) * T] for k in range(len(panels))]
    frames = []
    for t in range(T):
        canvas = Image.new("RGB", (args.size * len(panels), args.size + 24), "white")
        d = ImageDraw.Draw(canvas)
        for k, ((label, _), r) in enumerate(zip(panels, rendered)):
            canvas.paste(r[t], (k * args.size, 24))
            d.text((k * args.size + 8, 6), label, fill=(30, 30, 30))
        frames.append(canvas)
    out = args.out or os.path.join("outputs", f"compare_{args.gloss}.gif")
    save_gif(frames, out, fps=12)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
