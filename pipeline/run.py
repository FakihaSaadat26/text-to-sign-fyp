# -*- coding: utf-8 -*-
"""End-to-end: Urdu sentence in, signed animation out.

    python -m pipeline.run --text "کل ڈاکٹر آئے گا" --out outputs/demo.gif

Stages 1 and 2 are real. Stage 3 is currently NAIVE CONCATENATION: signs are
placed end to end with a short linear cross-fade and nothing else. It will look
mechanical at the sign boundaries, and that is the point. This output is the
baseline that the stitching work in the coming weeks is measured against, so
keep a copy of it.

Stage 4 (photorealistic video) is not implemented. The renderer here is the
stick figure, which is sufficient for a signer to judge whether the assembled
sentence is readable.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text2gloss.translate import Translator        # noqa: E402
from pose.visualise import render, save_gif        # noqa: E402

FPS = 25


def load_lexicon(path="data/lexicon/lexicon.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["entries"]


def crossfade(a, b, n):
    """Linear blend from the end of `a` into the start of `b`.

    A placeholder for real in-betweening. Linear interpolation of joint
    positions is not how a body moves: it ignores the fixed length of the
    forearm, so the elbow drifts during the blend. SLERP on joint angles, or a
    learned in-betweening model, is the Week 7 replacement.
    """
    if n <= 0:
        return np.concatenate([a, b])
    n = min(n, len(a), len(b))
    tail, head = a[-n:], b[:n]
    w = np.linspace(0, 1, n)[:, None, None]
    blend = tail * (1 - w) + head * w
    return np.concatenate([a[:-n], blend, b[n:]])


def assemble(gloss_tokens, lex, transition_frames=6):
    seq, used, missing = None, [], []
    for t in gloss_tokens:
        entry = lex.get(t.gloss_id)
        if entry is None:
            missing.append(t.gloss_id)
            continue
        clip = np.load(entry["pose_file"])
        if t.duration_hint != 1.0:                 # apply the timing hint
            n = max(4, int(len(clip) * t.duration_hint))
            idx = np.linspace(0, len(clip) - 1, n)
            lo, hi = np.floor(idx).astype(int), np.ceil(idx).astype(int)
            w = (idx - lo)[:, None, None]
            clip = clip[lo] * (1 - w) + clip[hi] * w
        used.append(t.gloss_id)
        seq = clip if seq is None else crossfade(seq, clip, transition_frames)
    return seq, used, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", default="outputs/demo.gif")
    ap.add_argument("--lexicon", default="data/lexicon/lexicon.json")
    ap.add_argument("--transition", type=int, default=6)
    ap.add_argument("--engine", default="lexicon",
                    choices=["lexicon", "generative"],
                    help="lexicon = retrieval from medoid clips; "
                         "generative = sample from the trained motion CVAE")
    ap.add_argument("--ckpt", default="checkpoints/gan_v6b.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stitch", default="bonespace",
                    choices=["concat", "crossfade", "bonespace"])
    ap.add_argument("--smooth", default="one_euro",
                    choices=["none", "one_euro", "savgol"])
    args = ap.parse_args()

    tr = Translator()
    tokens, ctx = tr.translate(args.text)
    if args.engine == "generative":
        from model.generate import MotionGenerator
        gen = MotionGenerator(args.ckpt)
        ids = [t.gloss_id for t in tokens if gen.has(t.gloss_id)]
        missing = [t.gloss_id for t in tokens if not gen.has(t.gloss_id)]
        used = ids
        seq = gen.stitch(ids, transition=args.transition,
                         seed=args.seed) if ids else None
    else:
        from pose.stitch import stitch as do_stitch, apply_duration
        from pose.smooth import smooth as do_smooth
        lex = load_lexicon(args.lexicon)
        clips, used, missing = [], [], []
        for t in tokens:
            e = lex.get(t.gloss_id)
            if e is None:
                missing.append(t.gloss_id)
                continue
            c = apply_duration(np.load(e["pose_file"]), t.duration_hint)
            clips.append(c)
            used.append(t.gloss_id)
        seq = do_stitch(clips, method=args.stitch) if clips else None
        if seq is not None:
            seq = do_smooth(seq, method=args.smooth)

    print(f"\nURDU   : {args.text}")
    print(f"GLOSS  : {' '.join(t.gloss_id for t in tokens)}")
    print(f"SIGNED : {' '.join(used)}")
    if missing:
        print(f"MISSING: {', '.join(missing)}  (no sign in the lexicon)")
    if ctx.needs_face_channel:
        print("WARNING: sentence needs a facial channel (negation headshake) "
              "which this dataset cannot provide")
    if seq is None:
        print("nothing renderable")
        return

    save_gif(render(seq, None, 520, stride=2), args.out, fps=15)
    print(f"\n{len(seq)} frames, {len(seq) / FPS:.2f}s -> {args.out}")


if __name__ == "__main__":
    main()
