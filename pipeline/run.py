# -*- coding: utf-8 -*-
"""End-to-end: Urdu sentence in, signed animation out.

    python -m pipeline.run --text "کل ڈاکٹر آئے گا" --out outputs/demo.gif

--engine lexicon (default) stitches real clips with pose/stitch.py and
pose/smooth.py; --engine generative samples the motion GAN, cleans the motion up
and joins signs in bone space (model/generate.py: sentence).

The renderer here is a stick figure. For the 3D avatar, see
scripts/export_motion.py and scripts/build_avatar.py.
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
    ap.add_argument("--engine", default="lexicon",
                    choices=["lexicon", "generative"],
                    help="lexicon = retrieval from medoid clips; "
                         "generative = sample from the trained motion CVAE")
    ap.add_argument("--ckpt", default="checkpoints/gan_v7_s0.pt")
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
        known = [t for t in tokens if gen.has(t.gloss_id)]
        ids = [t.gloss_id for t in known]
        missing = [t.gloss_id for t in tokens if not gen.has(t.gloss_id)]
        used = ids
        seq = gen.sentence(ids, [t.duration_hint for t in known],
                           seed=args.seed)[0] if ids else None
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
