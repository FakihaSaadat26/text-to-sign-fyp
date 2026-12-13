# -*- coding: utf-8 -*-
"""Export signed sentences as 3D keypoint JSON for the avatar viewer.

    python -m scripts.export_motion --text "میں کل ڈاکٹر کے پاس جاؤں گا"
    python -m scripts.export_motion --demo            # the built-in demo set

Urdu -> gloss (stage 1) -> motion (GAN, stage 2, latent stitching) -> One-Euro
smoothing (stage 3) -> depth recovery -> JSON. scripts/build_avatar.py then
bundles the JSON into avatar/viewer.html as one offline HTML file.

Depth recovery, and why it is needed. Body-landmark depth in this data is
monocular noise (frame jitter exceeds real motion; model/joints.py), the
generators are trained to ignore it, and model/generate.py overwrites it with
a constant. A 3D avatar still needs depth, so it is rebuilt from geometry:

  * Arms: a limb segment of true length L whose image-plane projection is d
    sits at depth sqrt(L^2 - d^2) from its parent. L is estimated per sentence
    as a high percentile of d (a segment is at full projected length when it
    is parallel to the image plane, which happens at least once in signing).
    The depth sign is ambiguous from one view; signing happens in front of
    the body, so elbows and wrists are always placed toward the camera.
  * Face: fixed anatomical offsets in front of the shoulder plane (nose
    furthest forward, ears near the plane). Head turn and nod still come
    through, because they move the face points in x and y.
  * Hands: the hand model's own depth (relative to the hand root) is well
    behaved (~0.04, model/joints.py) and is kept, attached at the recovered
    wrist.

Coordinates in the JSON are viewer-ready: shoulder-width units, origin at the
mid-shoulder point, +x to the viewer's right, +y up, +z toward the viewer.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text2gloss.translate import Translator          # noqa: E402
from model.generate import MotionGenerator           # noqa: E402
from pose.smooth import smooth                       # noqa: E402

FPS = 25
# (parent, child) arm segments in the 75-joint layout, root to tip
ARM_CHAINS = [((11, 13), (13, 15)), ((12, 14), (14, 16))]
HAND_ROOTS = ((33, 15), (54, 16))           # hand-model root, body wrist
# Fixed face depth (shoulder widths in front of the shoulder plane). Chosen so
# the eyes, nose and mouth sit on the front of the viewer's head ellipsoid,
# which is centred between the ears with a depth radius of ~0.31.
FACE_Z = {0: 0.45, 1: 0.40, 2: 0.40, 3: 0.38, 4: 0.40, 5: 0.40, 6: 0.38,
          7: 0.08, 8: 0.08, 9: 0.39, 10: 0.39}
# True arm segment lengths (shoulder widths): the 98th percentile of the
# projected length in REAL WLPSL training clips, averaged over left and right
# (upper 0.86 / 0.91, forearm 0.83 / 0.88). Taken from real data, not from the
# generated sentence, because generated limbs still stretch (bone CV 0.26 vs
# real 0.20, EVALUATION.md section 3): estimating from the output inflated the
# length and pushed every arm toward the camera.
ARM_LENGTH = {0: 0.885, 1: 0.855}           # 0 = upper arm, 1 = forearm
# Rest prior. From one view a hanging arm and a forward-reaching arm can
# project identically. Below hip height the hand is at rest and the arm stays
# in the body plane; forward depth fades in over REST_BAND (fraction of the
# hip-to-shoulder height) as the hand rises into the signing space.
REST_BAND = 0.45

DEMO = [
    ("میں کل ڈاکٹر کے پاس جاؤں گا", "I will go to the doctor tomorrow"),
    ("ہم آج بازار جائیں گے", "We will go to the market today"),
    ("میری ماں استاد ہے", "My mother is a teacher"),
    ("میں دودھ نہیں پیتا", "I do not drink milk"),
    ("تم کیا کھاتے ہو؟", "What do you eat?"),
    ("مجھے کتاب دو", "Give me the book"),
    ("میں والد کے ساتھ مسجد گیا", "I went to the mosque with my father"),
    ("بچہ کتاب پڑھتا ہے", "The child reads a book"),
    ("چائے بہت گرم ہے", "The tea is very hot"),
    ("دروازہ کھولو", "Open the door"),
]


def to_viewer_axes(seq):
    """(T, 75, 3) normalised pose -> viewer axes, depth discarded."""
    out = np.zeros_like(seq, dtype=np.float32)
    out[..., 0] = seq[..., 0]
    out[..., 1] = -seq[..., 1]                  # image y points down
    return out


def recover_depth(seq_img, seq_raw):
    """Fill z. seq_img: viewer-axis (T, 75, 3) with z=0. seq_raw: the original
    sequence, whose hand z (relative to the hand root) is kept."""
    out = seq_img.copy()
    for j, z in FACE_Z.items():
        out[:, j, 2] = z
    hip_y = (out[:, 23, 1] + out[:, 24, 1]) / 2
    sh_y = (out[:, 11, 1] + out[:, 12, 1]) / 2
    lengths, stretched = {}, 0
    for side, chain in enumerate(ARM_CHAINS):
        root, wrist = HAND_ROOTS[side]
        # everything below each joint moves with it when a segment is clamped
        below = {chain[0][1]: [chain[0][1], chain[1][1]] + list(range(root, root + 21)),
                 chain[1][1]: [chain[1][1]] + list(range(root, root + 21))}
        # 1. clamp stretched segments (2D length > true length) back to length
        for k, (parent, child) in enumerate(chain):
            L = lengths[(parent, child)] = ARM_LENGTH[k]
            v = out[:, child, :2] - out[:, parent, :2]
            d = np.linalg.norm(v, axis=1)
            over = d > L
            stretched += int(over.sum())
            shift = np.zeros_like(v)
            shift[over] = v[over] * (L / d[over] - 1.0)[:, None]
            out[:, below[child], :2] += shift[:, None, :]
        # 2. depth, faded out when the wrist is down at rest
        rise = (out[:, wrist, 1] - hip_y) / np.maximum(sh_y - hip_y, 1e-3)
        w = np.clip(rise / REST_BAND, 0.0, 1.0)
        w = w * w * (3 - 2 * w)                            # smoothstep
        for k, (parent, child) in enumerate(chain):
            d = np.linalg.norm(out[:, child, :2] - out[:, parent, :2], axis=1)
            dz = np.sqrt(np.clip(ARM_LENGTH[k] ** 2 - d ** 2, 0.0, None)) * w
            out[:, child, 2] = out[:, parent, 2] + dz      # toward the viewer
    lengths["stretched_frames_clamped"] = stretched
    for root, wrist in HAND_ROOTS:
        rel = seq_raw[:, root:root + 21, 2] - seq_raw[:, root:root + 1, 2]
        # MediaPipe hand z is negative toward the camera; viewer +z is toward
        out[:, root:root + 21, 2] = out[:, wrist:wrist + 1, 2] - rel
    return out, lengths


def export_sentence(tr, gen, urdu, english="", seed=0, transition=8,
                    smoothing="one_euro"):
    tokens, ctx = tr.translate(urdu)
    signed = [t.gloss_id for t in tokens if gen.has(t.gloss_id)]
    missing = [t.gloss_id for t in tokens if not gen.has(t.gloss_id)]
    if not signed:
        raise ValueError(f"nothing signable in: {urdu}")
    raw = gen.stitch(signed, transition=transition, seed=seed)
    raw = smooth(raw, method=smoothing)
    pos, lengths = recover_depth(to_viewer_axes(raw), raw)

    # caption timing: each sign is one seq_len clip, joined by `transition`
    # bridge frames (model/generate.py: stitch)
    T = gen.seq_len
    segments = [{"gloss": g, "start": k * (T + transition),
                 "end": k * (T + transition) + T,
                 "nmm": sorted(set(tok.nmm))}
                for k, (g, tok) in enumerate(
                    zip(signed, [t for t in tokens if gen.has(t.gloss_id)]))]
    return {
        "urdu": urdu, "english": english,
        "gloss": " ".join(t.gloss_id for t in tokens),
        "segments": segments, "missing": missing,
        "frames": int(len(pos)), "joints": int(pos.shape[1]),
        "arm_lengths": {(f"{k[0]}-{k[1]}" if isinstance(k, tuple) else k):
                        round(v, 4) for k, v in lengths.items()},
        "data": np.round(pos, 3).reshape(-1).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", nargs="*", default=[])
    ap.add_argument("--demo", action="store_true",
                    help="export the built-in demo sentences")
    ap.add_argument("--ckpt", default="checkpoints/gan_v7_s0.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smooth", default="one_euro",
                    choices=["none", "one_euro", "savgol"])
    ap.add_argument("--out", default="outputs/avatar/motion.json")
    args = ap.parse_args()

    items = [(t, "") for t in args.text] + (DEMO if args.demo else [])
    if not items:
        ap.error("give --text and/or --demo")
    tr, gen = Translator(), MotionGenerator(args.ckpt)
    sentences = []
    for urdu, eng in items:
        s = export_sentence(tr, gen, urdu, eng, seed=args.seed,
                            smoothing=args.smooth)
        sentences.append(s)
        print(f"{s['gloss']:<32} {s['frames']:>4} frames"
              + (f"  missing: {' '.join(s['missing'])}" if s['missing'] else ""))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "fps": FPS, "ckpt": args.ckpt,
                   "units": "shoulder widths; +x right, +y up, +z toward viewer",
                   "sentences": sentences}, f, ensure_ascii=False,
                  separators=(",", ":"))
    print(f"{len(sentences)} sentences -> {args.out} "
          f"({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
