# -*- coding: utf-8 -*-
"""Clean-up of generated motion before it is shown.

The generator's raw output vibrates, and its finger bones change length from
frame to frame. Nothing here changes which pose is reached, only how steadily:

  lowpass       zero-phase Gaussian filter. Unlike the One-Euro filter in
                pose/smooth.py it has no lag, and it has a real cutoff (the
                tuned One-Euro default, 20 Hz, is above the 12.5 Hz Nyquist
                limit of 25 fps motion, so it removes little vibration).
  rigid_hands   rebuilds each hand from its bone DIRECTIONS and the bone
                lengths of real hands, so fingers cannot stretch.
  steady_torso  keeps shoulder width and torso height constant.

CUTOFF_HZ was chosen on clean real clips (S53-S112, training signers only): at
2.5 Hz they keep 98% of their wrist range, with an RMS change of about 0.02
shoulder widths.

Priors (typical sign durations, hand bone lengths) come from training signers:

    python -m pose.polish           # regenerates dataset/motion_priors.json
"""
import argparse
import csv
import json
import os

import numpy as np

FPS = 25.0
CUTOFF_HZ = 2.5
PRIORS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "dataset", "motion_priors.json")
HAND_ROOTS = (33, 54)
# (parent, child) within a 21-joint hand, parents before children
HAND_BONES = [(0 if k == 0 else b + k - 1, b + k)
              for b in (1, 5, 9, 13, 17) for k in range(4)]


def lowpass(x, cutoff=CUTOFF_HZ, fps=FPS):
    """Gaussian low-pass along axis 0, -3 dB at `cutoff` Hz, zero phase."""
    x = np.asarray(x, dtype=np.float64)
    s = fps * np.sqrt(np.log(2)) / (2 * np.pi * cutoff)
    r = int(np.ceil(4 * s))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    p = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return sum(w * p[i:i + len(x)] for i, w in enumerate(k))


def rigid_hands(seq, lengths, steady=0.25):
    """Give every hand bone its real length, keeping its direction.

    A very short bone has no reliable direction, so a little of the clip's mean
    direction (`steady`) is mixed in: it dominates only where the generated
    bone has nearly vanished.
    """
    out = np.array(seq, dtype=np.float64)
    src = out.copy()
    for root in HAND_ROOTS:
        for (a, b), L in zip(HAND_BONES, lengths):
            v = (src[:, root + b] - src[:, root + a]) / L
            mean = v.mean(0)
            mean = mean / (np.linalg.norm(mean) + 1e-9)
            v = v + steady * mean
            v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
            out[:, root + b] = out[:, root + a] + L * v
    return out


def steady_torso(seq):
    """Hold the torso's size constant (x, y only; input in (T, 75, 3)).

    The generated shoulders and hips drift together and apart, so the body
    seems to shrink and grow. Shoulder width and the hips are fixed at their
    sentence medians; shoulder tilt is kept, and each arm moves with its
    shoulder so its shape does not change.
    """
    out = np.array(seq, dtype=np.float64)
    ls, rs = out[:, 11, :2].copy(), out[:, 12, :2].copy()
    mid, half = (ls + rs) / 2, (ls - rs) / 2
    r = np.linalg.norm(half, axis=1, keepdims=True)
    half = half / (r + 1e-9) * np.median(r)
    for new, old, joints in (
            (mid + half, ls, [11, 13, 15, *range(33, 54)]),
            (mid - half, rs, [12, 14, 16, *range(54, 75)])):
        out[:, joints, :2] += (new - old)[:, None]
    for hip in (23, 24):
        out[:, hip, :2] = mid + np.median(out[:, hip, :2] - mid, axis=0)
    return out


def load_priors(path=PRIORS):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_priors(pose_dir, test_signers=("P5",)):
    with open("dataset/sign_labels.csv", encoding="utf-8-sig") as f:
        label = {r["sign_id"]: r["gloss_id"].strip() for r in csv.DictReader(f)}
    with open(os.path.join(pose_dir, "manifest.json")) as f:
        man = json.load(f)["sequences"]
    dur, bones = {}, []
    for m in man.values():
        g = label.get(m["sign_id"])
        if not g or m["person"] in test_signers:
            continue
        x = np.load(m["pose_file"])
        conf = np.load(m["pose_file"].replace(".npy", ".conf.npy"))
        dur.setdefault(g, []).append(len(x) / FPS)
        for root in HAND_ROOTS:
            h = x[conf[:, root] > 0.5, root:root + 21]
            if len(h) >= 10:
                bones.append([np.median(np.linalg.norm(h[:, b] - h[:, a], axis=-1))
                              for a, b in HAND_BONES])
    return {"source": "training signers only",
            "duration_s": {g: round(float(np.median(d)), 2)
                           for g, d in sorted(dur.items())},
            "hand_bone_lengths": np.round(np.median(bones, 0), 4).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-dir", default="data/pose_ar")
    ap.add_argument("--out", default=PRIORS)
    args = ap.parse_args()
    pri = build_priors(args.pose_dir)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(pri, f, indent=1)
    d = list(pri["duration_s"].values())
    print(f"{len(d)} signs, {min(d)}-{max(d)} s; bones {pri['hand_bone_lengths']}")


if __name__ == "__main__":
    main()
