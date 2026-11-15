# -*- coding: utf-8 -*-
"""Convert the PSL_Pose keypoint dump into the project's pose array format.

Input layout (as supplied):
    PSL_Pose/P{person}_S{sign}_V{video}/image_{frame:05d}_keypoints.json
Each JSON holds three flat lists of (x, y, z) triples:
    pose_keypoints_3d        33 landmarks   (MediaPipe Pose)
    hand_left_keypoints_3d   21 landmarks   (MediaPipe Hands)
    hand_right_keypoints_3d  21 landmarks

Output: one .npy per sequence, float32, shape (T, 75, 3), joints ordered
body(33) + left hand(21) + right hand(21), normalised to shoulder width and
centred on the mid-shoulder point.

Note for the report: this dataset carries NO face landmarks and NO per-joint
confidence values. Both matter downstream. Missing face means non-manual markers
(brow raise, headshake) cannot be driven from this data and must come from
either a separate recording or a synthesised facial layer. Missing confidence
means a dropped hand is indistinguishable from a hand genuinely at the origin,
so this converter derives a confidence channel from all-zero detection instead.

    python -m pose.convert_psl_pose --src /path/to/PSL_Pose --out data/pose
"""
import argparse
import json
import os
import sys

import numpy as np

N_BODY, N_HAND = 33, 21
N_JOINTS = N_BODY + 2 * N_HAND          # 75
L_SHOULDER, R_SHOULDER = 11, 12         # MediaPipe Pose indices


def load_frame(path):
    with open(path) as f:
        d = json.load(f)
    body = np.asarray(d["pose_keypoints_3d"], dtype=np.float32).reshape(-1, 3)
    lh = np.asarray(d["hand_left_keypoints_3d"], dtype=np.float32).reshape(-1, 3)
    rh = np.asarray(d["hand_right_keypoints_3d"], dtype=np.float32).reshape(-1, 3)
    if body.shape[0] != N_BODY or lh.shape[0] != N_HAND or rh.shape[0] != N_HAND:
        raise ValueError(f"unexpected joint counts in {path}")
    return np.concatenate([body, lh, rh], axis=0), lh, rh


def load_sequence(seq_dir):
    files = sorted(f for f in os.listdir(seq_dir) if f.endswith(".json"))
    frames, valid = [], []
    for fn in files:
        arr, lh, rh = load_frame(os.path.join(seq_dir, fn))
        frames.append(arr)
        valid.append((not np.allclose(lh, 0), not np.allclose(rh, 0)))
    if not frames:
        raise ValueError(f"no frames in {seq_dir}")
    return np.stack(frames).astype(np.float32), np.asarray(valid)


def normalise(seq):
    """Centre on mid-shoulder, scale so shoulder width is 1.0.

    Scale is computed per sequence rather than per frame: a per-frame scale
    would cancel out the signer leaning toward or away from the camera, which is
    real motion, not noise.
    """
    out = seq.copy()
    ls, rs = out[:, L_SHOULDER, :2], out[:, R_SHOULDER, :2]
    centre = (ls + rs) / 2.0
    width = np.linalg.norm(ls - rs, axis=1)
    width = width[width > 1e-6]
    scale = float(np.median(width)) if width.size else 1.0
    if scale < 1e-6:
        scale = 1.0
    out[:, :, 0] -= centre[:, None, 0]
    out[:, :, 1] -= centre[:, None, 1]
    out[:, :, :2] /= scale
    out[:, :, 2] /= scale
    return out, scale


def interpolate_missing(seq, valid):
    """Fill dropped-hand frames by linear interpolation between valid frames.

    A dropped hand arrives as an all-zero block, which after centring would
    place the hand at the signer's sternum and produce a visible snap. Linear
    interpolation across the gap is crude but removes the snap; anything better
    belongs in pose/clean.py once the stitching stage exists.
    """
    out = seq.copy()
    for hand_i, (lo, hi) in enumerate([(N_BODY, N_BODY + N_HAND),
                                       (N_BODY + N_HAND, N_JOINTS)]):
        ok = valid[:, hand_i]
        if ok.all() or not ok.any():
            continue
        idx = np.arange(len(seq))
        good = idx[ok]
        for j in range(lo, hi):
            for c in range(3):
                out[:, j, c] = np.interp(idx, good, out[good, j, c])
    return out


def confidence_channel(seq, valid):
    """Replace the z channel copy with an explicit (T, J) confidence mask."""
    conf = np.ones((seq.shape[0], N_JOINTS), dtype=np.float32)
    conf[:, N_BODY:N_BODY + N_HAND] = valid[:, 0:1].astype(np.float32)
    conf[:, N_BODY + N_HAND:] = valid[:, 1:2].astype(np.float32)
    return conf


def convert_one(src, out, name):
    """Convert one sequence folder. Returns (name, manifest entry, error)."""
    try:
        raw, valid = load_sequence(os.path.join(src, name))
        filled = interpolate_missing(raw, valid)
        norm, scale = normalise(filled)
        conf = confidence_channel(raw, valid)
        np.save(os.path.join(out, name + ".npy"), norm)
        np.save(os.path.join(out, name + ".conf.npy"), conf)
        person, sign, video = name.split("_")
        return name, {
            "person": person, "sign_id": sign, "video": video,
            "frames": int(norm.shape[0]),
            "joints": int(norm.shape[1]),
            "shoulder_scale": round(scale, 5),
            "left_hand_missing_frac": round(1 - float(valid[:, 0].mean()), 4),
            "right_hand_missing_frac": round(1 - float(valid[:, 1].mean()), 4),
            "pose_file": os.path.join(out, name + ".npy"),
        }, None
    except Exception as e:                          # noqa: BLE001
        return name, None, str(e)


def _convert_star(a):
    return convert_one(*a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/pose")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel processes; parsing ~150k JSON files is "
                         "I/O and parse bound, so this scales well")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    seqs = sorted(d for d in os.listdir(args.src)
                  if os.path.isdir(os.path.join(args.src, d)))
    if args.limit:
        seqs = seqs[: args.limit]

    manifest, failures = {}, []
    jobs = [(args.src, args.out, n) for n in seqs]
    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            results = pool.imap(_convert_star, jobs, chunksize=4)
            results = list(_progress(results, len(jobs)))
    else:
        results = list(_progress(map(_convert_star, jobs), len(jobs)))
    for name, entry, err in results:
        if err is None:
            manifest[name] = entry
        else:
            failures.append({"sequence": name, "error": err})

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump({"sequences": manifest, "failures": failures}, f, indent=1)
    print(f"converted {len(manifest)} sequences, {len(failures)} failures")
    print(f"manifest -> {os.path.join(args.out, 'manifest.json')}")


def _progress(it, total):
    for k, r in enumerate(it):
        if (k + 1) % 200 == 0 or k + 1 == total:
            print(f"  {k + 1}/{total}", file=sys.stderr, flush=True)
        yield r


if __name__ == "__main__":
    main()
