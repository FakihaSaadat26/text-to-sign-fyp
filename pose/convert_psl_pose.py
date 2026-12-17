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

Aspect ratio. MediaPipe divides x by image WIDTH and y by image HEIGHT, so
keypoints from a non-square video are distorted until y is rescaled. The
extended signs (S53-S112) are 16:9 and need --aspect 16:9; without it bodies
come out 1.78x too tall. S1-S52 need no correction. z shares x's scale, so it
is left alone.

Missing bodies. About 4% of S1-S52 frames have no detected body. They are
filled by interpolation; unfilled, the whole body jumps to the origin and back.

The raw S1-S52 files may not be on every machine, so --merge
copies already converted sequences that are not in --src:

    python -m pose.convert_psl_pose --src data/raw/PSL_Pose --aspect 16:9 \
        --merge data/pose --out data/pose_ar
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


def parse_aspect(text):
    """'16:9' or '1.778' -> width / height."""
    w, _, h = text.partition(":")
    value = float(w) / float(h) if h else float(w)
    if not value > 0:
        raise ValueError(f"aspect must be positive, got {text!r}")
    return value


def correct_aspect(seq, aspect):
    """Put y in the same units as x (image widths). aspect = width / height."""
    out = seq.copy()
    out[..., 1] /= aspect
    return out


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


def body_detected(seq):
    """(T,) bool. A frame with no detected body has an all-zero body block."""
    return ~np.all(np.abs(seq[:, :N_BODY, :2]) < 1e-6, axis=(1, 2))


def interpolate_frames(seq, ok, joints):
    """Linearly fill the given joints in the frames where ok is False."""
    if ok.all() or not ok.any():
        return seq
    out, idx, good = seq.copy(), np.arange(len(seq)), np.flatnonzero(ok)
    for j in joints:
        for c in range(3):
            out[:, j, c] = np.interp(idx, good, seq[good, j, c])
    return out


def repair_converted(seq, conf):
    """Fill missing-body frames in an ALREADY converted sequence.

    There the body sits at the origin and the hands were never centred, since
    there was no shoulder to centre on. The true offset is lost, so the hands
    are filled too and marked undetected (conf 0) in those frames.
    Returns (seq, conf, fraction of frames without a body).
    """
    ok = body_detected(seq)
    if ok.any():
        seq = interpolate_frames(seq, ok, range(N_JOINTS))
        conf = conf.copy()
        conf[~ok] = 0.0
    return seq, conf, float(1 - ok.mean())


def confidence_channel(seq, valid):
    """Replace the z channel copy with an explicit (T, J) confidence mask."""
    conf = np.ones((seq.shape[0], N_JOINTS), dtype=np.float32)
    conf[:, N_BODY:N_BODY + N_HAND] = valid[:, 0:1].astype(np.float32)
    conf[:, N_BODY + N_HAND:] = valid[:, 1:2].astype(np.float32)
    return conf


def convert_one(src, out, name, aspect=1.0):
    """Convert one sequence folder. Returns (name, manifest entry, error)."""
    try:
        raw, valid = load_sequence(os.path.join(src, name))
        body_ok = body_detected(raw)
        filled = interpolate_missing(raw, valid)
        filled = interpolate_frames(filled, body_ok, range(N_BODY))
        norm, scale = normalise(correct_aspect(filled, aspect))
        conf = confidence_channel(raw, valid)
        conf[~body_ok, :N_BODY] = 0.0
        np.save(os.path.join(out, name + ".npy"), norm)
        np.save(os.path.join(out, name + ".conf.npy"), conf)
        person, sign, video = name.split("_")
        return name, {
            "person": person, "sign_id": sign, "video": video,
            "frames": int(norm.shape[0]),
            "joints": int(norm.shape[1]),
            "shoulder_scale": round(scale, 5),
            "aspect": round(aspect, 5),
            "body_missing_frac": round(1 - float(body_ok.mean()), 4),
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
    ap.add_argument("--aspect", type=parse_aspect, default=1.0,
                    help="width:height of the source video, applied to every "
                         "sequence in --src (16:9 for S53-S112)")
    ap.add_argument("--merge", default="",
                    help="existing pose folder; its sequences that are not in "
                         "--src are copied to --out, with missing-body "
                         "frames filled")
    args = ap.parse_args()
    if args.merge and os.path.abspath(args.merge) == os.path.abspath(args.out):
        ap.error("--merge and --out must be different folders")

    os.makedirs(args.out, exist_ok=True)
    seqs = sorted(d for d in os.listdir(args.src)
                  if os.path.isdir(os.path.join(args.src, d)))
    if args.limit:
        seqs = seqs[: args.limit]

    manifest, failures = {}, []
    jobs = [(args.src, args.out, n, args.aspect) for n in seqs]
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

    if args.merge:
        with open(os.path.join(args.merge, "manifest.json")) as f:
            existing = json.load(f)["sequences"]
        in_src, copied, repaired = set(seqs), 0, 0
        for name, entry in existing.items():
            if name in in_src:
                continue
            seq = np.load(os.path.join(args.merge, name + ".npy"))
            conf = np.load(os.path.join(args.merge, name + ".conf.npy"))
            seq, conf, missing = repair_converted(seq, conf)
            np.save(os.path.join(args.out, name + ".npy"), seq)
            np.save(os.path.join(args.out, name + ".conf.npy"), conf)
            repaired += 0 < missing < 1
            manifest[name] = {"aspect": 1.0, **entry,
                              "body_missing_frac": round(missing, 4),
                              "pose_file": os.path.join(args.out, name + ".npy")}
            copied += 1
        print(f"copied {copied} sequences from {args.merge}, "
              f"{repaired} of them with missing-body frames filled")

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
