# -*- coding: utf-8 -*-
"""Build the gloss -> pose lexicon. This is stage 2.

For each labelled sign, pick the medoid clip among the usable ones, trim the
rest pose at both ends, and save it under its gloss id. The result is a
dictionary that maps a gloss straight to a motion sequence.

Rest-pose trimming matters more than it sounds. Every clip in an isolated-sign
dataset begins and ends with the signer's hands at rest. Concatenating untrimmed
clips produces a sentence where the signer returns to rest between every sign,
which reads as hesitant and roughly doubles the duration. Trimming is what makes
stitching possible at all.

    python -m pose.build_lexicon --pose data/pose_ar --out data/lexicon
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

MAX_MISSING = 0.60   # better-tracked hand detected in >= 40% of frames; matches model/data.py
MAX_BODY_MISSING = 0.10  # stricter than training: one clip stands for the sign
N_BODY, N_HAND = 33, 21
L_WRIST, R_WRIST = 15, 16


def resample(seq, n=48):
    idx = np.linspace(0, len(seq) - 1, n)
    lo, hi = np.floor(idx).astype(int), np.ceil(idx).astype(int)
    w = (idx - lo)[:, None, None]
    return seq[lo] * (1 - w) + seq[hi] * w


def medoid_index(seqs):
    if len(seqs) == 1:
        return 0
    flat = np.stack([resample(s) for s in seqs]).reshape(len(seqs), -1)
    d = np.linalg.norm(flat[:, None] - flat[None, :], axis=2)
    return int(np.argmin(d.sum(axis=1)))


def trim_rest(seq, quantile=0.35):
    """Drop leading and trailing frames where the hands are near their lowest.

    Rest is defined per clip rather than by an absolute height, because signers
    differ in build and camera distance. Frames whose mean wrist height sits
    below the given quantile of the clip are treated as rest.
    """
    wrists = seq[:, [L_WRIST, R_WRIST], 1]     # y grows downward
    height = wrists.mean(axis=1)
    thresh = np.quantile(height, quantile)
    active = np.where(height <= thresh)[0]     # higher hands = smaller y
    if len(active) < 4:
        return seq, 0, 0
    lo, hi = int(active[0]), int(active[-1]) + 1
    lo = max(0, lo - 2)                        # small lead-in for naturalness
    hi = min(len(seq), hi + 2)
    return seq[lo:hi], lo, len(seq) - hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="data/pose_ar")
    ap.add_argument("--labels", default="dataset/sign_labels.csv")
    ap.add_argument("--out", default="data/lexicon")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    man = json.load(open(os.path.join(args.pose, "manifest.json")))["sequences"]

    labels = {}
    with open(args.labels, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["gloss_id"].strip():
                labels[r["sign_id"]] = r

    by_sign = defaultdict(list)
    for name, m in man.items():
        by_sign[m["sign_id"]].append((name, m))

    entries, skipped = {}, []
    for sid, rows in sorted(by_sign.items(), key=lambda kv: int(kv[0][1:])):
        if sid not in labels:
            skipped.append({"sign_id": sid, "reason": "unlabelled"})
            continue
        good = [(n, m) for n, m in rows
                if min(m["left_hand_missing_frac"],
                       m["right_hand_missing_frac"]) <= MAX_MISSING]
        # Prefer clips with a (nearly) complete body track. If a sign has none,
        # use its most complete clip rather than lose the sign.
        miss = [m.get("body_missing_frac", 0.0) for _, m in good]
        if good and min(miss) > MAX_BODY_MISSING:
            print(f"  {sid} {labels[sid]['gloss_id']}: best clip still misses the "
                  f"body in {100 * min(miss):.0f}% of frames")
            good = [good[int(np.argmin(miss))]]
        else:
            good = [g for g, f in zip(good, miss) if f <= MAX_BODY_MISSING]
        if not good:
            skipped.append({"sign_id": sid, "gloss_id": labels[sid]["gloss_id"],
                            "reason": "no usable clip, hands missing"})
            continue

        seqs = [np.load(m["pose_file"]) for _, m in good]
        k = medoid_index(seqs)
        trimmed, cut_lo, cut_hi = trim_rest(seqs[k])
        gid = labels[sid]["gloss_id"]
        path = os.path.join(args.out, gid + ".npy")
        np.save(path, trimmed.astype(np.float32))
        entries[gid] = {
            "gloss_id": gid, "sign_id": sid,
            "urdu": labels[sid]["urdu"], "english": labels[sid]["english"],
            "source_clip": good[k][0],
            "clips_available": len(rows), "clips_usable": len(good),
            "frames_raw": int(len(seqs[k])), "frames_trimmed": int(len(trimmed)),
            "trimmed_lead": cut_lo, "trimmed_tail": cut_hi,
            "duration_s": round(len(trimmed) / 25.0, 3),
            "pose_file": path,
        }

    with open(os.path.join(args.out, "lexicon.json"), "w", encoding="utf-8") as f:
        json.dump({"entries": entries, "skipped": skipped}, f,
                  indent=1, ensure_ascii=False)

    tot_raw = sum(e["frames_raw"] for e in entries.values())
    tot_trim = sum(e["frames_trimmed"] for e in entries.values())
    print(f"\n=== SIGN LEXICON ===")
    print(f"  glosses built      {len(entries)} / {len(labels)}")
    print(f"  skipped            {len(skipped)}")
    for s in skipped:
        print(f"    {s['sign_id']:<5} {s.get('gloss_id','?'):<12} {s['reason']}")
    print(f"  rest-pose trimmed  {100 * (1 - tot_trim / tot_raw):.1f}% of frames")
    print(f"  mean sign duration {np.mean([e['duration_s'] for e in entries.values()]):.2f}s")
    print(f"\n  lexicon -> {os.path.join(args.out, 'lexicon.json')}")


if __name__ == "__main__":
    main()
