# -*- coding: utf-8 -*-
"""Dataset quality report for the converted PSL pose data.

Run this before building any lexicon. Its job is to tell you which sequences
are trustworthy, which signs are under-covered, and how much hand data is
actually missing, because all three determine what stages 2 to 4 can achieve.

    python -m pose.quality_report --pose data/pose_ar --out outputs

Writes:
    pose_quality_by_sequence.csv   one row per clip, with a usable flag
    pose_quality_by_sign.csv       one row per sign id, coverage and duration
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

# A clip is flagged unusable if more than this fraction of frames is missing a
# hand. Sign language is expressed with the hands, so a clip with half its hand
# data interpolated is not evidence of anything.
MAX_MISSING = 0.40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="data/pose_ar")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.pose, "manifest.json")))["sequences"]
    os.makedirs(args.out, exist_ok=True)

    seq_rows = []
    by_sign = defaultdict(list)
    for name, m in sorted(man.items()):
        worst = max(m["left_hand_missing_frac"], m["right_hand_missing_frac"])
        both = (m["left_hand_missing_frac"] + m["right_hand_missing_frac"]) / 2
        usable = int(worst <= MAX_MISSING)
        arr = np.load(m["pose_file"], mmap_mode="r")
        span = float(np.abs(np.asarray(arr[:, :, :2])).max())
        row = {
            "sequence": name, "person": m["person"], "sign_id": m["sign_id"],
            "video": m["video"], "frames": m["frames"],
            "duration_s_at_25fps": round(m["frames"] / 25.0, 2),
            "left_hand_missing": m["left_hand_missing_frac"],
            "right_hand_missing": m["right_hand_missing_frac"],
            "mean_hand_missing": round(both, 4),
            "shoulder_scale": m["shoulder_scale"],
            "max_abs_coord": round(span, 3),
            "usable": usable,
        }
        seq_rows.append(row)
        by_sign[m["sign_id"]].append(row)

    sign_rows = []
    for sid, rows in sorted(by_sign.items(), key=lambda kv: int(kv[0][1:])):
        usable = [r for r in rows if r["usable"]]
        sign_rows.append({
            "sign_id": sid,
            "clips": len(rows),
            "usable_clips": len(usable),
            "signers": len({r["person"] for r in rows}),
            "mean_frames": round(float(np.mean([r["frames"] for r in rows])), 1),
            "mean_duration_s": round(float(np.mean(
                [r["duration_s_at_25fps"] for r in rows])), 2),
            "mean_hand_missing": round(float(np.mean(
                [r["mean_hand_missing"] for r in rows])), 4),
            "lexicon_ready": int(len(usable) >= 3),
        })

    with open(os.path.join(args.out, "pose_quality_by_sequence.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seq_rows[0].keys()))
        w.writeheader()
        w.writerows(seq_rows)
    with open(os.path.join(args.out, "pose_quality_by_sign.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sign_rows[0].keys()))
        w.writeheader()
        w.writerows(sign_rows)

    tot = len(seq_rows)
    us = sum(r["usable"] for r in seq_rows)
    print(f"\n=== POSE DATASET QUALITY ===")
    print(f"  sequences              {tot}")
    print(f"  signs                  {len(sign_rows)}")
    print(f"  signers                {len({r['person'] for r in seq_rows})}")
    print(f"  usable clips           {us} ({100 * us / tot:.1f}%)")
    print(f"  signs lexicon-ready    "
          f"{sum(s['lexicon_ready'] for s in sign_rows)} / {len(sign_rows)}")
    print(f"  mean hand-missing      "
          f"{np.mean([r['mean_hand_missing'] for r in seq_rows]):.3f}")
    print(f"  mean clip duration     "
          f"{np.mean([r['duration_s_at_25fps'] for r in seq_rows]):.2f}s")
    worst = sorted(sign_rows, key=lambda s: -s["mean_hand_missing"])[:8]
    print("\n  worst signs by missing hand data:")
    for s in worst:
        print(f"    {s['sign_id']:<5} missing {s['mean_hand_missing']:.3f}  "
              f"usable {s['usable_clips']}/{s['clips']}")
    print(f"\nwrote 2 CSVs to {args.out}/")


if __name__ == "__main__":
    main()
