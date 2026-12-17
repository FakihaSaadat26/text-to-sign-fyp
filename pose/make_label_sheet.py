# -*- coding: utf-8 -*-
"""Build a label-recovery pack for the 52 unlabelled signs.

You have motion but no labels. A fluent signer cannot read a .npy file, but can
usually name a sign from watching a stick figure perform it. This script picks
the single most representative clip for each sign, renders it as an animation,
and produces a blank sheet for the signer to fill in.

Representative clip = the medoid: the clip whose average DTW-free distance to
the other clips of the same sign is smallest, computed on time-resampled
sequences. The medoid is preferred over the mean because averaging two
executions of a sign produces motion that belongs to neither and is often
unrecognisable.

    python -m pose.make_label_sheet --pose data/pose_ar --out outputs/label_pack

Take the resulting folder to your signer. Expect roughly an hour for 52 signs.
Signs whose clips are mostly missing hand data may be unnameable; those are
flagged in the sheet so nobody wastes time on them.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

from .visualise import render, save_gif

TARGET_LEN = 48          # frames every clip is resampled to for comparison
MAX_MISSING = 0.40


def resample(seq, n=TARGET_LEN):
    idx = np.linspace(0, len(seq) - 1, n)
    lo = np.floor(idx).astype(int)
    hi = np.ceil(idx).astype(int)
    w = (idx - lo)[:, None, None]
    return seq[lo] * (1 - w) + seq[hi] * w


def medoid(seqs):
    """Index of the clip closest to all the others."""
    if len(seqs) == 1:
        return 0
    R = np.stack([resample(s) for s in seqs])
    flat = R.reshape(len(R), -1)
    d = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=2)
    return int(np.argmin(d.sum(axis=1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default="data/pose_ar")
    ap.add_argument("--out", default="outputs/label_pack")
    ap.add_argument("--size", type=int, default=520)
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.pose, "manifest.json")))["sequences"]
    os.makedirs(args.out, exist_ok=True)

    by_sign = defaultdict(list)
    for name, m in man.items():
        by_sign[m["sign_id"]].append((name, m))

    rows = []
    for sid in sorted(by_sign, key=lambda s: int(s[1:])):
        entries = by_sign[sid]
        good = [(n, m) for n, m in entries
                if max(m["left_hand_missing_frac"],
                       m["right_hand_missing_frac"]) <= MAX_MISSING]
        pool = good or entries
        seqs, confs = [], []
        for n, m in pool:
            seqs.append(np.load(m["pose_file"]))
            cp = m["pose_file"].replace(".npy", ".conf.npy")
            confs.append(np.load(cp) if os.path.exists(cp) else None)

        k = medoid(seqs)
        name = pool[k][0]
        gif = os.path.join(args.out, f"{sid}.gif")
        save_gif(render(seqs[k], confs[k], args.size, stride=2), gif, fps=15)

        miss = float(np.mean([max(m["left_hand_missing_frac"],
                                  m["right_hand_missing_frac"])
                              for _, m in entries]))
        rows.append({
            "sign_id": sid,
            "clip_shown": name,
            "usable_clips": len(good),
            "total_clips": len(entries),
            "mean_hand_missing": round(miss, 3),
            "confidence_warning": "LOW - hands often missing" if not good else "",
            "urdu": "",
            "english": "",
            "signer_confident": "",
            "notes": "",
        })
        print(f"  {sid:<5} -> {os.path.basename(gif)}  "
              f"(from {name}, {len(good)}/{len(entries)} usable)")

    sheet = os.path.join(args.out, "labelling_sheet.csv")
    with open(sheet, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    readme = os.path.join(args.out, "INSTRUCTIONS.md")
    with open(readme, "w", encoding="utf-8") as f:
        f.write(
            "# Sign labelling session\n\n"
            "For each S*.gif in this folder, play the animation and ask the "
            "signer what sign it is.\n\n"
            "Fill in `labelling_sheet.csv`:\n\n"
            "- `urdu` — the Urdu word, as the signer says it\n"
            "- `english` — the English equivalent\n"
            "- `signer_confident` — yes / unsure / cannot tell\n"
            "- `notes` — anything relevant: regional variant, two possible "
            "readings, sign looks incomplete\n\n"
            "Rules for the session, which matter for the validity of "
            "everything downstream:\n\n"
            "1. Do not suggest words. Show the animation and wait. A prompted "
            "label is not evidence.\n"
            "2. Record `unsure` honestly. A guessed label will silently "
            "corrupt your lexicon and your evaluation set.\n"
            "3. Rows marked LOW in `confidence_warning` have mostly missing "
            "hand data. Show them last, and do not be surprised if they are "
            "unnameable.\n"
            "4. If possible, run the session with two signers independently "
            "and compare. Agreement between them is a number you can report; "
            "it is the inter-annotator agreement for your vocabulary.\n"
        )

    print(f"\nwrote {len(rows)} GIFs + {sheet}")
    print(f"instructions -> {readme}")


if __name__ == "__main__":
    main()
