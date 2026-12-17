# -*- coding: utf-8 -*-
"""Compare stitching methods across the reference sentences.

    python -m scripts.compare_stitching

Runs every sentence through each method, measures motion quality, and writes a
comparison table. Real isolated clips are measured too, as the reference point:
the aim is not to minimise every metric but to land near the values real signing
produces.

Reported per method:
    bone_length_cv          limb stretching. Lower is better; real is the floor
    jerk                    smoothness. Closeness to real is what matters
    transition_jerk_ratio   are joins as smooth as the signs themselves
    hand_travel             has smoothing flattened the reaching motion
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text2gloss.translate import Translator          # noqa: E402
from pose.stitch import stitch                       # noqa: E402
from pose.smooth import smooth                       # noqa: E402
from eval import pose_metrics as PM                  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = ["concat", "crossfade", "bonespace"]
SMOOTHERS = ["none", "one_euro"]


def load_lexicon():
    p = os.path.join(ROOT, "data", "lexicon", "lexicon.json")
    return json.load(open(p, encoding="utf-8"))["entries"]


def spans_for(clips, method, base=8):
    """Frame ranges occupied by transitions, for the jerk-ratio metric."""
    from pose.stitch import adaptive_length
    spans, pos = [], len(clips[0])
    for nxt in clips[1:]:
        if method == "concat":
            pos += len(nxt)
            continue
        n = adaptive_length(clips[0][-1], nxt[0], base)
        spans.append((pos, pos + n))
        pos += n + len(nxt)
    return spans


def main():
    tr = Translator()
    lex = load_lexicon()
    sents = []
    with open(os.path.join(ROOT, "dataset", "reference_sentences.csv"),
              encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sents.append(r)

    real_jerk, real_cv = [], []
    # Reference = the signs these sentences actually use. They are all S1-S52,
    # whose tracking is noisier than S53-S112, so averaging the whole lexicon
    # would understate the jerk of the source clips.
    used = {t.gloss_id for r in sents for t in tr.translate(r["urdu"])[0]}
    print(f"reference signs: {len(used & set(lex))} of {len(lex)} in the lexicon")
    for e in [lex[g] for g in sorted(used) if g in lex]:
        c = np.load(e["pose_file"])
        real_jerk.append(PM.jerk(c))
        real_cv.append(PM.bone_length_cv(c))

    rows, per_sentence = [], []
    for method in METHODS:
        for sm in SMOOTHERS:
            acc = []
            for r in sents:
                toks, _ = tr.translate(r["urdu"])
                clips = [np.load(lex[t.gloss_id]["pose_file"])
                         for t in toks if t.gloss_id in lex]
                if len(clips) < 2:
                    continue
                seq = stitch(clips, method=method)
                seq = smooth(seq, method=sm)
                sp = spans_for(clips, method)
                m = PM.summarise(seq, sp)
                m.update(sentence_id=r["id"], method=method, smoothing=sm)
                acc.append(m)
                if method == "bonespace" and sm == "one_euro":
                    per_sentence.append(m)
            if not acc:
                continue
            agg = {"method": method, "smoothing": sm, "sentences": len(acc)}
            for k in ("bone_length_cv", "transition_bone_cv", "jerk",
                      "peak_velocity", "hand_travel", "duration_s",
                      "transition_jerk_ratio"):
                vals = [a[k] for a in acc if a[k] is not None
                        and not (isinstance(a[k], float) and np.isnan(a[k]))]
                agg[k] = round(float(np.mean(vals)), 5) if vals else None
            rows.append(agg)

    rows.append({"method": "REAL isolated clips", "smoothing": "-",
                 "sentences": len(real_jerk),
                 "bone_length_cv": round(float(np.mean(real_cv)), 5),
                 "transition_bone_cv": round(float(np.mean(real_cv)), 5),
                 "jerk": round(float(np.mean(real_jerk)), 5),
                 "peak_velocity": None, "hand_travel": None,
                 "duration_s": None, "transition_jerk_ratio": None})

    out = os.path.join(ROOT, "outputs")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "stitching_comparison.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "stitching_per_sentence.csv"),
              "w", newline="") as f:
        if per_sentence:
            w = csv.DictWriter(f, fieldnames=list(per_sentence[0].keys()))
            w.writeheader()
            w.writerows(per_sentence)

    print("\n=== STITCHING COMPARISON ===")
    hdr = (f"{'method':<22}{'smooth':<10}{'transBoneCV':>13}"
           f"{'jerk':>9}{'transJerk':>11}{'travel':>9}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        tj = r["transition_jerk_ratio"]
        tv = r["hand_travel"]
        tb = r.get("transition_bone_cv")
        print(f"{r['method']:<22}{r['smoothing']:<10}"
              f"{(f'{tb:.5f}' if tb else '-'):>13}{r['jerk']:>9.4f}"
              f"{(f'{tj:.3f}' if tj else '-'):>11}"
              f"{(f'{tv:.2f}' if tv else '-'):>9}")
    print(f"\nwrote {out}/stitching_comparison.csv")


if __name__ == "__main__":
    main()
