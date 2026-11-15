# -*- coding: utf-8 -*-
"""Side-by-side table of two or more model.evaluate_vocab runs.

    python -m scripts.compare_vocab_runs \
        --runs outputs/eval_vocab outputs/eval_vocab_v4 --names gan_v3 gan_v4

Reads each run's metrics.json and writes outputs/eval_vocab_compare.csv with
one row per (subset, metric) and a `closer_to_real` column.

Fairness check. evaluate_vocab trains its reference classifiers with fixed
seeds on the same data, so two runs are comparable only if their REAL
reference numbers agree. That is asserted here: if they differ, the data or
the evaluation code changed between runs, and the table would compare
apples to oranges.
"""
import argparse
import csv
import json
import math
import os

# metric -> how "better" is judged: low, high, one (ratio, target 1.0),
# ref (closest to the real value)
DIRECTION = {
    "acc_top1": "high", "acc_top5": "high", "tstr_top1": "high",
    "tstr_top5": "high", "dtw_all": "low", "dtw_best_of_k": "low",
    "dtw_face": "low", "dtw_elbows": "low", "dtw_wrists": "low",
    "dtw_hands": "low", "dtw_torso": "low", "fmd": "low",
    "apd_ratio": "one", "speed_ratio": "one", "jerk_ratio": "one",
    "elbow_angle_w1": "low", "elbow_rom_ratio": "one",
    "face_speed_ratio": "one", "bone_cv": "ref", "wrist_attach": "ref",
}


def score(metric, value, real):
    d = DIRECTION[metric]
    if d == "low":
        return value
    if d == "high":
        return -value
    if d == "one":
        return abs(math.log(max(value, 1e-9)))
    return abs(value - real)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/eval_vocab_compare.csv")
    args = ap.parse_args()
    assert len(args.runs) == len(args.names)

    runs = [json.load(open(os.path.join(r, "metrics.json"))) for r in args.runs]
    subsets = list(runs[0]["subsets"])

    for sub in subsets:
        refs = [r["subsets"][sub]["real"] for r in runs]
        for k in refs[0]:
            vals = [round(x[k], 4) for x in refs]
            assert len(set(vals)) == 1, (
                f"real reference {sub}/{k} differs between runs: {vals}; "
                "the runs are not comparable")

    rows = []
    for sub in subsets:
        real = runs[0]["subsets"][sub]["real"]
        for metric in DIRECTION:
            vals = {n: r["subsets"][sub]["model"][metric]
                    for n, r in zip(args.names, runs)}
            ref = real.get(metric, 1.0 if DIRECTION[metric] == "one" else None)
            sc = {n: score(metric, round(v, 4), ref) for n, v in vals.items()}
            best = min(sc, key=sc.get)
            if sum(abs(s - sc[best]) < 1e-9 for s in sc.values()) > 1:
                best = "tie"
            rows.append({"subset": sub, "metric": metric,
                         "better": DIRECTION[metric],
                         **{n: round(v, 4) for n, v in vals.items()},
                         "real": "" if ref is None else round(ref, 4),
                         "closer_to_real": best})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    print(f"{'subset':<7}{'metric':<18}" + "".join(f"{n:>10}" for n in args.names)
          + f"{'real':>10}  better")
    for r in rows:
        print(f"{r['subset']:<7}{r['metric']:<18}"
              + "".join(f"{r[n]:>10}" for n in args.names)
              + f"{str(r['real']):>10}  {r['closer_to_real']}")
    wins = {n: sum(r["closer_to_real"] == n for r in rows) for n in args.names}
    print(f"\nwins: {wins}  (of {len(rows)})\nwrote {args.out}")


if __name__ == "__main__":
    main()
