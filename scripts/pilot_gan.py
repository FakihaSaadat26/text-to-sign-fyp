# -*- coding: utf-8 -*-
"""Compare GAN checkpoints using TRAINING signers only (P1-P4).

Used to choose hyperparameters (e.g. the --bone weight for GAN v6) without
looking at the held-out signer. Choosing on P5 metrics would tune on the test
set, and the final model.compare numbers would then be optimistic.

Every number here is relative to real P1-P4 motion, so it says which
checkpoint is closer to the training distribution. It is a selection tool,
not a result: report model.compare (P5) for the chosen checkpoint only.

    python -m scripts.pilot_gan --ckpts checkpoints/gan.pt checkpoints/pilot_b50.pt \
        --names v5 b50
"""
import argparse
import json

import numpy as np

from model.compare import (load_model, generate, train_clf, clf_eval,
                           bone_cv, wrist_attach, group_jerk, apd_within)
from model.data import MotionData, SEQ_LEN
from model.joints import REFINED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=2, help="samples per train clip")
    ap.add_argument("--out", default="outputs/pilot_gan.json")
    ap.add_argument("--pose-dir", default="data/pose_ar",
                    help="real data to score against; use the folder the "
                         "checkpoints were trained on")
    args = ap.parse_args()
    assert len(args.ckpts) == len(args.names)

    data = MotionData(pose_dir=args.pose_dir, test_signers=("P5",),
                      joints=REFINED)
    tr = data.train_mask
    R, y, dur = data.X[tr][..., :2], data.y[tr], data.dur[tr]
    mu, sd = data.mean[..., :2], data.std[..., :2]
    allj = list(range(len(REFINED)))

    def flat(X):
        return ((X - mu) / sd).reshape(len(X), SEQ_LEN, -1).astype(np.float32)

    # Classifier: real P1-P3, so it is scored on generated clips whose
    # conditions (gloss, duration) come from P4.
    who = data.who[tr]
    fit, held = who != "P4", who == "P4"
    clf = train_clf(flat(R[fit]), y[fit], len(data.glosses), seed=0)
    real_acc, _, _ = clf_eval(clf, flat(R[held]), y[held])

    real = {"bone_cv": bone_cv(R), "wrist": wrist_attach(R),
            "jerk": group_jerk(R, allj), "apd": apd_within(R, y, allj)}
    rows = {"real_P1-P4": {"bone_cv": round(real["bone_cv"], 4),
                           "wrist": round(real["wrist"], 4),
                           "jerk_ratio": 1.0, "apd_ratio": 1.0,
                           "acc_P4cond": round(real_acc, 4)}}

    for name, path in zip(args.names, args.ckpts):
        model, ck, joints = load_model(path)
        assert ck["glosses"] == data.glosses, "gloss inventory mismatch"
        G = np.concatenate([generate(model, ck, joints,
                                     [data.glosses[i] for i in y], dur, seed=s)
                            for s in range(args.k)])
        Gy = np.tile(y, args.k)
        Gp4 = np.concatenate([generate(model, ck, joints,
                                       [data.glosses[i] for i in y[held]],
                                       dur[held], seed=100 + s)
                              for s in range(args.k)])
        acc, _, _ = clf_eval(clf, flat(Gp4), np.tile(y[held], args.k))
        it = ck.get("gan_v2", {}).get("iters_done")
        rows[name] = {
            "iters": it,
            "bone_w": ck.get("bone"),
            "bone_cv": round(bone_cv(G), 4),
            "wrist": round(wrist_attach(G), 4),
            "jerk_ratio": round(group_jerk(G, allj) / real["jerk"], 3),
            "apd_ratio": round(apd_within(G, Gy, allj) / real["apd"], 3),
            "acc_P4cond": round(acc, 4),
        }

    cols = ["iters", "bone_w", "bone_cv", "wrist", "jerk_ratio",
            "apd_ratio", "acc_P4cond"]
    print(f"\n{'model':<14}" + "".join(f"{c:>12}" for c in cols))
    for n, r in rows.items():
        print(f"{n:<14}" + "".join(f"{str(r.get(c, '')):>12}" for c in cols))
    print("\nbone_cv and wrist: closer to real is better; ratios: closer to "
          "1.0; acc_P4cond: higher (classifier trained on real P1-P3).")
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
