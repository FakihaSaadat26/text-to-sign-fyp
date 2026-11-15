# -*- coding: utf-8 -*-
"""Evaluate a generator trained on the full 109-gloss vocabulary.

    python -m model.evaluate_vocab --ckpt checkpoints/gan_v3.pt

Writes outputs/eval_vocab/{metrics.csv, per_gloss.csv, metrics.json} and
prints a summary. EVALUATION.md interprets the numbers.

Two test subsets, never pooled:

  wlpsl   the 49 original glosses, tested on signer P5, who is never seen in
          training. Same protocol as model/compare.py, so these numbers are
          comparable with the stage 2b table in the README.
  new     the 60 extended glosses (S53-S112), tested on each sign's ONE real
          dictionary recording (take V5). Every training take for these signs
          is AI-generated, so this subset measures whether a generator taught
          on synthetic motion produces something close to a real signer.

Pooling them would let 300 easy AI-like samples hide a failure on real
signing, or the reverse. Every metric is therefore reported per subset, next
to a REAL reference computed the same way on real clips.

The metrics reuse model/compare.py's implementations (DTW, classifier,
Frechet distance, motion and anatomy), so definitions match the earlier
comparison exactly. See that file's docstring for what each one measures.

Caveat that belongs next to every "new" number: with one real test clip per
sign, per-gloss results for the new signs rest on a single example, and the
real classifier itself was trained on AI-generated takes for those signs.
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

from .compare import (load_model, generate, dtw_group, bootstrap_ci,
                      train_clf, clf_eval, frechet, group_speed, group_jerk,
                      elbow_angles, wasserstein1, bone_cv, wrist_attach,
                      apd_within)
from .data import MotionData, SEQ_LEN
from .joints import REFINED, local_groups, arm_triplets

SUBSETS = ("wlpsl", "new")


def data_check(data, X2):
    """How independent is each test set from its training data?

    Same-sign DTW (all refined joints, image plane) between training clips and
    test clips, next to the variation between two real signers. If the
    training clips sit much closer to the test clips than one real signer
    sits to another, the test set is not independent and its scores are
    optimistic. Model-free, so it can be read before any training.
    """
    idx = list(range(X2.shape[2]))

    def dist(a, b):
        return dtw_group(X2[np.asarray(a)], X2[np.asarray(b)], idx)

    def cross(src_mask, dst_mask):
        a, b = [], []
        for t in np.where(dst_mask)[0]:
            for s in np.where(src_mask & (data.y == data.y[t]))[0]:
                a.append(s); b.append(t)
        return dist(a, b)

    def within(mask):
        ii = np.where(mask)[0]
        a, b = [], []
        for k, i in enumerate(ii):
            for j in ii[k + 1:]:
                if data.y[i] == data.y[j]:
                    a.append(i); b.append(j)
        return dist(a, b)

    w, n = data.source == "wlpsl", data.source == "ai"
    rows = {
        "wlpsl_signer_to_signer": cross(data.who == "P1", data.who == "P2"),
        "wlpsl_train_to_test": cross(data.train_mask & w, data.test_mask & w),
        "new_train_to_test": cross(data.train_mask & n, data.test_mask & n),
        "new_train_to_train": within(data.train_mask & n),
    }
    return {k: {"n_pairs": int(len(v)), "dtw_mean": round(float(v.mean()), 4),
                "dtw_median": round(float(np.median(v)), 4)}
            for k, v in rows.items()}
DTW_GROUPS = ("all", "face", "elbows", "wrists", "hands", "torso")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/gan_v3.pt")
    ap.add_argument("--name", default=None)
    ap.add_argument("--labels", nargs="+",
                    default=["dataset/sign_labels.csv", "dataset/sign_labels_ai.csv"])
    ap.add_argument("--provenance", default="dataset/ai_takes_provenance.csv")
    ap.add_argument("--k", type=int, default=5, help="samples per test clip")
    ap.add_argument("--tstr-per-gloss", type=int, default=20)
    ap.add_argument("--clf-seeds", type=int, default=3)
    ap.add_argument("--out", default="outputs/eval_vocab")
    args = ap.parse_args()
    name = args.name or os.path.splitext(os.path.basename(args.ckpt))[0]

    data = MotionData(labels=args.labels, provenance=args.provenance,
                      joints=REFINED)
    print(json.dumps(data.summary(), indent=1))
    groups = local_groups(REFINED)
    groups["all"] = list(range(len(REFINED)))
    trip = arm_triplets(REFINED)
    gl, n_cls = data.glosses, len(data.glosses)

    X2 = data.X[..., :2]
    mu, sd = data.mean[..., :2], data.std[..., :2]

    def flat(X):
        return ((X - mu) / sd).reshape(len(X), SEQ_LEN, -1).astype(np.float32)

    sub_of = {"wlpsl": data.source == "wlpsl", "new": data.source == "ai"}
    tr = data.train_mask
    te = {s: data.test_mask & m for s, m in sub_of.items()}
    trs = {s: tr & m for s, m in sub_of.items()}

    print("\ndata independence check ...", flush=True)
    check = data_check(data, X2)
    for k, v in check.items():
        print(f"  {k:<26} DTW {v['dtw_mean']:.4f}  ({v['n_pairs']} pairs)")

    model, ck, joints = load_model(args.ckpt)
    assert ck["glosses"] == gl, (
        "checkpoint gloss inventory differs from the data; was it trained "
        "with the same --labels and --provenance?")

    # Classifiers on ALL training clips (real WLPSL + AI takes), 109 classes.
    print(f"\ntraining {args.clf_seeds} reference classifiers ...", flush=True)
    clfs = [train_clf(flat(X2[tr]), data.y[tr], n_cls, seed=s)
            for s in range(args.clf_seeds)]

    # TSTR set: generated only, every gloss, durations drawn from train clips.
    rng = np.random.default_rng(1)
    tg, td = [], []
    for gi, g in enumerate(gl):
        pool = data.dur[tr & (data.y == gi)]
        tg += [g] * args.tstr_per_gloss
        td += list(rng.choice(pool, args.tstr_per_gloss))
    S = generate(model, ck, joints, tg, td, seed=1)
    Sy = np.repeat(np.arange(n_cls), args.tstr_per_gloss)
    print("training TSTR classifiers on generated clips ...", flush=True)
    tstr_clfs = [train_clf(flat(S), Sy, n_cls, seed=s)
                 for s in range(args.clf_seeds)]

    rows, per_gloss, report = [], [], {}
    for sub in SUBSETS:
        Rte, yte, dte = X2[te[sub]], data.y[te[sub]], data.dur[te[sub]]
        Rtr, ytr = X2[trs[sub]], data.y[trs[sub]]
        print(f"\n=== {sub}: {len(yte)} real test clips, "
              f"{len(np.unique(yte))} glosses", flush=True)

        rep_g = np.repeat([gl[i] for i in yte], args.k)
        G = generate(model, ck, joints, rep_g, np.repeat(dte, args.k), seed=0)
        Gy = np.repeat(yte, args.k)
        owner = np.repeat(np.arange(len(yte)), args.k)

        r, ref = {}, {}
        # --- fidelity: DTW to nearest real test clip of the same gloss ---
        nearest_all = None
        for gname in DTW_GROUPS:
            idx = groups[gname]
            pa, pb = [], []
            for s in range(len(G)):
                for t in np.where(yte == Gy[s])[0]:
                    pa.append(s); pb.append(t)
            pa, pb = np.asarray(pa), np.asarray(pb)
            dist = dtw_group(G[pa], Rte[pb], idx)
            nearest = np.array([dist[pa == s].min() for s in range(len(G))])
            own = np.array([dist[(pa == s) & (pb == owner[s])][0]
                            for s in range(len(G))])
            r[f"dtw_{gname}"] = float(nearest.mean())
            if gname == "all":
                nearest_all = nearest
                lo, hi = bootstrap_ci(nearest)
                r["dtw_all_ci"] = f"[{lo:.3f}, {hi:.3f}]"
                r["dtw_best_of_k"] = float(own.reshape(len(yte), args.k)
                                           .min(1).mean())
            print(f"  dtw {gname:<7} {nearest.mean():.4f}", flush=True)

        # --- accuracy: real-trained classifier on generated clips ---
        a1, a5, fm, r1, r5 = [], [], [], [], []
        preds = []
        for c in clfs:
            g1, g5, fg = clf_eval(c, flat(G), Gy)
            t1, t5, fr = clf_eval(c, flat(Rte), yte)
            a1.append(g1); a5.append(g5); r1.append(t1); r5.append(t5)
            fm.append(frechet(fg, fr))
            with torch.no_grad():
                preds.append(c(torch.from_numpy(flat(G)).transpose(1, 2))
                             .argmax(1).numpy())
        r["acc_top1"], r["acc_top1_sd"] = float(np.mean(a1)), float(np.std(a1))
        r["acc_top5"] = float(np.mean(a5))
        ref["acc_top1"], ref["acc_top5"] = float(np.mean(r1)), float(np.mean(r5))
        r["fmd"] = float(np.mean(fm))

        # --- TSTR: trained on generated only, tested on this subset's real ---
        ts = [clf_eval(c, flat(Rte), yte)[:2] for c in tstr_clfs]
        r["tstr_top1"] = float(np.mean([t[0] for t in ts]))
        r["tstr_top1_sd"] = float(np.std([t[0] for t in ts]))
        r["tstr_top5"] = float(np.mean([t[1] for t in ts]))
        ref["tstr_top1"], ref["tstr_top5"] = ref["acc_top1"], ref["acc_top5"]

        # --- diversity, motion, elbow, face, anatomy ---
        sub_g = np.isin(Sy, np.unique(yte))
        r["apd_ratio"] = (apd_within(S[sub_g], Sy[sub_g], groups["all"])
                          / apd_within(Rtr, ytr, groups["all"]))
        r["speed_ratio"] = group_speed(G, groups["all"]) / group_speed(Rte, groups["all"])
        r["jerk_ratio"] = group_jerk(G, groups["all"]) / group_jerk(Rte, groups["all"])
        ang, ang_r = elbow_angles(G, trip), elbow_angles(Rte, trip)
        r["elbow_angle_w1"] = wasserstein1(ang, ang_r)
        r["elbow_rom_ratio"] = (float((ang.max(1) - ang.min(1)).mean())
                                / float((ang_r.max(1) - ang_r.min(1)).mean()))
        r["face_speed_ratio"] = (group_speed(G, groups["face"])
                                 / group_speed(Rte, groups["face"]))
        r["bone_cv"], ref["bone_cv"] = bone_cv(G), bone_cv(Rte)
        r["wrist_attach"], ref["wrist_attach"] = wrist_attach(G), wrist_attach(Rte)
        report[sub] = {"model": r, "real": ref, "n_test": int(len(yte)),
                       "n_glosses": int(len(np.unique(yte)))}

        # --- per gloss ---
        P = np.stack(preds)                                   # (seeds, N)
        for gi in np.unique(yte):
            m = Gy == gi
            per_gloss.append({
                "subset": sub, "gloss": gl[gi],
                "n_real_test": int((yte == gi).sum()),
                "acc_generated": round(float((P[:, m] == gi).mean()), 3),
                "dtw_all": round(float(nearest_all[m].mean()), 4),
            })

    # ------------------------------------------------------------- write
    spec = [
        ("accuracy", "acc_top1", "high"), ("accuracy", "acc_top5", "high"),
        ("accuracy", "tstr_top1", "high"), ("accuracy", "tstr_top5", "high"),
        ("fidelity", "dtw_all", "low"), ("fidelity", "dtw_best_of_k", "low"),
        ("fidelity", "dtw_face", "low"), ("fidelity", "dtw_elbows", "low"),
        ("fidelity", "dtw_wrists", "low"), ("fidelity", "dtw_hands", "low"),
        ("fidelity", "dtw_torso", "low"), ("realism", "fmd", "low"),
        ("diversity", "apd_ratio", "1.0"), ("motion", "speed_ratio", "1.0"),
        ("motion", "jerk_ratio", "1.0"), ("elbow", "elbow_angle_w1", "low"),
        ("elbow", "elbow_rom_ratio", "1.0"), ("face", "face_speed_ratio", "1.0"),
        ("anatomy", "bone_cv", "~ real"), ("anatomy", "wrist_attach", "~ real"),
    ]
    one = {"apd_ratio", "speed_ratio", "jerk_ratio", "elbow_rom_ratio",
           "face_speed_ratio"}
    for fam, key, better in spec:
        row = {"family": fam, "metric": key, "better": better}
        for sub in SUBSETS:
            row[f"{sub}_model"] = round(report[sub]["model"][key], 4)
            real = report[sub]["real"].get(key, 1.0 if key in one else
                                           (0.0 if key == "elbow_angle_w1" else ""))
            row[f"{sub}_real"] = round(real, 4) if real != "" else ""
        rows.append(row)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(args.out, "per_gloss.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_gloss[0]))
        w.writeheader(); w.writerows(per_gloss)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"model": name, "ckpt": args.ckpt, "subsets": report,
                   "data_check": check,
                   "data": data.summary(), "chance": 1.0 / n_cls,
                   "protocol": {"k": args.k, "tstr_per_gloss": args.tstr_per_gloss,
                                "clf_seeds": args.clf_seeds,
                                "joints": "refined-61, image plane"}},
                  f, indent=1, default=str)

    print(f"\n=== SUMMARY ({name}; chance = {1/n_cls:.3f}) ===")
    print(f"{'metric':<18}{'better':<8}{'wlpsl':>9}{'real':>9}{'new':>9}{'real':>9}")
    for r in rows:
        print(f"{r['metric']:<18}{r['better']:<8}{r['wlpsl_model']:>9}"
              f"{str(r['wlpsl_real']):>9}{r['new_model']:>9}{str(r['new_real']):>9}")
    print(f"\nwrote {args.out}/metrics.csv, per_gloss.csv, metrics.json")


if __name__ == "__main__":
    main()
