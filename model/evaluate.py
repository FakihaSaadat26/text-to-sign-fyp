# -*- coding: utf-8 -*-
"""Evaluate the motion generator.

Four questions, four metrics:

  1. Can it reconstruct held-out motion?          per-joint position error
  2. Is generated motion close to real motion?    DTW to real clips of the sign
  3. Is generated motion SMOOTH?                  mean jerk vs real clips
  4. IS THE GENERATED SIGN STILL RECOGNISABLE?    classifier accuracy

The fourth is the one that matters, and it is this project's stand-in for
back-translation. A separate classifier is trained on REAL clips only, then
asked to identify GENERATED clips. If it recognises them at a rate close to its
accuracy on real held-out clips, the generator is preserving what makes each
sign that sign. Low reconstruction error with low recognisability would mean the
model has learned to produce average-looking motion that is not any sign at all,
which is the characteristic failure of small motion generators.

Always report the classifier's accuracy on REAL held-out data first. It is the
ceiling; generated accuracy cannot be interpreted without it.

    python -m model.evaluate --ckpt checkpoints/cvae.pt
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

from .data import MotionData, SEQ_LEN
from .cvae import MotionCVAE


def dtw(a, b):
    """DTW distance between two (T, D) sequences, Euclidean per frame."""
    n, m = len(a), len(b)
    d = np.full((n + 1, m + 1), np.inf)
    d[0, 0] = 0.0
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = cost[i - 1, j - 1] + min(d[i - 1, j], d[i, j - 1],
                                               d[i - 1, j - 1])
    return d[n, m] / (n + m)


def jerk(seq):
    """Mean magnitude of the third time derivative: the standard smoothness proxy."""
    v = np.diff(seq, axis=0)
    a = np.diff(v, axis=0)
    j = np.diff(a, axis=0)
    return float(np.linalg.norm(j, axis=-1).mean())


def train_classifier(Xtr, ytr, n_cls, epochs=60, seed=0):
    """Small 1D-CNN sign classifier, trained on real clips only."""
    torch.manual_seed(seed)
    D = Xtr.shape[2]
    net = torch.nn.Sequential(
        torch.nn.Conv1d(D, 128, 5, stride=2, padding=2), torch.nn.GELU(),
        torch.nn.Conv1d(128, 128, 5, stride=2, padding=2), torch.nn.GELU(),
        torch.nn.AdaptiveAvgPool1d(1), torch.nn.Flatten(),
        torch.nn.Dropout(0.3), torch.nn.Linear(128, n_cls),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    X = torch.from_numpy(Xtr).transpose(1, 2)
    y = torch.from_numpy(ytr)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(len(X))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            loss = torch.nn.functional.cross_entropy(net(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net


def accuracy(net, X, y):
    with torch.no_grad():
        p = net(torch.from_numpy(X).transpose(1, 2)).argmax(1).numpy()
    return float((p == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/gan_v7_s0.pt")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--samples", type=int, default=4)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    data = MotionData(test_signers=tuple(ck["test_signers"].split(",")))
    model = MotionCVAE(len(ck["glosses"]), ck["latent"], ck["seq_len"])
    model.load_state_dict(ck["state_dict"]); model.eval()

    Xtr, ytr, dtr = data.split(True)
    Xte, yte, dte = data.split(False)
    F = SEQ_LEN
    Xtr_f = Xtr.reshape(len(Xtr), F, -1)
    Xte_f = Xte.reshape(len(Xte), F, -1)
    dte_n = (dte - data.dur_mean) / data.dur_std

    # --- 1. reconstruction on held-out signer ---
    with torch.no_grad():
        rec, _, _ = model(torch.from_numpy(Xte_f),
                          torch.from_numpy(yte), torch.from_numpy(dte_n))
    rec = rec.numpy()
    err = np.linalg.norm(
        (rec - Xte_f).reshape(len(rec), F, 75, 3) * data.std, axis=-1)
    recon_err = float(err.mean())

    # --- 2/3. sampling: DTW to real, and smoothness ---
    rng = np.random.default_rng(0)
    gen, gen_y = [], []
    for gi in range(len(data.glosses)):
        d = np.full(args.samples, (data.dur[data.train_mask].mean()
                                   - data.dur_mean) / data.dur_std,
                    dtype=np.float32)
        s = model.sample(np.full(args.samples, gi), d).numpy()
        gen.append(s); gen_y.append(np.full(args.samples, gi))
    gen = np.concatenate(gen); gen_y = np.concatenate(gen_y)

    dtws, jr, jg = [], [], []
    for gi in range(len(data.glosses)):
        real = Xte_f[yte == gi]
        if len(real) == 0:
            continue
        fake = gen[gen_y == gi]
        dtws.append(min(dtw(fake[0], r) for r in real))
        jr.append(np.mean([jerk(r.reshape(F, 75, 3)) for r in real]))
        jg.append(np.mean([jerk(f.reshape(F, 75, 3)) for f in fake]))

    # --- 4. recognisability ---
    clf = train_classifier(Xtr_f, ytr, len(data.glosses))
    acc_real = accuracy(clf, Xte_f, yte)
    acc_gen = accuracy(clf, gen, gen_y)
    acc_train = accuracy(clf, Xtr_f, ytr)

    res = {
        "glosses": len(data.glosses),
        "train_clips": int(data.train_mask.sum()),
        "test_clips": int(data.test_mask.sum()),
        "clips_per_gloss": round(float(data.train_mask.sum()) / len(data.glosses), 1),
        "recon_error_per_joint": round(recon_err, 4),
        "dtw_generated_to_real": round(float(np.mean(dtws)), 4),
        "jerk_real": round(float(np.mean(jr)), 5),
        "jerk_generated": round(float(np.mean(jg)), 5),
        "classifier_acc_train_real": round(acc_train, 4),
        "classifier_acc_heldout_real": round(acc_real, 4),
        "classifier_acc_generated": round(acc_gen, 4),
        "recognisability_ratio": round(acc_gen / acc_real, 4) if acc_real else 0.0,
        "chance": round(1 / len(data.glosses), 4),
    }

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "generative_eval.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res.keys()))
        w.writeheader(); w.writerow(res)

    print("\n=== GENERATIVE MODEL EVALUATION (signer-independent) ===")
    for k, v in res.items():
        print(f"  {k:<28} {v}")
    print(f"\nwrote {os.path.join(args.out, 'generative_eval.csv')}")


if __name__ == "__main__":
    main()
