# -*- coding: utf-8 -*-
"""Train the gloss-conditioned motion CVAE.

    python -m model.train --epochs 400 --out checkpoints/cvae.pt

Signer-independent split. With ~20 clips per gloss, the model will overfit if
left alone, so three things hold it back: a small latent, KL regularisation, and
mild data augmentation (time warping and scale jitter) that preserves the
identity of the sign while varying its execution.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from .data import MotionData, SEQ_LEN
from .cvae import MotionCVAE, loss_fn, weighted_loss_fn
from .joints import joint_set, coord_weights, arm_triplets, attach_pairs
from .losses import Anatomy


def augment(x, dur, rng, xy_only=False):
    """Time-warp and scale-jitter. Never mirror.

    Mirroring is the obvious augmentation for pose data and is WRONG here.
    Handedness is lexically contrastive in sign languages: mirroring a
    one-handed sign changes which hand is dominant, and for some signs changes
    the meaning outright. This is worth stating in the report, because
    mirroring is a default in most pose-augmentation code.

    xy_only: translate x and y only. Required when augmenting PHYSICAL
    coordinates (GAN v6 --aug-raw): hand z is relative to the hand root, so
    the root's z is identically 0 (std ~1e-6), and a 0.02 shift there becomes
    ~12,000 standard deviations after standardisation, which the critic spots
    trivially. Off by default so v5 and the CVAE stay reproducible.
    """
    B, T, J, C = x.shape
    out = x.copy()
    # global scale jitter (signer build / camera distance)
    s = rng.uniform(0.93, 1.07, size=(B, 1, 1, 1)).astype(np.float32)
    out = out * s
    # small translation
    t = rng.normal(0, 0.02, size=(B, 1, J if False else 1, C)).astype(np.float32)
    if xy_only:
        t[..., 2:] = 0.0
    out = out + t
    # time warp: resample with a randomly shifted grid
    warped = np.empty_like(out)
    for i in range(B):
        a = rng.uniform(-0.12, 0.12)
        u = np.linspace(0, 1, T)
        u = np.clip(u + a * np.sin(np.pi * u), 0, 1)
        idx = u * (T - 1)
        lo, hi = np.floor(idx).astype(int), np.ceil(idx).astype(int)
        w = (idx - lo)[:, None, None]
        warped[i] = out[i][lo] * (1 - w) + out[i][hi] * w
    d = dur * rng.uniform(0.92, 1.08, size=dur.shape).astype(np.float32)
    return warped, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--latent", type=int, default=32)
    ap.add_argument("--beta", type=float, default=0.002)
    ap.add_argument("--test-signers", default="P5")
    ap.add_argument("--out", default="checkpoints/cvae.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--joints", choices=["all", "refined"], default="all",
                    help="refined = face + upper body + hands, legs dropped")
    ap.add_argument("--weighted", action="store_true",
                    help="v2 loss: face/elbow weighting + anatomical terms")
    ap.add_argument("--select", choices=["best", "final"], default="best",
                    help="best = lowest held-out loss (peeks at the test "
                         "signer); final = last epoch, the fair choice when "
                         "comparing against a GAN, which has no such loss")
    ap.add_argument("--history", default="outputs/train_history.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    joints = joint_set(args.joints)
    data = MotionData(test_signers=tuple(args.test_signers.split(",")),
                      joints=joints)
    print(json.dumps(data.summary(), indent=1))
    in_dim = data.n_joints * 3
    anat = Anatomy(data.mean, data.std, coord_weights(joints),
                   arm_triplets(joints), attach_pairs(joints))

    def objective(recon, x, mu, lv):
        if args.weighted:
            return weighted_loss_fn(recon, x, mu, lv, anat, beta=args.beta)
        return loss_fn(recon, x, mu, lv, beta=args.beta)

    Xtr, ytr, dtr = data.split(True)
    Xte, yte, dte = data.split(False)
    dtr_n = (dtr - data.dur_mean) / data.dur_std
    dte_n = (dte - data.dur_mean) / data.dur_std

    model = MotionCVAE(len(data.glosses), args.latent, SEQ_LEN, in_dim)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_par/1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    Xte_t = torch.from_numpy(Xte.reshape(len(Xte), SEQ_LEN, -1))
    yte_t = torch.from_numpy(yte)
    dte_t = torch.from_numpy(dte_n)

    hist, best, t0 = [], float("inf"), time.time()
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            xb, db = augment(Xtr[idx], dtr_n[idx], rng)
            xb = torch.from_numpy(xb.reshape(len(idx), SEQ_LEN, -1))
            yb = torch.from_numpy(ytr[idx])
            db = torch.from_numpy(db)
            recon, mu, lv = model(xb, yb, db)
            loss, parts = objective(recon, xb, mu, lv)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        tr_loss = tot / len(perm)

        model.eval()
        with torch.no_grad():
            recon, mu, lv = model(Xte_t, yte_t, dte_t)
            te_loss, parts = objective(recon, Xte_t, mu, lv)
            te_loss = te_loss.item()
        hist.append({"epoch": ep, "train": tr_loss, "test": te_loss, **parts})
        keep = te_loss < best if args.select == "best" else ep == args.epochs - 1
        best = min(best, te_loss)
        if keep:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            torch.save({
                "state_dict": model.state_dict(),
                "glosses": data.glosses,
                "latent": args.latent,
                "seq_len": SEQ_LEN,
                "mean": data.mean, "std": data.std,
                "dur_mean": data.dur_mean, "dur_std": data.dur_std,
                "test_signers": args.test_signers,
                "kind": "cvae",
                "joints": joints,
                "in_dim": in_dim,
                "rest_pose": data.rest_pose,
                "weighted": args.weighted,
                "select": args.select,
            }, args.out)
        if ep % 25 == 0 or ep == args.epochs - 1:
            extra = "".join(f" {k} {v:.4f}" for k, v in parts.items())
            print(f"  ep {ep:>4}  train {tr_loss:.4f}  test {te_loss:.4f}  "
                  f"({extra.strip()})", flush=True)

    with open(args.history, "w") as f:
        json.dump(hist, f)
    print(f"\nbest test loss {best:.4f} in {time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
