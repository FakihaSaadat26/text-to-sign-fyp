# -*- coding: utf-8 -*-
"""Train the gloss-conditioned motion GAN.

    python -m model.train_gan --iters 6000 --out checkpoints/gan.pt

Full 109-gloss vocabulary (WLPSL + the 60 extended signs S53-S112):

    python -m model.train_gan --iters 6000 --accel --mbstd --ms 1.0         --labels dataset/sign_labels.csv dataset/sign_labels_ai.csv         --provenance dataset/ai_takes_provenance.csv --out checkpoints/gan_v3.pt

GAN v4 = the v3 command plus --style --bone 1.0 (see model/gan.py).

Same data, same split (P5 held out), same refined joint set, same augmentation
and same joint weighting (body depth ignored) as the v2 CVAE, so the two are directly comparable.

Checkpoint selection. A GAN has no held-out loss to select on, and selecting
by a held-out METRIC would tune on the test signer. So the final iterate is
kept, as an exponential moving average of the generator weights (EMA). EMA is
standard for GANs: individual iterates oscillate around the equilibrium and
their average is markedly better than any one of them. The CVAE it is compared
against is also trained with --select final, so neither model peeks at P5.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from .data import MotionData, SEQ_LEN
from .gan import MotionGenerator, Critic, gradient_penalty
from .joints import (joint_set, coord_weights, arm_triplets, attach_pairs,
                     bone_pairs)
from .losses import Anatomy
from .train import augment


def _eta(t0, it, total):
    """Remaining wall-clock time, from the average step time so far."""
    if it == 0:
        return "--"
    left = (time.time() - t0) / it * (total - it)
    return f"{int(left // 60)}m{int(left % 60):02d}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=6000, help="generator steps")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4, help="generator lr")
    ap.add_argument("--lr-d", type=float, default=3e-4,
                    help="critic lr; two-timescale rule (Heusel et al. 2017) "
                         "lets n_critic drop from 5 to 2, which matters on CPU")
    ap.add_argument("--critic-hidden", type=int, default=128)
    ap.add_argument("--latent", type=int, default=32)
    ap.add_argument("--n-critic", type=int, default=2)
    ap.add_argument("--gp", type=float, default=10.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--joints", choices=["all", "refined"], default="refined")
    ap.add_argument("--uniform", action="store_true",
                    help="disable face/elbow weighting (ablation)")
    ap.add_argument("--accel", action="store_true",
                    help="v2: critic sees accelerations (anti over-smoothing)")
    ap.add_argument("--mbstd", action="store_true",
                    help="v2: minibatch-std critic feature (anti mode collapse)")
    ap.add_argument("--ms", type=float, default=0.0,
                    help="v2: mode-seeking regulariser weight (Mao et al. 2019)")
    ap.add_argument("--style", action="store_true",
                    help="v4: recording-style embedding (WLPSL vs dictionary) "
                         "in generator and critic")
    ap.add_argument("--bone", type=float, default=0.0,
                    help="v4: weight of bone-length variation matching")
    ap.add_argument("--test-signers", default="P5")
    ap.add_argument("--labels", nargs="+", default=["dataset/sign_labels.csv"],
                    help="one or more sign-label CSVs")
    ap.add_argument("--provenance", default=None,
                    help="clip-level split for the extended vocabulary")
    ap.add_argument("--pose-dir", default="data/pose")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads (0 = torch default)")
    ap.add_argument("--minutes", type=float, default=0.0,
                    help="stop and save after this many minutes (0 = no cap)")
    ap.add_argument("--out", default="checkpoints/gan.pt")
    ap.add_argument("--history", default="outputs/train_history_gan.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snapshot-every", type=int, default=1000,
                    help="save EMA snapshots for training-dynamics plots; "
                         "only the final one is used in the comparison")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    joints = joint_set(args.joints)
    data = MotionData(pose_dir=args.pose_dir, labels=args.labels,
                      test_signers=tuple(args.test_signers.split(",")),
                      joints=joints, provenance=args.provenance)
    print(json.dumps(data.summary(), indent=1))
    in_dim = data.n_joints * 3
    anat = Anatomy(data.mean, data.std,
                   coord_weights(joints, uniform=args.uniform),
                   arm_triplets(joints), attach_pairs(joints),
                   bones=bone_pairs(joints))

    Xtr, ytr, dtr = data.split(True)
    dtr_n = ((dtr - data.dur_mean) / data.dur_std).astype(np.float32)
    n_gloss = len(data.glosses)

    # Style of each gloss: 1 if its training clips are dictionary-style (the
    # extended vocabulary), else 0. Every gloss has exactly one style.
    gloss_style = None
    if args.style:
        gloss_style = [int((data.source[data.train_mask & (data.y == gi)]
                            == "ai").any()) for gi in range(n_gloss)]
        print(f"style: {sum(gloss_style)} dictionary-style glosses, "
              f"{n_gloss - sum(gloss_style)} WLPSL")
    G = MotionGenerator(n_gloss, args.latent, SEQ_LEN, in_dim,
                        n_style=2 if args.style else 0)
    if args.style:
        G.dec.gloss_style.copy_(torch.as_tensor(gloss_style))
    D = Critic(n_gloss, in_dim, anat, hidden=args.critic_hidden, seq_len=SEQ_LEN,
               accel=args.accel, mbstd=args.mbstd, gloss_style=gloss_style)
    G_ema = copy.deepcopy(G).eval()
    for p in G_ema.parameters():
        p.requires_grad_(False)
    print(f"generator {sum(p.numel() for p in G.parameters())/1e6:.2f}M  "
          f"critic {sum(p.numel() for p in D.parameters())/1e6:.2f}M")

    optG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.0, 0.9))
    optD = torch.optim.Adam(D.parameters(), lr=args.lr_d, betas=(0.0, 0.9))

    def real_batch():
        idx = rng.choice(len(Xtr), args.batch, replace=False)
        xb, db = augment(Xtr[idx], dtr_n[idx], rng)
        return (torch.from_numpy(xb.reshape(len(idx), SEQ_LEN, -1)),
                torch.from_numpy(ytr[idx]), torch.from_numpy(db))

    def save(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "state_dict": G_ema.state_dict(),
            "glosses": data.glosses,
            "latent": args.latent,
            "seq_len": SEQ_LEN,
            "mean": data.mean, "std": data.std,
            "dur_mean": data.dur_mean, "dur_std": data.dur_std,
            "test_signers": args.test_signers,
            "labels": args.labels,
            "provenance": args.provenance,
            "kind": "gan",
            "joints": joints,
            "in_dim": in_dim,
            "rest_pose": data.rest_pose,
            "weighted": not args.uniform,
            "select": "final-ema",
            "n_style": 2 if args.style else 0,
            "gloss_style": gloss_style,
            "gan_v4": {"style": args.style, "bone": args.bone},
            "gan_v2": {"accel": args.accel, "mbstd": args.mbstd, "ms": args.ms,
                       "iters": args.iters, "iters_done": done[0]},
        }, path)

    hist, t0 = [], time.time()
    done = [0]
    for it in range(args.iters):
        done[0] = it + 1
        # --- critic ---
        for _ in range(args.n_critic):
            x, g, d = real_batch()
            z = torch.randn(len(x), args.latent)
            with torch.no_grad():
                fake = G(z, g, d)
            d_real, d_fake = D(x, g, d), D(fake, g, d)
            gp = gradient_penalty(D, x, fake, g, d)
            # small drift term keeps critic outputs from wandering off
            lossD = (d_fake.mean() - d_real.mean() + args.gp * gp
                     + 1e-3 * d_real.pow(2).mean())
            optD.zero_grad()
            lossD.backward()
            optD.step()

        # --- generator, conditioned on real labels and durations ---
        x, g, d = real_batch()
        z = torch.randn(len(x), args.latent)
        fake = G(z, g, d)
        adv = -D(fake, g, d).mean()
        lossG = adv
        ms = torch.zeros(())
        if args.ms > 0:
            # Mode seeking: pair each sample with a second latent for the same
            # gloss and duration; penalise a small output/latent distance ratio.
            z2 = torch.randn_like(z)
            fake2 = G(z2, g, d)
            ratio = ((fake - fake2).abs().mean((1, 2))
                     / (z - z2).abs().mean(1))
            ms = 1.0 / (ratio + 1e-5)
            ms = ms.mean()
            lossG = lossG + args.ms * ms
        bone = torch.zeros(())
        if args.bone > 0:
            # Match the batch-mean per-bone length variation of real clips with
            # the same glosses. Matching, not minimising: real 2D bones vary.
            bone = (anat.bone_cv(fake).mean(0)
                    - anat.bone_cv(x).mean(0)).abs().mean()
            lossG = lossG + args.bone * bone
        optG.zero_grad()
        lossG.backward()
        optG.step()

        with torch.no_grad():
            for pe, p in zip(G_ema.parameters(), G.parameters()):
                pe.mul_(args.ema).add_(p, alpha=1 - args.ema)

        wdist = (d_real.mean() - d_fake.mean()).item()
        if it % 50 == 0 or it == args.iters - 1:
            hist.append({"iter": it, "wdist": wdist, "gp": gp.item(),
                         "adv": adv.item(), "ms": ms.item(),
                         "bone": bone.item()})
        if it % 250 == 0 or it == args.iters - 1:
            print(f"  it {it:>5}  W {wdist:.4f}  gp {gp.item():.4f}  "
                  f"adv {adv.item():.4f}  bone {bone.item():.4f}  "
                  f"{time.time()-t0:.0f}s  eta {_eta(t0, it, args.iters)}",
                  flush=True)
        if args.snapshot_every and it and it % args.snapshot_every == 0:
            save(args.out.replace(".pt", f"_it{it}.pt"))
        if args.minutes and time.time() - t0 > args.minutes * 60:
            print(f"  time budget reached at it {it}", flush=True)
            break

    save(args.out)
    os.makedirs(os.path.dirname(args.history) or ".", exist_ok=True)
    with open(args.history, "w") as f:
        json.dump(hist, f)
    print(f"\ndone in {time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
