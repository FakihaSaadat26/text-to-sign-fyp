# -*- coding: utf-8 -*-
"""Train the gloss-conditioned motion GAN.

    python -m model.train_gan --iters 6000 --out checkpoints/gan.pt

Full 112-sign vocabulary, five human signers, P1-P4 train / P5 held out:

    python -m model.train_gan --iters 6000 --accel --mbstd --ms 1.0 --bone 1.0 \
        --out checkpoints/gan.pt                                  # v5

v6 (augmentation in physical units, stronger bone matching, resumable):

    python -m model.train_gan --iters 12000 --accel --mbstd --ms 1.0 \
        --bone 100 --aug-raw --out checkpoints/gan_v6.pt
    # after a crash or a --minutes stop, run the same command with --resume

v7, the current model (corrected data in data/pose_ar, bone weight 3):

    python -m model.train_gan --iters 12000 --accel --mbstd --ms 1.0 \
        --bone 3 --aug-raw --seed 0 --out checkpoints/gan_v7_s0.pt

v5 and v6 were trained on the old data: add --pose-dir data/pose.

Same data, same split, refined joint set, augmentation and joint weighting
(body depth ignored) as the CVAE, so the two are directly comparable.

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
    ap.add_argument("--bone", type=float, default=0.0,
                    help="v4: weight of bone-length variation matching")
    ap.add_argument("--aug-raw", action="store_true",
                    help="v6: augment in physical (shoulder-width) units, THEN "
                         "standardise. v5 and earlier augmented standardised "
                         "data, where the scale jitter scales each coordinate "
                         "about the mean pose and the 0.02 shift is negligible")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>_state.pt (critic, both "
                         "generators, optimisers, RNG and history)")
    ap.add_argument("--test-signers", default="P5")
    ap.add_argument("--labels", nargs="+", default=["dataset/sign_labels.csv"],
                    help="one or more sign-label CSVs")
    ap.add_argument("--pose-dir", default="data/pose_ar")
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
                      joints=joints)
    print(json.dumps(data.summary(), indent=1))
    in_dim = data.n_joints * 3
    anat = Anatomy(data.mean, data.std,
                   coord_weights(joints, uniform=args.uniform),
                   arm_triplets(joints), attach_pairs(joints),
                   bones=bone_pairs(joints))

    Xtr, ytr, dtr = data.split(True)
    Xraw = data.X[data.train_mask]          # physical units, for --aug-raw
    dtr_n = ((dtr - data.dur_mean) / data.dur_std).astype(np.float32)
    n_gloss = len(data.glosses)

    G = MotionGenerator(n_gloss, args.latent, SEQ_LEN, in_dim)
    D = Critic(n_gloss, in_dim, anat, hidden=args.critic_hidden, seq_len=SEQ_LEN,
               accel=args.accel, mbstd=args.mbstd)
    G_ema = copy.deepcopy(G).eval()
    for p in G_ema.parameters():
        p.requires_grad_(False)
    print(f"generator {sum(p.numel() for p in G.parameters())/1e6:.2f}M  "
          f"critic {sum(p.numel() for p in D.parameters())/1e6:.2f}M")

    optG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.0, 0.9))
    optD = torch.optim.Adam(D.parameters(), lr=args.lr_d, betas=(0.0, 0.9))

    def real_batch():
        idx = rng.choice(len(Xtr), args.batch, replace=False)
        if args.aug_raw:
            xb, db = augment(Xraw[idx], dtr_n[idx], rng, xy_only=True)
            xb = data.norm(xb).astype(np.float32)
        else:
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
            "kind": "gan",
            "joints": joints,
            "in_dim": in_dim,
            "rest_pose": data.rest_pose,
            "weighted": not args.uniform,
            "select": "final-ema",
            "bone": args.bone,
            "aug_raw": args.aug_raw,
            "seed": args.seed,
            "gan_v2": {"accel": args.accel, "mbstd": args.mbstd, "ms": args.ms,
                       "iters": args.iters, "iters_done": done[0]},
        }, path)

    state_path = args.out.replace(".pt", "_state.pt")

    def save_state():
        """Everything needed to continue training exactly where it stopped."""
        os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
        tmp = state_path + ".tmp"
        torch.save({"G": G.state_dict(), "D": D.state_dict(),
                    "G_ema": G_ema.state_dict(),
                    "optG": optG.state_dict(), "optD": optD.state_dict(),
                    "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "hist": hist, "done": done[0],
                    "elapsed": elapsed0 + time.time() - t0,
                    "args": vars(args)}, tmp)
        os.replace(tmp, state_path)      # never leave a half-written state

    hist, start, elapsed0, t0 = [], 0, 0.0, time.time()
    done = [0]
    if args.resume:
        st = torch.load(state_path, weights_only=False)
        G.load_state_dict(st["G"])
        D.load_state_dict(st["D"])
        G_ema.load_state_dict(st["G_ema"])
        optG.load_state_dict(st["optG"])
        optD.load_state_dict(st["optD"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        hist, start, elapsed0 = st["hist"], st["done"], st["elapsed"]
        done[0] = start
        print(f"resumed from {state_path} at it {start}", flush=True)
    t0 = time.time()
    for it in range(start, args.iters):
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
                  f"{elapsed0+time.time()-t0:.0f}s  "
                  f"eta {_eta(t0, it - start, args.iters - start)}",
                  flush=True)
        if args.snapshot_every and it and it % args.snapshot_every == 0:
            save(args.out.replace(".pt", f"_it{it}.pt"))
            save_state()
        if args.minutes and time.time() - t0 > args.minutes * 60:
            done[0] = it + 1
            print(f"  time budget reached at it {it}", flush=True)
            break

    save(args.out)
    save_state()
    os.makedirs(os.path.dirname(args.history) or ".", exist_ok=True)
    with open(args.history, "w") as f:
        json.dump(hist, f)
    print(f"\ndone in {elapsed0+time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
