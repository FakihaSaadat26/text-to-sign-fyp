# -*- coding: utf-8 -*-
"""Train the gloss-conditioned motion GAN.

    python -m model.train_gan --iters 6000 --out checkpoints/gan.pt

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
from .joints import joint_set, coord_weights, arm_triplets, attach_pairs
from .losses import Anatomy
from .train import augment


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
    ap.add_argument("--test-signers", default="P5")
    ap.add_argument("--out", default="checkpoints/gan.pt")
    ap.add_argument("--history", default="outputs/train_history_gan.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snapshot-every", type=int, default=1000,
                    help="save EMA snapshots for training-dynamics plots; "
                         "only the final one is used in the comparison")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    joints = joint_set(args.joints)
    data = MotionData(test_signers=tuple(args.test_signers.split(",")),
                      joints=joints)
    print(json.dumps(data.summary(), indent=1))
    in_dim = data.n_joints * 3
    anat = Anatomy(data.mean, data.std,
                   coord_weights(joints, uniform=args.uniform),
                   arm_triplets(joints), attach_pairs(joints))

    Xtr, ytr, dtr = data.split(True)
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
            "kind": "gan",
            "joints": joints,
            "in_dim": in_dim,
            "rest_pose": data.rest_pose,
            "weighted": not args.uniform,
            "select": "final-ema",
            "gan_v2": {"accel": args.accel, "mbstd": args.mbstd, "ms": args.ms,
                       "iters": args.iters},
        }, path)

    hist, t0 = [], time.time()
    for it in range(args.iters):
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
        optG.zero_grad()
        lossG.backward()
        optG.step()

        with torch.no_grad():
            for pe, p in zip(G_ema.parameters(), G.parameters()):
                pe.mul_(args.ema).add_(p, alpha=1 - args.ema)

        wdist = (d_real.mean() - d_fake.mean()).item()
        if it % 50 == 0 or it == args.iters - 1:
            hist.append({"iter": it, "wdist": wdist, "gp": gp.item(),
                         "adv": adv.item(), "ms": ms.item()})
        if it % 250 == 0 or it == args.iters - 1:
            print(f"  it {it:>5}  W {wdist:.4f}  gp {gp.item():.4f}  "
                  f"adv {adv.item():.4f}  "
                  f"{time.time()-t0:.0f}s", flush=True)
        if args.snapshot_every and it and it % args.snapshot_every == 0:
            save(args.out.replace(".pt", f"_it{it}.pt"))

    save(args.out)
    with open(args.history, "w") as f:
        json.dump(hist, f)
    print(f"\ndone in {time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
