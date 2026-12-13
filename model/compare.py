# -*- coding: utf-8 -*-
"""Compare motion generators (CVAE v1, CVAE v2, GAN) on one refined metric suite.

    python -m model.compare --ckpts checkpoints/cvae.pt checkpoints/cvae_v2.pt \
        checkpoints/gan.pt --names cvae_v1 cvae_v2 gan

Every model is scored on the SAME joints (the refined 61-joint set: face,
upper body, hands), the SAME held-out signer (P5), the SAME generation protocol
and the SAME classifiers. v1 was trained on all 75 joints; its output is sliced
to the refined set, so it is judged on what the other two model.

Generation protocol. For every real P5 clip, K samples are drawn with that
clip's gloss and duration. Durations and labels are therefore matched to the
test set exactly, and any difference comes from the motion itself.

The metric families, and why each is there:

  FIDELITY   dtw_mpjpe          DTW-aligned mean per-joint error from each
                                sample to its nearest real clip of the same
                                sign. Lower is better. Per joint group.
             dtw_best_of_k      For each real clip, the best of its K samples.
                                Measures COVERAGE: can the model produce
                                something close to every real execution?
  REALISM    fmd                Frechet distance between generated and real
                                clips in a real-trained classifier's feature
                                space (motion FID). Read it against the
                                real-train vs real-test value, which is the
                                floor imposed by the signer gap alone.
  SIGN       acc_top1/top5      Real-trained classifier on generated clips.
  IDENTITY                      Shared-signer bias inflates this (see README);
                                read it next to tstr.
             tstr_top1          Train-on-Synthetic, Test-on-Real: a classifier
                                trained ONLY on generated clips, tested on real
                                P5. The most informative single number here: it
                                is high only if the generator produces clips
                                that are both correct AND varied enough to
                                teach the sign. Compare to trtr (real->real).
  DIVERSITY  apd_ratio          Within-sign average pairwise distance of
                                samples, divided by the same for real clips.
                                1.0 matches real variation; well below 1 is
                                mode collapse (GAN) or averaging (VAE).
  MOTION     jerk_ratio,        Generated / real, per joint group. 1.0 is
             speed_ratio        ideal; both directions are failures. The v1
                                README's over-smoothing finding lives here.
  ELBOW      elbow_angle_w1     Wasserstein-1 between generated and real elbow
                                angle distributions, in degrees.
             elbow_vel_w1       Same for elbow angular velocity (deg/frame).
             elbow_rom_ratio    Per-clip elbow range of motion, gen / real.
  FACE       face_speed_ratio   Head/face motion energy, gen / real. Head
                                movement carries non-manual information.
  ANATOMY    bone_cv            Bone-length coefficient of variation over a
                                clip. Real data has tracking noise, so match
                                to real is the target, not zero.
             wrist_attach       Mean distance from body wrist to hand-model
                                wrist. Two detectors, so real data is not zero
                                either; well above real means hands float off
                                the end of the arm (the v2 regression this
                                metric was added to catch).

Image plane only. All metrics, including the classifiers' inputs, use x and y
and discard depth. Body-landmark depth in this data is monocular noise (frame
jitter exceeds within-clip motion; see model/joints.py), the v2 models are
trained to ignore it, and scoring it would reward whichever model best
reproduces noise. Hand depth is small (~0.04) and is dropped for uniformity.

Uncertainty. Classifier metrics are averaged over three classifier seeds and
reported with their spread. DTW metrics carry a 95% bootstrap CI over test
clips. Each generator was trained with ONE seed, so differences smaller than
the CI should not be read as a ranking.
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
from numba import njit
from scipy import linalg

from pose.skeleton import PARENTS
from .data import MotionData, SEQ_LEN
from .cvae import MotionCVAE
from .gan import MotionGenerator as GANGenerator
from .joints import REFINED, local_groups, arm_triplets, attach_pairs

GROUP_ORDER = ["face", "elbows", "wrists", "hands", "torso", "all"]


# ----------------------------------------------------------------- loading

def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    joints = ck.get("joints", list(range(75)))
    in_dim = ck.get("in_dim", 225)
    kind = ck.get("kind", "cvae")
    if kind == "gan":
        m = GANGenerator(len(ck["glosses"]), ck["latent"], ck["seq_len"], in_dim)
    else:
        m = MotionCVAE(len(ck["glosses"]), ck["latent"], ck["seq_len"], in_dim)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck, joints


def generate(model, ck, joints, glosses, durations, seed):
    """Sample one clip per (gloss, duration), returned on the REFINED joints
    in physical (shoulder-width) units."""
    torch.manual_seed(seed)
    g = np.array([ck["glosses"].index(x) for x in glosses])
    d = ((np.asarray(durations) - ck["dur_mean"]) / ck["dur_std"]).astype(np.float32)
    out = []
    for i in range(0, len(g), 256):
        s = model.sample(g[i:i + 256], d[i:i + 256]).numpy()
        out.append(s)
    x = np.concatenate(out).reshape(len(g), ck["seq_len"], len(joints), 3)
    x = x * ck["std"] + ck["mean"]
    pos = {j: k for k, j in enumerate(joints)}
    return x[:, :, [pos[j] for j in REFINED], :2].astype(np.float32)


# ------------------------------------------------------------------- DTW

@njit(cache=True)
def _dtw_batch(cost):
    P, n, m = cost.shape
    out = np.empty(P)
    D = np.empty((n + 1, m + 1))
    for p in range(P):
        D[:, :] = np.inf
        D[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                a = D[i - 1, j]
                b = D[i, j - 1]
                c = D[i - 1, j - 1]
                best = a if a < b else b
                best = best if best < c else c
                D[i, j] = cost[p, i - 1, j - 1] + best
        out[p] = D[n, m] / (n + m)
    return out


def dtw_group(A, B, idx):
    """DTW between A[p] and B[p] (each (T, J, 3)), frame cost = mean per-joint
    distance over the joints in idx."""
    out = []
    for i in range(0, len(A), 256):          # chunked: the full cost tensor is GBs
        a, b = A[i:i + 256][:, :, idx], B[i:i + 256][:, :, idx]
        cost = np.linalg.norm(a[:, :, None] - b[:, None, :], axis=-1).mean(-1)
        out.append(_dtw_batch(cost.astype(np.float64)))
    return np.concatenate(out)


def bootstrap_ci(v, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(v)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ------------------------------------------------------------ classifier

class Clf(torch.nn.Module):
    def __init__(self, D, n_cls):
        super().__init__()
        self.feat = torch.nn.Sequential(
            torch.nn.Conv1d(D, 128, 5, stride=2, padding=2), torch.nn.GELU(),
            torch.nn.Conv1d(128, 128, 5, stride=2, padding=2), torch.nn.GELU(),
            torch.nn.AdaptiveAvgPool1d(1), torch.nn.Flatten())
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.3),
                                        torch.nn.Linear(128, n_cls))

    def forward(self, x):
        return self.head(self.feat(x))


def train_clf(X, y, n_cls, seed, epochs=60):
    """Same classifier and recipe as model/evaluate.py, with a feature hook."""
    torch.manual_seed(seed)
    net = Clf(X.shape[2], n_cls)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X).transpose(1, 2)
    yt = torch.from_numpy(y)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(len(Xt))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            loss = torch.nn.functional.cross_entropy(net(Xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


@torch.no_grad()
def clf_eval(net, X, y):
    Xt = torch.from_numpy(X).transpose(1, 2)
    logits = net(Xt)
    top5 = logits.topk(5, dim=1).indices.numpy()
    top1 = float((top5[:, 0] == y).mean())
    top5 = float((top5 == y[:, None]).any(1).mean())
    return top1, top5, net.feat(Xt).numpy()


def frechet(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    try:
        covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    except TypeError:                    # scipy >= 1.18 dropped `disp`
        covmean = linalg.sqrtm(s1 @ s2)
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


# -------------------------------------------------------- motion metrics

def group_speed(X, idx):
    return float(np.linalg.norm(np.diff(X[:, :, idx], axis=1), axis=-1).mean())


def group_jerk(X, idx):
    return float(np.linalg.norm(np.diff(X[:, :, idx], n=3, axis=1), axis=-1).mean())


def elbow_angles(X, trip):
    out = []
    for s, e, w in trip:
        u = X[:, :, s] - X[:, :, e]
        v = X[:, :, w] - X[:, :, e]
        cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1)
                                 * np.linalg.norm(v, axis=-1) + 1e-9)
        out.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.stack(out, -1)                                  # (N, T, 2)


def wasserstein1(a, b):
    from scipy.stats import wasserstein_distance
    return float(wasserstein_distance(a.ravel(), b.ravel()))


def bone_cv(X):
    pos = {j: k for k, j in enumerate(REFINED)}
    pairs = [(pos[j], pos[PARENTS[j]]) for j in REFINED
             if PARENTS[j] >= 0 and PARENTS[j] in pos]
    cvs = []
    for c, p in pairs:
        L = np.linalg.norm(X[:, :, c] - X[:, :, p], axis=-1)   # (N, T)
        cvs.append((L.std(1) / (L.mean(1) + 1e-9)).mean())
    return float(np.mean(cvs))


def wrist_attach(X):
    return float(np.mean([np.linalg.norm(X[:, :, w] - X[:, :, h], axis=-1).mean()
                          for w, h in attach_pairs(REFINED)]))


def apd_within(X, y, idx, max_per=10, seed=0):
    """Mean within-gloss pairwise distance (mean per-joint, frame-aligned)."""
    rng = np.random.default_rng(seed)
    vals = []
    for g in np.unique(y):
        S = X[y == g][:, :, idx]
        if len(S) < 2:
            continue
        if len(S) > max_per:
            S = S[rng.choice(len(S), max_per, replace=False)]
        d = np.linalg.norm(S[:, None] - S[None, :], axis=-1).mean((2, 3))
        iu = np.triu_indices(len(S), 1)
        vals.append(d[iu].mean())
    return float(np.mean(vals))


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=5, help="samples per test clip")
    ap.add_argument("--tstr-per-gloss", type=int, default=20)
    ap.add_argument("--clf-seeds", type=int, default=3)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--pose-dir", default="data/pose_ar",
                    help="real data to score against; use the folder the "
                         "checkpoints were trained on")
    args = ap.parse_args()
    assert len(args.ckpts) == len(args.names)

    data = MotionData(pose_dir=args.pose_dir, test_signers=("P5",),
                      joints=REFINED)
    groups = local_groups(REFINED)
    groups["all"] = list(range(len(REFINED)))
    trip = arm_triplets(REFINED)
    gl = data.glosses
    n_cls = len(gl)

    Rtr, ytr = data.X[data.train_mask][..., :2], data.y[data.train_mask]
    Rte, yte = data.X[data.test_mask][..., :2], data.y[data.test_mask]
    dte, dtr = data.dur[data.test_mask], data.dur[data.train_mask]
    mu, sd = data.mean[..., :2], data.std[..., :2]

    def flat(X):
        return ((X - mu) / sd).reshape(len(X), SEQ_LEN, -1).astype(np.float32)

    # Real-data classifiers, shared by every model.
    clfs = [train_clf(flat(Rtr), ytr, n_cls, seed=s)
            for s in range(args.clf_seeds)]
    real_ref = {"acc": [], "acc5": [], "fmd": []}
    for c in clfs:
        a1, a5, f_te = clf_eval(c, flat(Rte), yte)
        _, _, f_tr = clf_eval(c, flat(Rtr), ytr)
        real_ref["acc"].append(a1); real_ref["acc5"].append(a5)
        real_ref["fmd"].append(frechet(f_tr, f_te))

    # Reference statistics of real held-out motion.
    ang_real = elbow_angles(Rte, trip)
    real_stats = {
        "speed": {g: group_speed(Rte, i) for g, i in groups.items()},
        "jerk": {g: group_jerk(Rte, i) for g, i in groups.items()},
        "apd": {g: apd_within(Rtr, ytr, i) for g, i in groups.items()},
        "rom": float((ang_real.max(1) - ang_real.min(1)).mean()),
        "bone_cv": bone_cv(Rte),
        "wrist_attach": wrist_attach(Rte),
    }

    rows, group_rows = {}, []
    for name, path in zip(args.names, args.ckpts):
        print(f"\n=== {name}  ({path})")
        model, ck, joints = load_model(path)
        assert ck["glosses"] == gl, "gloss inventory mismatch"

        # paired generation: K samples per real test clip
        rep_g = np.repeat([gl[i] for i in yte], args.k)
        rep_d = np.repeat(dte, args.k)
        G = generate(model, ck, joints, rep_g, rep_d, seed=0)
        Gy = np.repeat(yte, args.k)
        owner = np.repeat(np.arange(len(yte)), args.k)

        # --- fidelity: DTW per group ---
        r = {}
        for gname, idx in groups.items():
            # each sample vs every real P5 clip of its gloss -> nearest
            pairs_a, pairs_b, pair_s = [], [], []
            for s in range(len(G)):
                for t in np.where(yte == Gy[s])[0]:
                    pairs_a.append(s); pairs_b.append(t); pair_s.append(s)
            dist = dtw_group(G[pairs_a], Rte[pairs_b], idx)
            pair_s = np.asarray(pair_s)
            nearest = np.array([dist[pair_s == s].min() for s in range(len(G))])
            # best of K: each real clip vs its own K samples
            own = np.array([dist[(pair_s == s) & (np.asarray(pairs_b) == owner[s])][0]
                            for s in range(len(G))])
            best_k = own.reshape(len(yte), args.k).min(1)
            lo, hi = bootstrap_ci(nearest)
            group_rows.append({
                "model": name, "group": gname,
                "dtw_mpjpe": round(float(nearest.mean()), 4),
                "dtw_ci_lo": round(lo, 4), "dtw_ci_hi": round(hi, 4),
                "dtw_best_of_k": round(float(best_k.mean()), 4),
                "speed_ratio": round(group_speed(G, idx) / real_stats["speed"][gname], 3),
                "jerk_ratio": round(group_jerk(G, idx) / real_stats["jerk"][gname], 3),
            })
            if gname == "all":
                r["dtw_mpjpe"] = float(nearest.mean())
                r["dtw_ci"] = f"[{lo:.3f}, {hi:.3f}]"
                r["dtw_best_of_k"] = float(best_k.mean())
            print(f"  dtw {gname:<7} {nearest.mean():.4f}  best-of-{args.k} "
                  f"{best_k.mean():.4f}", flush=True)

        # --- recognisability and realism ---
        a1s, a5s, fmds = [], [], []
        for c in clfs:
            a1, a5, fg = clf_eval(c, flat(G), Gy)
            _, _, fr = clf_eval(c, flat(Rte), yte)
            a1s.append(a1); a5s.append(a5); fmds.append(frechet(fg, fr))
        r["acc_top1"], r["acc_top1_sd"] = float(np.mean(a1s)), float(np.std(a1s))
        r["acc_top5"] = float(np.mean(a5s))
        r["fmd"], r["fmd_sd"] = float(np.mean(fmds)), float(np.std(fmds))

        # --- TSTR: train only on generated clips, test on real P5 ---
        rng = np.random.default_rng(1)
        tg, td = [], []
        for gi, g in enumerate(gl):
            pool = dtr[ytr == gi]
            tg += [g] * args.tstr_per_gloss
            td += list(rng.choice(pool, args.tstr_per_gloss))
        S = generate(model, ck, joints, tg, td, seed=1)
        Sy = np.repeat(np.arange(n_cls), args.tstr_per_gloss)
        tstr = [clf_eval(train_clf(flat(S), Sy, n_cls, seed=s), flat(Rte), yte)[:2]
                for s in range(args.clf_seeds)]
        r["tstr_top1"] = float(np.mean([t[0] for t in tstr]))
        r["tstr_top1_sd"] = float(np.std([t[0] for t in tstr]))
        r["tstr_top5"] = float(np.mean([t[1] for t in tstr]))

        # --- diversity (on the TSTR set: 20 per gloss, matched durations) ---
        r["apd_ratio"] = apd_within(S, Sy, groups["all"]) / real_stats["apd"]["all"]
        for gname in ("face", "elbows", "hands"):
            r[f"apd_ratio_{gname}"] = (apd_within(S, Sy, groups[gname])
                                       / real_stats["apd"][gname])

        # --- motion, elbow, face, anatomy ---
        r["jerk_ratio"] = group_jerk(G, groups["all"]) / real_stats["jerk"]["all"]
        r["speed_ratio"] = group_speed(G, groups["all"]) / real_stats["speed"]["all"]
        ang = elbow_angles(G, trip)
        r["elbow_angle_w1"] = wasserstein1(ang, ang_real)
        r["elbow_vel_w1"] = wasserstein1(np.diff(ang, axis=1),
                                         np.diff(ang_real, axis=1))
        r["elbow_rom_ratio"] = float((ang.max(1) - ang.min(1)).mean()) / real_stats["rom"]
        r["face_speed_ratio"] = group_speed(G, groups["face"]) / real_stats["speed"]["face"]
        r["bone_cv"] = bone_cv(G)
        r["wrist_attach"] = wrist_attach(G)
        rows[name] = r
        for k, v in r.items():
            print(f"  {k:<20} {v if isinstance(v, str) else round(v, 4)}")

    # ------------------------------------------------------------- write
    ref = {
        "acc_top1": float(np.mean(real_ref["acc"])),
        "acc_top5": float(np.mean(real_ref["acc5"])),
        "fmd": float(np.mean(real_ref["fmd"])),
        "tstr_top1": float(np.mean(real_ref["acc"])),     # TRTR
        "tstr_top5": float(np.mean(real_ref["acc5"])),
        "jerk_ratio": 1.0, "speed_ratio": 1.0, "apd_ratio": 1.0,
        "apd_ratio_face": 1.0, "apd_ratio_elbows": 1.0, "apd_ratio_hands": 1.0,
        "elbow_angle_w1": 0.0, "elbow_vel_w1": 0.0, "elbow_rom_ratio": 1.0,
        "face_speed_ratio": 1.0, "bone_cv": real_stats["bone_cv"],
        "wrist_attach": real_stats["wrist_attach"],
    }
    # direction: "low", "high", "one" (closest to 1), "ref" (closest to real)
    spec = [
        ("dtw_mpjpe", "low", "fidelity"), ("dtw_best_of_k", "low", "coverage"),
        ("fmd", "low", "realism"),
        ("acc_top1", "high", "recognisability"), ("acc_top5", "high", "recognisability"),
        ("tstr_top1", "high", "usefulness"), ("tstr_top5", "high", "usefulness"),
        ("apd_ratio", "one", "diversity"), ("apd_ratio_face", "one", "diversity"),
        ("apd_ratio_elbows", "one", "diversity"), ("apd_ratio_hands", "one", "diversity"),
        ("jerk_ratio", "one", "motion"), ("speed_ratio", "one", "motion"),
        ("elbow_angle_w1", "low", "elbow"), ("elbow_vel_w1", "low", "elbow"),
        ("elbow_rom_ratio", "one", "elbow"), ("face_speed_ratio", "one", "face"),
        ("bone_cv", "ref", "anatomy"), ("wrist_attach", "ref", "anatomy"),
    ]
    os.makedirs(args.out, exist_ok=True)
    table = []
    for key, direction, family in spec:
        vals = {n: rows[n][key] for n in args.names}
        if direction == "low":
            score = {n: v for n, v in vals.items()}
        elif direction == "high":
            score = {n: -v for n, v in vals.items()}
        elif direction == "one":
            score = {n: abs(np.log(max(v, 1e-9))) for n, v in vals.items()}
        else:
            score = {n: abs(v - ref[key]) for n, v in vals.items()}
        best = min(score, key=score.get)
        row = {"family": family, "metric": key, "better": direction,
               **{n: round(v, 4) for n, v in vals.items()},
               "real_reference": round(ref[key], 4) if key in ref else "",
               "best": best}
        table.append(row)

    with open(os.path.join(args.out, "model_comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)
    with open(os.path.join(args.out, "model_comparison_by_group.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()))
        w.writeheader(); w.writerows(group_rows)
    with open(os.path.join(args.out, "model_comparison.json"), "w") as f:
        json.dump({"models": rows, "real_reference": ref,
                   "real_stats": real_stats,
                   "spread": {"real_acc_sd": float(np.std(real_ref["acc"]))},
                   "protocol": {"k": args.k, "tstr_per_gloss": args.tstr_per_gloss,
                                "clf_seeds": args.clf_seeds,
                                "joints": "refined-61", "test_signer": "P5"}},
                  f, indent=1)

    print("\n=== SUMMARY ===")
    hdr = f"{'metric':<18}{'better':<7}" + "".join(f"{n:>11}" for n in args.names) + f"{'real':>11}  best"
    print(hdr)
    for r in table:
        print(f"{r['metric']:<18}{r['better']:<7}"
              + "".join(f"{r[n]:>11}" for n in args.names)
              + f"{str(r['real_reference']):>11}  {r['best']}")
    print(f"\nwrote {args.out}/model_comparison.csv, model_comparison_by_group.csv")


if __name__ == "__main__":
    main()
