# -*- coding: utf-8 -*-
"""Figures for the GAN chapter (v7 against v6b).

    python -m scripts.plot_gan_results [--results outputs/compare_v7]

Reads the training histories and <results>/model_comparison*.csv written by
model.compare, and writes four PNGs to outputs/figures/:

  gan_training.png      Critic Wasserstein estimate and gradient penalty over
                        generator steps, one line per GAN version.
  comparison_key.png    The headline metrics, one panel per metric, real-data
                        reference drawn as a dashed line.
  comparison_ratios.png Generated/real ratios (diversity, motion, face, elbow
                        range). 1.0 is ideal; both directions are failures.
  dtw_by_group.png      DTW error per joint group (face, elbows, wrists,
                        hands, torso), with 95% bootstrap CIs.
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join("outputs", "figures")
COLORS = {"cvae_v1": "#4C72B0", "cvae_v2": "#55A868",
          "gan": "#C44E52", "v5": "#C44E52",
          "v6_b1": "#DD8452", "v6b_b3": "#4C72B0",
          "v6b_postcorr": "#8C8C8C", "v7_s0": "#4C72B0", "v7_s1": "#55A868"}


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_training():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, path in (("v7_s0", "outputs/train_history_gan_v7_s0.json"),
                       ("v7_s1", "outputs/train_history_gan_v7_s1.json")):
        if not os.path.exists(path):
            continue
        h = json.load(open(path))
        it = [r["iter"] for r in h]
        for a, key in zip(ax, ("wdist", "gp")):
            v = np.array([r[key] for r in h])
            k = 5   # light moving average; raw WGAN estimates are noisy
            sm = np.convolve(v, np.ones(k) / k, mode="valid")
            a.plot(it[k - 1:], sm, color=COLORS[name], label=name)
    ax[0].set_title("Critic Wasserstein estimate (lower = closer to real)")
    ax[1].set_title("Gradient penalty (log scale)")
    ax[1].set_yscale("log")
    for a in ax:
        a.set_xlabel("generator step"); a.grid(alpha=0.3); a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gan_training.png"), dpi=150)
    plt.close(fig)


def plot_key(rows, models):
    key = [("dtw_mpjpe", "DTW error (low)"), ("fmd", "Motion FID (low)"),
           ("acc_top1", "Classifier acc on generated (high)"),
           ("tstr_top1", "TSTR acc (high)"),
           ("elbow_angle_w1", "Elbow angle W1, deg (low)"),
           ("wrist_attach", "Wrist-hand gap (= real)")]
    by = {r["metric"]: r for r in rows}
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5))
    for a, (m, title) in zip(axs.flat, key):
        v = [float(by[m][n]) for n in models]
        a.bar(models, v, color=[COLORS.get(n, "gray") for n in models])
        ref = by[m]["real_reference"]
        if ref not in ("", "0.0"):
            a.axhline(float(ref), ls="--", color="k", lw=1, label="real")
            a.legend(fontsize=8)
        a.set_title(title, fontsize=10)
        for i, x in enumerate(v):
            a.text(i, x, f"{x:.3g}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "comparison_key.png"), dpi=150)
    plt.close(fig)


def plot_ratios(rows, models):
    ms = ["apd_ratio", "apd_ratio_face", "apd_ratio_elbows", "apd_ratio_hands",
          "jerk_ratio", "speed_ratio", "face_speed_ratio", "elbow_rom_ratio"]
    by = {r["metric"]: r for r in rows}
    x = np.arange(len(ms)); w = 0.8 / len(models)
    fig, a = plt.subplots(figsize=(12, 4))
    for i, n in enumerate(models):
        a.bar(x + i * w - 0.4 + w / 2, [float(by[m][n]) for m in ms], w,
              label=n, color=COLORS.get(n, "gray"))
    a.axhline(1.0, ls="--", color="k", lw=1, label="real = 1.0")
    a.set_xticks(x); a.set_xticklabels(ms, rotation=20, fontsize=9)
    a.set_title("Generated / real ratios (1.0 is ideal)")
    a.legend(ncol=5, fontsize=8); a.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "comparison_ratios.png"), dpi=150)
    plt.close(fig)


def plot_groups(models, results):
    rows = read_csv(os.path.join(results, "model_comparison_by_group.csv"))
    groups = ["face", "elbows", "wrists", "hands", "torso", "all"]
    x = np.arange(len(groups)); w = 0.8 / len(models)
    fig, a = plt.subplots(figsize=(11, 4))
    for i, n in enumerate(models):
        r = {q["group"]: q for q in rows if q["model"] == n}
        v = np.array([float(r[g]["dtw_mpjpe"]) for g in groups])
        lo = v - np.array([float(r[g]["dtw_ci_lo"]) for g in groups])
        hi = np.array([float(r[g]["dtw_ci_hi"]) for g in groups]) - v
        a.bar(x + i * w - 0.4 + w / 2, v, w, yerr=[lo, hi], capsize=2,
              label=n, color=COLORS.get(n, "gray"))
    a.set_xticks(x); a.set_xticklabels(groups)
    a.set_ylabel("DTW error (shoulder widths)")
    a.set_title("Fidelity per joint group, held-out signer P5 (lower is better)")
    a.legend(ncol=4, fontsize=8); a.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "dtw_by_group.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/compare_v7",
                    help="folder holding model.compare's output")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    plot_training()
    rows = read_csv(os.path.join(args.results, "model_comparison.csv"))
    models = [c for c in rows[0] if c not in
              ("family", "metric", "better", "real_reference", "best")]
    plot_key(rows, models)
    plot_ratios(rows, models)
    plot_groups(models, args.results)
    print(f"wrote figures to {OUT}/")


if __name__ == "__main__":
    main()
