# -*- coding: utf-8 -*-
"""Compare GAN v7 with v6b on the corrected data, fairly.

v6b was trained on data/pose, where S53-S112 are 1.78x too tall. Scoring its
raw output against data/pose_ar would mostly measure that defect. Here v6b's
output for those signs is corrected the same way the data was: y * 9/16, then
rescaled to unit shoulder width. It is reported as "v6b_postcorr", because it
is v6b plus a fix, not v6b as trained.

Everything else is model.compare unchanged, in one run, so all models are
scored by the same classifiers.

    python -m scripts.compare_v7
"""
import csv
import sys

import numpy as np

from model import compare
from model.joints import REFINED

V6B = "checkpoints/gan_v6b.pt"
MODELS = [("v6b_postcorr", V6B),
          ("v7_s0", "checkpoints/gan_v7_s0.pt"),
          ("v7_s1", "checkpoints/gan_v7_s1.pt")]


def widescreen_glosses(path="dataset/sign_labels.csv"):
    with open(path, encoding="utf-8-sig") as f:
        return {r["gloss_id"].strip() for r in csv.DictReader(f)
                if int(r["sign_id"][1:]) > 52}


def post_correct(x, glosses, wide):
    """x: (N, T, J, 2) on the REFINED joints, shoulder-width units."""
    ls, rs = REFINED.index(11), REFINED.index(12)
    out = x.copy()
    sel = np.array([g in wide for g in glosses])
    y = out[sel]
    y[..., 1] *= 9 / 16
    width = np.median(np.linalg.norm(y[:, :, ls] - y[:, :, rs], axis=-1), axis=1)
    out[sel] = y / width[:, None, None, None]
    return out


def main():
    wide = widescreen_glosses()
    load, generate = compare.load_model, compare.generate

    def load_tagged(path):
        model, ck, joints = load(path)
        ck["_post_correct"] = path == V6B
        return model, ck, joints

    def generate_fixed(model, ck, joints, glosses, durations, seed):
        x = generate(model, ck, joints, glosses, durations, seed)
        return post_correct(x, glosses, wide) if ck["_post_correct"] else x

    compare.load_model, compare.generate = load_tagged, generate_fixed
    sys.argv = ["model.compare", "--pose-dir", "data/pose_ar",
                "--out", "outputs/compare_v7",
                "--ckpts", *[p for _, p in MODELS],
                "--names", *[n for n, _ in MODELS]]
    compare.main()


if __name__ == "__main__":
    main()
