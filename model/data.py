# -*- coding: utf-8 -*-
"""Dataset for gloss-conditioned motion generation.

Split protocol: SIGNER-INDEPENDENT. All clips from held-out signers go to the
test set, and the model never sees them during training. This is the honest
protocol for this data and matches how sign-language recognition work is
evaluated. A random split would put clips of the same sign by the same person
in both halves, and the resulting numbers would be meaningless.

Extended vocabulary (S53-S112). These 60 signs have one "signer", P99, with
five takes each: V1-V4 are AI-generated, V5 is a real dictionary recording.
Pass provenance="dataset/ai_takes_provenance.csv" and the split comes from
its `split` column, so every new sign trains on its AI takes and is tested on
its one real take. `source` records which subset each clip belongs to
("wlpsl" or "ai"), so metrics can be reported separately: a model can look
good on AI-generated motion and still fail on a real recording.

Hand visibility in the extended clips. In both the AI takes and the real V5
recordings the hands are detected in only ~25% of frames (median): at rest
they sit below the camera frame and the hand model sees them only while
signing; the non-dominant hand is often never seen at all. Two consequences:

  * The WLPSL rule (both hands present in >= 60% of frames) rejects every
    extended clip, so those clips use their own rule: the better-tracked
    hand must be present in >= 5% of frames (max_missing_ext=0.95).
    At 0.90 all four AI takes of NOW (S92, ~5% visible) are lost and the
    gloss disappears; at 0.95 every extended clip is kept, and NOW is
    flagged as the lowest-quality sign in EVALUATION.md.
  * The converter's interpolation freezes an undetected hand at its nearest
    detected pose while the arm keeps moving, so the hand floats off the
    arm. With anchor_hands=True every undetected hand frame keeps its
    interpolated SHAPE but is translated (x, y) so its root sits on the
    body-model wrist, which is tracked in every frame. This is applied to
    all clips, WLPSL included; it only touches frames with no hand
    detection.

Sequences are resampled to a fixed length so a fixed-size model can be used.
Duration is kept separately as a conditioning variable, so the generator can be
asked for the same sign at a different speed.
"""
import json
import os
from typing import List

import numpy as np

N_JOINTS = 75
SEQ_LEN = 48


def resample(seq: np.ndarray, n: int = SEQ_LEN) -> np.ndarray:
    idx = np.linspace(0, len(seq) - 1, n)
    lo, hi = np.floor(idx).astype(int), np.ceil(idx).astype(int)
    w = (idx - lo)[:, None, None]
    return seq[lo] * (1 - w) + seq[hi] * w


# (hand root index, body-model wrist index) in the 75-joint layout
_HAND_ROOTS = ((33, 15), (54, 16))


def _anchor_hands(seq, pose_file):
    """Move undetected hand frames onto the body wrist (x, y only).

    Hand depth is relative to the hand root and body depth is noise, so z is
    left alone. Needs the converter's .conf.npy (1 = hand detected).
    """
    conf_file = pose_file.replace(".npy", ".conf.npy")
    if not os.path.exists(conf_file):
        return seq
    conf = np.load(conf_file)
    out = seq.copy()
    for root, wrist in _HAND_ROOTS:
        miss = conf[:, root] < 0.5
        if miss.any():
            shift = out[miss, wrist, :2] - out[miss, root, :2]
            out[miss, root:root + 21, :2] += shift[:, None, :]
    return out


class MotionData:
    def __init__(self, pose_dir="data/pose", labels="dataset/sign_labels.csv",
                 test_signers=("P5",), max_missing=0.40, seq_len=SEQ_LEN,
                 joints=None, provenance=None, max_missing_ext=0.95,
                 anchor_hands=True):
        import csv
        self.seq_len = seq_len
        # joints: subset of the 75-joint layout to model (see model/joints.py).
        # None keeps all 75, which is what the v1 checkpoint was trained on.
        self.joints = list(range(N_JOINTS)) if joints is None else list(joints)
        self.n_joints = len(self.joints)
        man = json.load(open(os.path.join(pose_dir, "manifest.json")))["sequences"]

        label_of = {}
        for path in ([labels] if isinstance(labels, str) else labels):
            with open(path, encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    if r["gloss_id"].strip():
                        label_of[r["sign_id"]] = r["gloss_id"].strip()

        # Clip-level split and source for the extended vocabulary.
        test_clips, source_of = set(), {}
        if provenance:
            with open(provenance, encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    source_of[r["folder"]] = r["source"]
                    if r["split"] == "test":
                        test_clips.add(r["folder"])

        def is_test(n, m):
            return m["person"] in test_signers or n in test_clips

        # Only glosses with at least one usable clip in the TRAIN signers can be
        # modelled; otherwise the class exists with no training evidence.
        def keep(n, m):
            lh, rh = m["left_hand_missing_frac"], m["right_hand_missing_frac"]
            if n in source_of:                       # extended vocabulary
                return min(lh, rh) <= max_missing_ext
            return max(lh, rh) <= max_missing

        usable = [(n, m) for n, m in man.items()
                  if m["sign_id"] in label_of and keep(n, m)]
        train_glosses = {label_of[m["sign_id"]] for n, m in usable
                         if not is_test(n, m)}
        self.glosses: List[str] = sorted(train_glosses)
        self.gloss_ix = {g: i for i, g in enumerate(self.glosses)}

        X, y, dur, who, names, src = [], [], [], [], [], []
        for n, m in usable:
            g = label_of[m["sign_id"]]
            if g not in self.gloss_ix:
                continue
            seq = np.load(m["pose_file"])
            if anchor_hands:
                seq = _anchor_hands(seq, m["pose_file"])
            X.append(resample(seq, seq_len))
            y.append(self.gloss_ix[g])
            dur.append(len(seq) / 25.0)
            who.append(m["person"])
            names.append(n)
            src.append("ai" if n in source_of else "wlpsl")

        X = np.stack(X).astype(np.float32)               # (N, T, 75, 3)
        self.X = X[:, :, self.joints]                     # (N, T, J, 3)
        self.y = np.asarray(y, dtype=np.int64)
        self.dur = np.asarray(dur, dtype=np.float32)
        self.who = np.asarray(who)
        self.names = np.asarray(names)
        # "wlpsl": original recorded clips. "ai": extended-vocabulary clips
        # (AI-generated train takes AND their real test take).
        self.source = np.asarray(src)
        self.ai_generated = np.asarray(
            [source_of.get(n) == "ai_generated" for n in names])

        self.test_mask = np.asarray(
            [is_test(n, {"person": w}) for n, w in zip(names, who)])
        self.train_mask = ~self.test_mask

        # Standardise using TRAIN statistics only. Computing them over the whole
        # set would leak test information into the model's input scaling.
        # Mean full-body pose, used to fill dropped joints when rendering.
        self.rest_pose = X[self.train_mask].mean(axis=(0, 1))
        tr = self.X[self.train_mask]
        self.mean = tr.mean(axis=(0, 1), keepdims=True)
        self.std = tr.std(axis=(0, 1), keepdims=True) + 1e-6
        self.dur_mean = float(self.dur[self.train_mask].mean())
        self.dur_std = float(self.dur[self.train_mask].std() + 1e-6)

    def norm(self, x):
        return (x - self.mean) / self.std

    def denorm(self, x):
        return x * self.std + self.mean

    def split(self, train=True):
        m = self.train_mask if train else self.test_mask
        return self.norm(self.X[m]), self.y[m], self.dur[m]

    def summary(self):
        return {
            "sequences": int(len(self.X)),
            "glosses": len(self.glosses),
            "train": int(self.train_mask.sum()),
            "test": int(self.test_mask.sum()),
            "train_signers": sorted(set(self.who[self.train_mask].tolist())),
            "test_signers": sorted(set(self.who[self.test_mask].tolist())),
            "by_source": {s: {"train": int((self.train_mask & (self.source == s)).sum()),
                              "test": int((self.test_mask & (self.source == s)).sum())}
                          for s in sorted(set(self.source.tolist()))},
            "clips_per_gloss_train": round(
                float(self.train_mask.sum()) / len(self.glosses), 1),
        }
