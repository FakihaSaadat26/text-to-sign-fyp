# -*- coding: utf-8 -*-
"""Motion quality metrics for stage 3.

The central difficulty: there is no ground-truth continuous PSL to compare
against, because the dataset contains only isolated signs. So these metrics are
all either intrinsic (does the motion obey the constraints a real body obeys)
or relative (how does the transition compare with motion inside a real sign).

  bone_length_cv       Do limbs keep their length? Near zero for real motion.
                       The single clearest discriminator between coordinate
                       blending and bone-space interpolation.
  jerk                 Smoothness. Compare against real clips: BOTH much
                       higher and much lower than real are failures.
  transition_jerk_ratio  Jerk inside transition frames divided by jerk inside
                       sign frames. 1.0 means transitions are as smooth as
                       real signing. Above 1 means they stand out as jerky;
                       well below 1 means they are unnaturally sluggish.
  peak_velocity        Does the assembled motion still reach realistic speeds,
                       or has smoothing flattened it?
  hand_travel          Total path length of both wrists. Detects the
                       over-smoothing failure where hands stop reaching.
"""
import numpy as np

from pose.skeleton import bone_length_cv, L_WRIST, R_WRIST  # noqa: F401


def jerk(seq):
    seq = np.asarray(seq, dtype=np.float64)
    if len(seq) < 4:
        return 0.0
    j = np.diff(seq, n=3, axis=0)
    return float(np.linalg.norm(j, axis=-1).mean())


def velocity(seq):
    v = np.diff(np.asarray(seq, dtype=np.float64), axis=0)
    return np.linalg.norm(v, axis=-1)


def peak_velocity(seq):
    v = velocity(seq)
    return float(np.percentile(v, 99)) if v.size else 0.0


def hand_travel(seq):
    seq = np.asarray(seq, dtype=np.float64)
    d = 0.0
    for w in (L_WRIST, R_WRIST):
        d += float(np.linalg.norm(np.diff(seq[:, w, :], axis=0), axis=1).sum())
    return d


def transition_jerk_ratio(seq, spans):
    """spans: list of (start, end) frame indices that are transition frames."""
    seq = np.asarray(seq, dtype=np.float64)
    mask = np.zeros(len(seq), dtype=bool)
    for a, b in spans:
        mask[a:b] = True
    if mask.sum() < 4 or (~mask).sum() < 4:
        return float("nan")
    return jerk(seq[mask]) / max(jerk(seq[~mask]), 1e-9)


def transition_bone_cv(seq, spans):
    """Bone-length CV measured ONLY on transition frames.

    Measured over a whole sentence the effect is diluted: transitions are a few
    frames out of a hundred and the signs themselves carry tracking noise. The
    limb stretching introduced by coordinate blending only shows up when the
    transition frames are isolated, which is what this does.
    """
    seq = np.asarray(seq, dtype=np.float64)
    vals = []
    for a, b in spans:
        seg = seq[max(0, a - 1):min(len(seq), b + 1)]
        if len(seg) >= 3:
            vals.append(bone_length_cv(seg))
    return float(np.mean(vals)) if vals else float("nan")


def summarise(seq, spans=None, fps=25.0):
    return {
        "frames": int(len(seq)),
        "duration_s": round(len(seq) / fps, 2),
        "bone_length_cv": round(bone_length_cv(seq), 5),
        "jerk": round(jerk(seq), 5),
        "peak_velocity": round(peak_velocity(seq), 5),
        "hand_travel": round(hand_travel(seq), 3),
        "transition_jerk_ratio": (
            round(transition_jerk_ratio(seq, spans), 3) if spans else None),
        "transition_bone_cv": (
            round(transition_bone_cv(seq, spans), 5) if spans else None),
    }
