# -*- coding: utf-8 -*-
"""Refined joint set and per-joint loss weights for the motion generators.

Why not just use all 75 joints. The v1 CVAE was trained on the raw 75-joint
layout with an unweighted MSE. That quietly decides what the model cares about
by joint COUNT: 42 hand joints and 10 leg joints dominate the loss, while the
11 face landmarks and the 2 elbows -- the joints that carry non-manual signals
and arm configuration -- contribute almost nothing. The legs are worse than
irrelevant: the signer is framed from the waist up, so MediaPipe's leg
landmarks are hallucinated and noisy, and fitting them wastes capacity.

What this module changes:

  1. Drops the legs (25-32) and the six coarse pose-model hand proxies (17-22),
     which duplicate the 21-point hand models at lower accuracy.
  2. Keeps every face landmark the data has. Be precise about this in the
     report: WLPSL ships MediaPipe POSE only, so "face" means 11 points (nose,
     eyes, ears, mouth corners), not a 468-point mesh. They carry head
     orientation and coarse mouth movement, not eyebrows. More face detail
     would need re-extraction from video, which this dataset does not include.
  3. Zeroes the depth (z) channel of every BODY landmark in the loss. Measured
     on the training clips, body z has more frame-to-frame jitter (~1.18
     shoulder widths) than within-clip movement (~0.96): it is monocular depth
     noise, not motion. Up-weighting face and elbows without this would mostly
     teach the model to fit noise. Hand z (relative to the wrist, ~0.04) is
     well-behaved and kept.
  4. Weights the loss by GROUP SHARE rather than by joint. Each group gets a
     fixed fraction of the total loss, split evenly over its joints. With 2
     elbows against 42 hand joints this gives each elbow roughly 8x the weight
     of a finger joint, which is the point.

The weights are applied identically to both generators (CVAE and GAN), so the
comparison between them is not confounded by what each was told to care about.
"""
import numpy as np

# Indices into the 75-joint layout (body 33 + left hand 21 + right hand 21).
FACE = list(range(0, 11))
SHOULDERS = [11, 12]
ELBOWS = [13, 14]
WRISTS = [15, 16]
HIPS = [23, 24]
LHAND = list(range(33, 54))
RHAND = list(range(54, 75))

REFINED = FACE + SHOULDERS + ELBOWS + WRISTS + HIPS + LHAND + RHAND   # 61
ALL75 = list(range(75))

# Fraction of the total loss each group receives.
GROUP_SHARE = {
    "face": 0.20,
    "elbows": 0.15,
    "wrists": 0.15,
    "torso": 0.10,
    "hands": 0.40,
}
GROUPS_75 = {
    "face": FACE,
    "elbows": ELBOWS,
    "wrists": WRISTS,
    "torso": SHOULDERS + HIPS,
    "hands": LHAND + RHAND,
}


def joint_set(name):
    return {"refined": REFINED, "all": ALL75}[name]


def local_groups(joints):
    """Group name -> positions WITHIN a joint subset (for indexing model output)."""
    pos = {j: i for i, j in enumerate(joints)}
    return {g: [pos[j] for j in js if j in pos] for g, js in GROUPS_75.items()}


def joint_weights(joints, uniform=False):
    """Per-joint weight vector, mean 1.0, for the given subset."""
    w = np.ones(len(joints), dtype=np.float32)
    if uniform:
        return w
    for g, idx in local_groups(joints).items():
        if idx:
            w[idx] = GROUP_SHARE[g] / len(idx)
    return (w / w.mean()).astype(np.float32)


def coord_weights(joints, uniform=False):
    """Per-coordinate weights (J, 3) with body z zeroed.

    Each group's share is spread over its ACTIVE coordinates, so zeroing body
    depth does not quietly hand the hands (which keep z) a larger share.
    Renormalised so the mean over all coordinates is 1.0, which keeps the loss
    on the same scale as an unweighted MSE.
    """
    active = np.ones((len(joints), 3), dtype=np.float32)
    active[[j < 33 for j in joints], 2] = 0.0
    if uniform:
        return (active / active.mean()).astype(np.float32)
    w = np.zeros_like(active)
    for g, idx in local_groups(joints).items():
        if idx:
            w[idx] = active[idx] * GROUP_SHARE[g] / active[idx].sum()
    return (w / w.mean()).astype(np.float32)


def arm_triplets(joints):
    """(shoulder, elbow, wrist) local indices for the left and right arms."""
    pos = {j: i for i, j in enumerate(joints)}
    return [(pos[11], pos[13], pos[15]), (pos[12], pos[14], pos[16])]


def bone_pairs(joints):
    """(child, parent) local indices of every skeleton bone inside the subset,
    the same bones compare.bone_cv scores."""
    from pose.skeleton import PARENTS
    pos = {j: i for i, j in enumerate(joints)}
    return [(pos[j], pos[PARENTS[j]]) for j in joints
            if PARENTS[j] >= 0 and PARENTS[j] in pos]


def attach_pairs(joints):
    """(body wrist, hand-model wrist) local indices, left and right.

    The body wrist (pose model) and the hand root (hand model) come from two
    different detectors and are predicted as separate outputs, so nothing ties
    them together. Up-weighting the body wrist without tying it to the hand
    lets the hand drift off the end of the arm.
    """
    pos = {j: i for i, j in enumerate(joints)}
    return [(pos[15], pos[33]), (pos[16], pos[54])]


def expand_to_full(seq, joints, rest=None):
    """Place a subset sequence (T, J, 3) back into the 75-joint layout.

    Dropped joints are filled from `rest` (a (75, 3) mean pose) so the existing
    renderer and stitching code, which assume 75 joints, keep working. The
    dropped hand proxies are pinned to the matching wrist rather than the rest
    pose, so they move with the arm instead of floating.
    """
    T = len(seq)
    out = np.zeros((T, 75, 3), dtype=np.float32)
    if rest is not None:
        out[:] = rest[None]
    out[:, joints] = seq
    for proxy, wrist in ((17, 15), (19, 15), (21, 15),
                         (18, 16), (20, 16), (22, 16)):
        if proxy not in joints:
            out[:, proxy] = out[:, wrist]
    return out
