# -*- coding: utf-8 -*-
"""Skeleton hierarchy and bone-space representation.

The problem this solves. Interpolating between two poses by blending joint
COORDINATES is wrong: the forearm is a rigid segment of fixed length, and the
average of two positions of the wrist is not at the correct distance from the
elbow. Blend halfway between a raised arm and a lowered arm and the forearm
visibly shortens, then springs back. Over a whole sentence this reads as
rubbery, boneless motion.

The fix is to interpolate in BONE SPACE: represent each joint by the unit
direction from its parent plus a fixed bone length, spherically interpolate the
directions, and rebuild positions by forward kinematics. Bone lengths are then
preserved exactly by construction, and the intermediate poses are anatomically
possible.

Bone-length coefficient of variation across a clip is the metric that shows
this working: near zero for bone-space interpolation, visibly non-zero for
coordinate blending. It is a clean, defensible figure for the report.
"""
import numpy as np

N_BODY, N_HAND, N_JOINTS = 33, 21, 75
LH0, RH0 = N_BODY, N_BODY + N_HAND
L_WRIST, R_WRIST = 15, 16

# MediaPipe hand topology: wrist at 0, five chains of four.
_HAND_PARENT = {0: -1}
for _base in (1, 5, 9, 13, 17):
    _HAND_PARENT[_base] = 0
    for _k in range(1, 4):
        _HAND_PARENT[_base + _k] = _base + _k - 1


def build_parents():
    """Parent index per joint; -1 marks a root anchored at the origin.

    The pose is already centred on the mid-shoulder point, so the left shoulder
    serves as the root and everything hangs off it.
    """
    p = np.full(N_JOINTS, -1, dtype=np.int64)
    body = {
        11: -1,            # left shoulder: root
        12: 11, 13: 11, 14: 12, 15: 13, 16: 14,
        23: 11, 24: 12, 0: 11,
        17: 15, 19: 15, 21: 15,
        18: 16, 20: 16, 22: 16,
        25: 23, 26: 24, 27: 25, 28: 26,
        29: 27, 30: 28, 31: 29, 32: 30,
    }
    for j in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        body[j] = 0
    for j, par in body.items():
        p[j] = par
    for j, par in _HAND_PARENT.items():
        p[LH0 + j] = L_WRIST if par == -1 else LH0 + par
        p[RH0 + j] = R_WRIST if par == -1 else RH0 + par
    return p


PARENTS = build_parents()
# Children must be written after their parents during reconstruction.
TOPO_ORDER = sorted(range(N_JOINTS),
                    key=lambda j: (0 if PARENTS[j] < 0 else 1))


def _depth(j):
    d, seen = 0, set()
    while PARENTS[j] >= 0 and j not in seen:
        seen.add(j)
        j = PARENTS[j]
        d += 1
    return d


TOPO_ORDER = sorted(range(N_JOINTS), key=_depth)


def to_bones(seq):
    """positions (T, J, 3) -> root (T, 3), unit dirs (T, J, 3), lengths (J,)."""
    seq = np.asarray(seq, dtype=np.float64)
    root = seq[:, 11, :].copy()
    dirs = np.zeros_like(seq)
    lens = np.zeros(N_JOINTS)
    for j in range(N_JOINTS):
        p = PARENTS[j]
        if p < 0:
            continue
        v = seq[:, j, :] - seq[:, p, :]
        n = np.linalg.norm(v, axis=1, keepdims=True)
        lens[j] = float(np.median(n))
        dirs[:, j, :] = np.divide(v, n, out=np.zeros_like(v), where=n > 1e-9)
    return root, dirs, lens


def from_bones(root, dirs, lens):
    """Rebuild positions by forward kinematics with fixed bone lengths."""
    T = len(root)
    out = np.zeros((T, N_JOINTS, 3))
    out[:, 11, :] = root
    for j in TOPO_ORDER:
        p = PARENTS[j]
        if p < 0:
            continue
        out[:, j, :] = out[:, p, :] + dirs[:, j, :] * lens[j]
    return out


def slerp(a, b, t):
    """Spherical interpolation between unit vectors, shape (..., 3)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    dot = np.clip((a * b).sum(-1, keepdims=True), -1.0, 1.0)
    omega = np.arccos(dot)
    so = np.sin(omega)
    near = so < 1e-6                       # nearly parallel: linear is safe
    lin = a * (1 - t) + b * t
    with np.errstate(invalid="ignore", divide="ignore"):
        sph = (np.sin((1 - t) * omega) / so) * a + (np.sin(t * omega) / so) * b
    out = np.where(near, lin, sph)
    n = np.linalg.norm(out, axis=-1, keepdims=True)
    return np.divide(out, n, out=np.zeros_like(out), where=n > 1e-9)


def bone_length_cv(seq):
    """Coefficient of variation of bone lengths over time, averaged over bones.

    Zero means every bone keeps a constant length, which is what a real body
    does. Rising values mean the interpolation is stretching limbs.
    """
    seq = np.asarray(seq, dtype=np.float64)
    cvs = []
    for j in range(N_JOINTS):
        p = PARENTS[j]
        if p < 0:
            continue
        d = np.linalg.norm(seq[:, j, :] - seq[:, p, :], axis=1)
        m = d.mean()
        if m > 1e-6:
            cvs.append(d.std() / m)
    return float(np.mean(cvs))
