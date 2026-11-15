# -*- coding: utf-8 -*-
"""Tests for the avatar export's depth recovery (scripts/export_motion.py).

Synthetic poses only, so no checkpoint or data is needed.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.export_motion import (recover_depth, to_viewer_axes, ARM_LENGTH,
                                   ARM_CHAINS)


def pose(T=10, wrist_raise=0.0, stretch=1.0):
    """A minimal upright pose in image coordinates (y down), shoulder width 1.
    wrist_raise lifts both wrists toward shoulder height; stretch scales the
    projected arm segments (stretch > 1 imitates GAN limb stretching)."""
    p = np.zeros((T, 75, 3), np.float32)
    p[:, 11, :2] = (0.5, 0.0); p[:, 12, :2] = (-0.5, 0.0)          # shoulders
    # hips at the real median height (y = 1.38 in WLPSL training clips); a
    # resting wrist hangs just below them
    p[:, 23, :2] = (0.4, 1.38); p[:, 24, :2] = (-0.4, 1.38)        # hips
    for sh, el, wr, root in ((11, 13, 15, 33), (12, 14, 16, 54)):
        x = p[0, sh, 0]
        p[:, el, :2] = (x, 0.7 * stretch)
        p[:, wr, :2] = (x, 0.7 * stretch + 0.75 * stretch * (1 - wrist_raise))
        p[:, root:root + 21, :2] = p[:, wr:wr + 1, :2]
        p[:, root + 12, 1] += 0.1                                   # finger spread
    return p


def seg_len(X, a, b):
    return np.linalg.norm(X[:, a] - X[:, b], axis=1)


def test_resting_arms_stay_in_body_plane():
    raw = pose(wrist_raise=0.0)                  # wrists well below the hips
    X, _ = recover_depth(to_viewer_axes(raw), raw)
    for _, (el, wr) in ARM_CHAINS:
        assert np.allclose(X[:, wr, 2], 0.0)


def test_raised_arms_come_forward_at_true_length():
    raw = pose(wrist_raise=1.0)                  # wrist at elbow height
    X, _ = recover_depth(to_viewer_axes(raw), raw)
    for (sh, el), (_, wr) in ARM_CHAINS:
        assert X[0, wr, 2] > 0.3                 # toward the viewer
        assert np.allclose(seg_len(X, sh, el), ARM_LENGTH[0], atol=1e-3)
        assert np.allclose(seg_len(X, el, wr), ARM_LENGTH[1], atol=1e-3)


def test_stretched_limbs_clamped_and_hand_follows():
    raw = pose(wrist_raise=1.0, stretch=1.6)     # projected arms too long
    X, lengths = recover_depth(to_viewer_axes(raw), raw)
    assert lengths["stretched_frames_clamped"] > 0
    for (sh, el), (_, wr) in ARM_CHAINS:
        assert seg_len(X, sh, el).max() <= ARM_LENGTH[0] + 1e-4
        assert seg_len(X, el, wr).max() <= ARM_LENGTH[1] + 1e-4
    # the hand root moved with the clamped wrist
    for wr, root in ((15, 33), (16, 54)):
        assert np.allclose(X[:, root, :2], X[:, wr, :2], atol=1e-4)


def test_viewer_axes_flip_y():
    raw = pose()
    X = to_viewer_axes(raw)
    assert X[0, 23, 1] < X[0, 11, 1]            # hips below shoulders, +y up
