# -*- coding: utf-8 -*-
"""Tests for the clean-up of generated motion (pose/polish.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pose.polish import (HAND_BONES, HAND_ROOTS, load_priors, lowpass,
                         rigid_hands, steady_torso)

RNG = np.random.default_rng(0)


def test_lowpass_removes_vibration_and_keeps_slow_motion():
    t = np.arange(100) / 25.0
    slow, fast = np.sin(2 * np.pi * 0.5 * t), np.sin(2 * np.pi * 8 * t)
    inner = slice(10, -10)                        # away from the padded ends
    assert np.abs(lowpass(fast)[inner]).max() < 0.05
    assert np.abs(lowpass(slow) - slow)[inner].max() < 0.03


def test_finger_bones_have_constant_real_length():
    L = load_priors()["hand_bone_lengths"]
    out = rigid_hands(RNG.normal(size=(20, 75, 3)), L)
    for root in HAND_ROOTS:
        for (a, b), want in zip(HAND_BONES, L):
            got = np.linalg.norm(out[:, root + b] - out[:, root + a], axis=1)
            assert np.allclose(got, want, atol=1e-6)


def test_torso_size_constant_and_arm_shape_kept():
    x = RNG.normal(size=(20, 75, 3)) * 0.1
    x[:, 11, 0] += 0.5; x[:, 12, 0] -= 0.5
    y = steady_torso(x)
    width = np.linalg.norm(y[:, 11, :2] - y[:, 12, :2], axis=1)
    assert np.allclose(width, width[0])
    mid = (y[:, 11, :2] + y[:, 12, :2]) / 2
    assert np.allclose(y[:, 23, :2] - mid, (y[:, 23, :2] - mid)[0])
    for s, e, w in ((11, 13, 15), (12, 14, 16)):
        assert np.allclose(y[:, e] - y[:, s], x[:, e] - x[:, s])
        assert np.allclose(y[:, w] - y[:, s], x[:, w] - x[:, s])
