# -*- coding: utf-8 -*-
"""Aspect-ratio correction and missing-body repair in the pose converter."""
import numpy as np
import pytest

from pose.convert_psl_pose import (body_detected, correct_aspect, normalise,
                                   parse_aspect, repair_converted)


def test_parse_aspect():
    assert parse_aspect("16:9") == pytest.approx(16 / 9)
    assert parse_aspect("1.5") == 1.5
    with pytest.raises(ValueError):
        parse_aspect("0")


def test_widescreen_body_matches_square_body():
    """The same body filmed square and in 16:9 must normalise identically."""
    rng = np.random.default_rng(0)
    body = rng.uniform(0.3, 0.6, (5, 75, 3)).astype(np.float32)
    wide = body.copy()
    wide[..., 1] *= 16 / 9              # what dividing y by a shorter height does
    want, _ = normalise(body)
    got, _ = normalise(correct_aspect(wide, 16 / 9))
    np.testing.assert_allclose(got, want, atol=1e-4)
    uncorrected, _ = normalise(wide)
    assert np.abs(uncorrected - want).max() > 0.1


def test_default_aspect_changes_nothing():
    seq = np.random.default_rng(1).normal(size=(4, 75, 3)).astype(np.float32)
    np.testing.assert_array_equal(correct_aspect(seq, 1.0), seq)


def test_missing_body_frames_are_filled():
    """A dropped body must not leave the skeleton collapsed at the origin."""
    seq = np.random.default_rng(2).uniform(0.5, 1.0, (6, 75, 3)).astype(np.float32)
    broken, conf = seq.copy(), np.ones((6, 75), np.float32)
    broken[2:4, :33] = 0.0
    fixed, fixed_conf, frac = repair_converted(broken, conf)
    assert frac == pytest.approx(2 / 6)
    assert body_detected(fixed).all()
    np.testing.assert_array_equal(fixed[[0, 1, 4, 5]], seq[[0, 1, 4, 5]])
    np.testing.assert_allclose(fixed[2], seq[1] + (seq[4] - seq[1]) / 3, atol=1e-5)
    assert (fixed_conf[2:4] == 0).all() and (fixed_conf[[0, 1, 4, 5]] == 1).all()


def test_never_detected_body_is_left_alone():
    seq = np.zeros((3, 75, 3), np.float32)
    fixed, _, frac = repair_converted(seq, np.ones((3, 75), np.float32))
    assert frac == 1.0
    np.testing.assert_array_equal(fixed, seq)
