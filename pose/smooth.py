# -*- coding: utf-8 -*-
"""Temporal smoothing for assembled pose sequences.

Two filters, because they fail differently:

  One-Euro    adaptive cutoff: heavy smoothing when the joint is slow, light
              smoothing when it moves fast. Designed for interactive pointing
              and exactly right here, because a signer's hand alternates
              between held positions (where jitter is visible and should be
              removed) and fast strokes (where smoothing would blunt the sign).
  Savitzky-Golay  fixed-window polynomial fit. Simpler, preserves peak shape
              better than a moving average, but smooths fast and slow motion
              alike.

Default to One-Euro. Report both, because the comparison is a cheap ablation
row and the adaptive-versus-fixed argument is worth a paragraph.

Smoothing is applied AFTER stitching and must be gentle. Over-smoothing is the
same failure the generative model already exhibits: it removes the sharp
accelerations that carry stress in sign languages.
"""
import numpy as np


def _alpha(cutoff, dt):
    tau = 1.0 / (2 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def one_euro(seq, fps=25.0, min_cutoff=20.0, beta=0.1, d_cutoff=1.0):
    """One-Euro filter over (T, J, 3).

    min_cutoff controls smoothing at rest: lower is smoother.
    beta controls how quickly the filter opens up with speed: higher preserves
    fast motion better at the cost of more jitter.

    Defaults were tuned against the real clips, not guessed. The textbook
    One-Euro default of min_cutoff=1.0 removes roughly 80% of hand travel on
    this data, which flattens the signing into unreadable mush. At 20.0 the
    filter keeps about 80% of real jerk and 82% of real hand travel, removing
    tracking jitter without eating the strokes. Re-tune if you change fps.
    """
    seq = np.asarray(seq, dtype=np.float64)
    T = len(seq)
    if T < 3:
        return seq.astype(np.float32)
    dt = 1.0 / fps
    out = np.empty_like(seq)
    out[0] = seq[0]
    dx_hat = np.zeros_like(seq[0])
    for i in range(1, T):
        dx = (seq[i] - out[i - 1]) / dt
        a_d = _alpha(d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * dx_hat
        cutoff = min_cutoff + beta * np.abs(dx_hat)
        a = _alpha(np.maximum(cutoff, 1e-3), dt)
        out[i] = a * seq[i] + (1 - a) * out[i - 1]
    return out.astype(np.float32)


def savgol(seq, window=9, poly=3):
    """Savitzky-Golay filter applied independently along the time axis."""
    seq = np.asarray(seq, dtype=np.float64)
    T = len(seq)
    if window % 2 == 0:
        window += 1
    if T < window:
        return seq.astype(np.float32)
    half = window // 2
    # Least-squares polynomial smoothing coefficients for the centre point.
    x = np.arange(-half, half + 1)
    A = np.vander(x, poly + 1, increasing=True)
    coef = np.linalg.pinv(A.T @ A) @ A.T
    w = coef[0]                                    # centre-value row
    padded = np.concatenate([np.repeat(seq[:1], half, axis=0), seq,
                             np.repeat(seq[-1:], half, axis=0)])
    out = np.zeros_like(seq)
    for k in range(window):
        out += w[k] * padded[k:k + T]
    return out.astype(np.float32)


def smooth(seq, method="one_euro", fps=25.0, **kw):
    if method == "none":
        return np.asarray(seq, dtype=np.float32)
    if method == "savgol":
        return savgol(seq, **kw)
    return one_euro(seq, fps=fps, **kw)
