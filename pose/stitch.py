# -*- coding: utf-8 -*-
"""Stage 3: assembling isolated signs into a continuous sentence.

Four methods, so the report can compare them rather than assert one:

  concat    signs placed end to end, nothing between them. The baseline.
  crossfade linear blend of joint coordinates over the boundary.
  bonespace SLERP of bone directions with fixed bone lengths, on a
            minimum-jerk timing curve. The proposed method.
  latent    decode a path through the generative model's latent space
            (see model/generate.py).

The transition length is not fixed: a boundary between two distant hand
positions needs longer than one where the hands barely move. Scaling the
transition by the size of the gap is a small idea that visibly improves the
result and is easy to justify.
"""
import numpy as np

from .skeleton import to_bones, from_bones, slerp, N_JOINTS

MIN_T, MAX_T = 4, 16


def minimum_jerk(t):
    """Minimum-jerk easing: 10t^3 - 15t^4 + 6t^5.

    Human reaching movements follow a bell-shaped velocity profile that this
    curve reproduces. Linear timing gives constant velocity with instantaneous
    starts and stops, which is exactly what makes naive transitions look
    mechanical. Zero velocity AND zero acceleration at both ends.
    """
    t = np.clip(t, 0.0, 1.0)
    return 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5


def adaptive_length(a_end, b_start, base=8, scale=6.0):
    """Transition frames proportional to how far the pose must travel."""
    gap = float(np.linalg.norm(a_end - b_start, axis=-1).mean())
    return int(np.clip(round(base + scale * gap), MIN_T, MAX_T))


def transition_bonespace(a, b, n):
    """In-between frames from the end of `a` to the start of `b`.

    Bone directions are SLERPed and lengths held fixed, so limbs cannot
    stretch. Lengths are taken from the first clip, since the signer does not
    change size mid-sentence.
    """
    ra, da, la = to_bones(a[-1:])
    rb, db, _ = to_bones(b[:1])
    ts = minimum_jerk(np.linspace(0, 1, n + 2)[1:-1])
    roots = np.stack([ra[0] * (1 - t) + rb[0] * t for t in ts])
    dirs = np.stack([slerp(da[0], db[0], float(t)) for t in ts])
    return from_bones(roots, dirs, la)


def transition_crossfade(a, b, n):
    ts = np.linspace(0, 1, n + 2)[1:-1][:, None, None]
    return a[-1:][0] * (1 - ts) + b[:1][0] * ts


def stitch(clips, method="bonespace", base=8, hold_end=8, adaptive=True):
    """Join a list of (T, 75, 3) clips into one sequence."""
    clips = [np.asarray(c, dtype=np.float64) for c in clips if len(c)]
    if not clips:
        return None
    if len(clips) == 1:
        out = clips[0]
    else:
        out = clips[0]
        for nxt in clips[1:]:
            if method == "concat":
                out = np.concatenate([out, nxt])
                continue
            n = adaptive_length(out[-1], nxt[0], base) if adaptive else base
            if method == "crossfade":
                bridge = transition_crossfade(out, nxt, n)
            else:
                bridge = transition_bonespace(out, nxt, n)
            out = np.concatenate([out, bridge, nxt])

    if hold_end > 0:
        # A held final frame marks the end of the utterance. Without it the
        # animation stops abruptly and reads as truncated.
        out = np.concatenate([out, np.repeat(out[-1:], hold_end, axis=0)])
    return out.astype(np.float32)


def apply_duration(clip, factor):
    """Time-scale a clip by resampling, preserving its shape."""
    if abs(factor - 1.0) < 1e-3:
        return clip
    n = max(4, int(round(len(clip) * factor)))
    idx = np.linspace(0, len(clip) - 1, n)
    lo, hi = np.floor(idx).astype(int), np.ceil(idx).astype(int)
    w = (idx - lo)[:, None, None]
    return (clip[lo] * (1 - w) + clip[hi] * w).astype(np.float32)
