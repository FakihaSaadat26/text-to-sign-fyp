# -*- coding: utf-8 -*-
"""Inference with the trained motion CVAE, including latent-space stitching.

Three entry points:

  sample()     draws a fresh execution of a sign each time, so a sign repeated
               in a sentence is not the identical clip replayed.
  stitch()     interpolates BETWEEN SIGNS IN LATENT SPACE. Instead of blending
               raw joint positions, which ignores limb length and makes elbows
               drift, the transition is decoded from a path between the two
               signs' latent codes, so every intermediate frame is a pose the
               decoder considers plausible.

               Kept for comparison only: it plays every sign in 1.9 s instead
               of its real ~3.6 s, and the wrists jump 3-5x a normal frame step
               where the bridge meets a clip.
  sentence()   what the demo and the avatar use: each sign is sampled at its
               typical real duration, played at that speed, low-passed, trimmed
               of its rest pose, and joined in bone space (pose/stitch.py).

Works with any checkpoint: the v1 CVAE (75 joints), the v2 CVAE or the GAN
(refined 61 joints, see model/joints.py). Refined outputs are expanded back to
75 joints for the renderer and the stitcher, and body depth -- which the v2
models are trained to ignore because it is noise in this data -- is replaced by
the training-mean depth so bone-space stitching gets stable 3D input.
"""
import numpy as np
import torch

from .cvae import MotionCVAE
from .gan import MotionGenerator as GANGenerator
from .joints import expand_to_full
from pose.build_lexicon import trim_rest
from pose.polish import (FPS, load_priors, lowpass, rigid_hands,
                         steady_torso)
from pose.stitch import stitch as join, apply_duration


class MotionGenerator:
    def __init__(self, ckpt_path="checkpoints/gan_v7_s0.pt", device="cpu"):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.glosses = ck["glosses"]
        self.ix = {g: i for i, g in enumerate(self.glosses)}
        self.seq_len = ck["seq_len"]
        self.mean, self.std = ck["mean"], ck["std"]
        self.dur_mean, self.dur_std = ck["dur_mean"], ck["dur_std"]
        self.joints = ck.get("joints", list(range(75)))
        self.rest = ck.get("rest_pose")
        in_dim = ck.get("in_dim", 225)
        cls = GANGenerator if ck.get("kind") == "gan" else MotionCVAE
        if ck.get("kind") == "gan":
            self.model = cls(len(self.glosses), ck["latent"], self.seq_len,
                             in_dim)
        else:
            self.model = cls(len(self.glosses), ck["latent"], self.seq_len, in_dim)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()

    def has(self, gloss_id: str) -> bool:
        return gloss_id in self.ix

    def _denorm(self, flat):
        J = len(self.joints)
        x = (flat.reshape(-1, self.seq_len, J, 3) * self.std
             + self.mean).astype(np.float32)
        if J == 75:
            return x
        body = [k for k, j in enumerate(self.joints) if j < 33]
        x[:, :, body, 2] = self.mean[0, 0, body, 2]
        return np.stack([expand_to_full(c, self.joints, self.rest) for c in x])

    def _latent_for(self, gloss_id, duration, temperature, rng):
        g = torch.tensor([self.ix[gloss_id]])
        d = torch.tensor([(duration - self.dur_mean) / self.dur_std],
                         dtype=torch.float32)
        z = torch.from_numpy(
            rng.standard_normal((1, self.model.latent)).astype(np.float32)
        ) * temperature
        return z, g, d

    def sample(self, gloss_id, duration=2.0, temperature=0.7, seed=None):
        rng = np.random.default_rng(seed)
        z, g, d = self._latent_for(gloss_id, duration, temperature, rng)
        with torch.no_grad():
            out = self.model.dec(z, g, d).numpy()
        return self._denorm(out)[0]

    def sentence(self, gloss_ids, scales=None, temperature=0.7, seed=0):
        """Assemble a sentence at real signing speed.

        Returns (sequence, [(start, end), ...]) with one span per sign.
        `scales` are optional per-sign duration factors (timing hints).
        """
        pri = load_priors()
        rng = np.random.default_rng(seed)
        clips = []
        for gid, k in zip(gloss_ids, scales or [1.0] * len(gloss_ids)):
            dur = pri["duration_s"].get(gid, self.dur_mean)
            z, g, d = self._latent_for(gid, dur, temperature, rng)
            with torch.no_grad():
                clip = self._denorm(self.model.dec(z, g, d).numpy())[0]
            clip = apply_duration(clip, dur * k * FPS / len(clip))
            clips.append(trim_rest(lowpass(clip))[0])
        seq, spans = None, []
        for clip in clips:
            seq = clip if seq is None else join([seq, clip], hold_end=0)
            spans.append((len(seq) - len(clip), len(seq)))
        seq = join([seq], hold_end=8)
        # the second, lighter pass rounds off the corners at the joins
        seq = steady_torso(lowpass(seq, 5.0))
        seq = rigid_hands(seq, pri["hand_bone_lengths"])
        return seq.astype(np.float32), spans

    def stitch(self, gloss_ids, durations=None, transition=8,
               temperature=0.7, seed=0):
        """Assemble a sentence, interpolating between signs in latent space."""
        rng = np.random.default_rng(seed)
        durations = durations or [2.0] * len(gloss_ids)
        codes = []
        for gid, dur in zip(gloss_ids, durations):
            z, g, d = self._latent_for(gid, dur, temperature, rng)
            codes.append((z, g, d))

        with torch.no_grad():
            clips = [self._denorm(self.model.dec(z, g, d).numpy())[0]
                     for z, g, d in codes]

            seq = clips[0]
            for k in range(1, len(clips)):
                z0, g0, d0 = codes[k - 1]
                z1, g1, d1 = codes[k]
                bridge = []
                for i in range(1, transition + 1):
                    a = i / (transition + 1)
                    z = (1 - a) * z0 + a * z1
                    d = (1 - a) * d0 + a * d1
                    # decode under both labels and cross-fade the OUTPUT, so
                    # the transition leaves one sign's manifold and enters the
                    # other's rather than passing through an undefined label
                    fa = self._denorm(self.model.dec(z, g0, d).numpy())[0]
                    fb = self._denorm(self.model.dec(z, g1, d).numpy())[0]
                    mid = len(fa) // 2
                    bridge.append((1 - a) * fa[mid] + a * fb[mid])
                seq = np.concatenate([seq, np.stack(bridge), clips[k]])
            return seq.astype(np.float32)
