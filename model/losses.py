# -*- coding: utf-8 -*-
"""Joint-weighted and anatomical loss terms shared by the CVAE and the GAN.

Everything here is applied identically to both generators. If one model got an
elbow term and the other did not, a difference in elbow metrics would say
nothing about CVAE versus GAN.

  weighted_mse     MSE with per-coordinate weights from model/joints.py, so face
                   and elbows are not drowned out by 42 finger joints.
  elbow_angles     Interior angle at each elbow (shoulder-elbow-wrist), in
                   the image plane. Arm configuration is better captured by
                   this angle than by elbow POSITION, which also moves when the
                   shoulder moves. 2D because body-landmark depth is noise (see
                   model/joints.py), so a 3D angle would be mostly noise too.

  wrist_offsets    Body wrist minus hand-model wrist, (B, T, 4). In real data
                   these differ by ~0.05-0.12 shoulder widths (two detectors);
                   a generator that predicts them independently lets the hand
                   float off the arm. The CVAE matches the target offset; the
                   GAN critic sees it as a feature.

A bone-length penalty was tried and removed. True 3D lengths cannot be
measured when depth is noise, and 2D lengths legitimately change whenever an
arm rotates toward the camera (foreshortening), so there is no valid target.
"""
import numpy as np
import torch
import torch.nn.functional as F


class Anatomy:
    """Holds the constants needed to compute physical quantities in-graph."""

    def __init__(self, mean, std, weights, triplets, attach=(), bones=()):
        """weights: (J, 3) per-coordinate weights from joints.coord_weights."""
        J = len(weights)
        self.J = J
        self.mean = torch.as_tensor(np.asarray(mean).reshape(1, 1, J, 3),
                                    dtype=torch.float32)
        self.std = torch.as_tensor(np.asarray(std).reshape(1, 1, J, 3),
                                   dtype=torch.float32)
        w = np.asarray(weights, dtype=np.float32).reshape(-1)
        self.coord_w = torch.as_tensor(w)                      # (J*3,)
        self.triplets = triplets
        self.attach = attach
        self.bones = list(bones)            # (child, parent) local indices

    def physical(self, x):
        """(B, T, J*3) normalised -> (B, T, J, 3) shoulder-width units."""
        B, T, _ = x.shape
        return x.view(B, T, self.J, 3) * self.std + self.mean

    def weighted_mse(self, a, b):
        return ((a - b).pow(2) * self.coord_w).mean()

    def elbow_angles(self, x):
        """(B, T, J*3) -> (B, T, 2) image-plane elbow angles in radians."""
        p = self.physical(x)[..., :2]
        out = []
        for s, e, w in self.triplets:
            u = p[:, :, s] - p[:, :, e]
            v = p[:, :, w] - p[:, :, e]
            cos = F.cosine_similarity(u, v, dim=-1).clamp(-0.9999, 0.9999)
            out.append(torch.acos(cos))
        return torch.stack(out, dim=-1)

    def elbow_cos(self, x):
        """Cosine of the elbow angle, (B, T, 2). Same information as
        elbow_angles but without acos, whose gradient blows up at full
        extension -- which matters for the GAN critic, whose gradient
        penalty differentiates through this twice."""
        p = self.physical(x)[..., :2]
        out = []
        for s, e, w in self.triplets:
            out.append(F.cosine_similarity(p[:, :, s] - p[:, :, e],
                                           p[:, :, w] - p[:, :, e], dim=-1))
        return torch.stack(out, dim=-1)

    def wrist_offsets(self, x):
        p = self.physical(x)[..., :2]
        return torch.cat([p[:, :, w] - p[:, :, h] for w, h in self.attach], -1)

    def bone_cv(self, x):
        """Per-clip, per-bone coefficient of variation of image-plane bone
        length over time, (B, n_bones). Same quantity as compare.bone_cv.

        Used by GAN v4 as a MATCHING target (generated CV vs real CV), not a
        penalty toward zero: see the module docstring on foreshortening.
        """
        p = self.physical(x)[..., :2]
        c = [b[0] for b in self.bones]
        q = [b[1] for b in self.bones]
        L = (p[:, :, c] - p[:, :, q]).norm(dim=-1)              # (B, T, nb)
        return L.std(1) / (L.mean(1) + 1e-6)

    def to(self, dev):
        self.mean, self.std = self.mean.to(dev), self.std.to(dev)
        self.coord_w = self.coord_w.to(dev)
        return self
