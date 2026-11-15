# -*- coding: utf-8 -*-
"""Gloss-conditioned motion GAN (WGAN-GP with a projection critic).

Why train a GAN alongside the CVAE. The v1 CVAE's headline failure was
over-smoothing: generated motion had 3.4x less jerk than real signing, because
a reconstruction loss on ~11 clips per sign rewards the average trajectory. An
adversarial loss has no such pull toward the mean -- the critic penalises
motion that does not LOOK real, and an averaged, damped stroke does not look
real. The cost is the usual GAN one: no encoder, no likelihood, and a real risk
of mode collapse on a dataset this small. The comparison script measures both
sides of that trade-off.

Controlled comparison. The generator below is architecturally IDENTICAL to the
CVAE decoder (same layers, same latent size, same conditioning), and both are
trained with the same joint weighting (face and elbows up, body depth off). What differs is
only the objective: reconstruction + KL versus adversarial.

Critic design choices:
  * WGAN-GP rather than a standard GAN: more stable on small data and gives a
    loss that roughly tracks sample quality.
  * Projection conditioning (Miyato & Koyama 2018): the gloss enters as an
    inner product with the critic's features rather than as an input channel,
    which conditions more strongly and is the standard for class-conditional
    GANs.
  * The critic sees positions scaled by sqrt(joint weight), so a wrong face or
    elbow is as visible to it as it is to the CVAE's weighted loss; frame
    velocities, so it can catch damped or jittery motion directly; and elbow
    angle cosines, so arm configuration is an explicit feature; and the
    body-wrist to hand-wrist offsets, so a hand floating off the end of the
    arm is directly visible (the CVAE matches the same offsets in its loss).
  * No batch norm anywhere: it breaks the per-sample gradient penalty.

GAN v2 additions (opt-in, so the v1 checkpoint stays reproducible). Each one
targets a failure the v1 comparison measured:
  * accel=True: the critic also sees frame ACCELERATIONS. v1 motion had a
    third of real jerk; a critic that only sees position and velocity can be
    fooled by a damped stroke, one that sees acceleration cannot.
  * mbstd=True: minibatch standard deviation (Karras et al. 2018). The critic
    gets, per frame, the across-batch spread of the features, so a batch of
    near-identical samples is directly visible. This is the standard cure for
    the partial mode collapse v1 showed (diversity 0.61 of real).
  * Mode-seeking regulariser in train_gan.py (Mao et al. 2019): the generator
    is rewarded for mapping distant latents to distant motions.

GAN v4 additions (opt-in), for the two weaknesses EVALUATION.md measured on
GAN v3 trained over the 109-sign vocabulary:
  * n_style=2: a recording-style embedding shared across glosses, in the
    generator (cvae.Decoder) and as a second projection term in the critic.
    v3 carried WLPSL's livelier motion into the calm dictionary-style signs
    (speed 1.9x, jerk 2.8x of real) and the reverse (WLPSL speed 0.69x).
  * Bone-length variation matching in train_gan.py (Anatomy.bone_cv). Limbs
    varied 1.8x more than real. The target is the REAL variation, not zero:
    2D bone lengths legitimately change under foreshortening, which is why a
    constant-length penalty was rejected earlier (see losses.py).
"""
import torch
import torch.nn as nn

from .cvae import Decoder


class MotionGenerator(nn.Module):
    """Same network as MotionCVAE.dec, exposed with the same .dec interface so
    model/generate.py (sampling, latent stitching) works unchanged."""

    def __init__(self, n_gloss, latent=32, seq_len=48, in_dim=225, n_style=0):
        super().__init__()
        self.latent = latent
        self.dec = Decoder(n_gloss, latent, seq_len=seq_len, in_dim=in_dim,
                           n_style=n_style)

    def forward(self, z, g, d):
        return self.dec(z, g, d)

    @torch.no_grad()
    def sample(self, g, d, n=1, temperature=1.0, z=None):
        dev = next(self.parameters()).device
        g = torch.as_tensor(g, device=dev).long().view(-1)
        d = torch.as_tensor(d, device=dev).float().view(-1)
        if g.numel() == 1 and n > 1:
            g, d = g.expand(n), d.expand(n)
        if z is None:
            z = torch.randn(len(g), self.latent, device=dev) * temperature
        return self.dec(z, g, d)


class Critic(nn.Module):
    def __init__(self, n_gloss, in_dim, anat, hidden=256, seq_len=48,
                 accel=False, mbstd=False, gloss_style=None):
        super().__init__()
        self.anat = anat
        self.accel, self.mbstd = accel, mbstd
        ch = in_dim * 2 + 2 + 4 + 1      # pos, vel, elbow cos, wrist offsets, duration
        ch += in_dim if accel else 0
        ch += 1 if mbstd else 0
        self.net = nn.Sequential(
            nn.Conv1d(ch, hidden, 5, stride=2, padding=2), nn.LeakyReLU(0.2),
            nn.Conv1d(hidden, hidden, 5, stride=2, padding=2), nn.LeakyReLU(0.2),
            nn.Conv1d(hidden, hidden, 3, stride=2, padding=1), nn.LeakyReLU(0.2),
        )
        self.fc = nn.Sequential(nn.Linear(hidden * (seq_len // 8), hidden),
                                nn.LeakyReLU(0.2))
        self.out = nn.Linear(hidden, 1)
        self.proj = nn.Embedding(n_gloss, hidden)
        # v4: style projection, shared by every gloss of that style
        self.n_style = 0
        if gloss_style is not None:
            gs = torch.as_tensor(gloss_style, dtype=torch.long)
            self.n_style = int(gs.max()) + 1
            self.register_buffer("gloss_style", gs)
            self.style_proj = nn.Embedding(self.n_style, hidden)

    def forward(self, x, g, d):
        B, T, _ = x.shape
        w = self.anat.coord_w.sqrt()
        pos = x * w
        vel = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], 1) * w
        ang = self.anat.elbow_cos(x)
        # offsets are ~0.1 shoulder widths; x10 puts them on the same scale
        # as the standardised position channels
        off = self.anat.wrist_offsets(x) * 10.0
        dd = d[:, None, None].expand(B, T, 1)
        feats = [pos, vel, ang, off, dd]
        if self.accel:
            acc = torch.cat([torch.zeros_like(x[:, :2]),
                             x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]], 1) * w
            feats.append(acc)
        h = torch.cat(feats, dim=2)
        if self.mbstd:
            # groups of 4 so the statistic stays per-sample enough for the GP
            gs = 4 if B % 4 == 0 else 1
            hg = h.view(gs, B // gs, T, -1) if gs > 1 else h[None]
            sd = (hg.var(0, unbiased=False) + 1e-8).sqrt().mean(2, keepdim=True)
            sd = sd.repeat(gs, 1, 1) if gs > 1 else sd.expand(B, T, 1)
            h = torch.cat([h, sd], dim=2)
        h = h.transpose(1, 2)
        h = self.fc(self.net(h).flatten(1))
        out = self.out(h).squeeze(1) + (self.proj(g) * h).sum(1)
        if self.n_style:
            out = out + (self.style_proj(self.gloss_style[g]) * h).sum(1)
        return out


def gradient_penalty(critic, real, fake, g, d):
    a = torch.rand(len(real), 1, 1, device=real.device)
    mix = (a * real + (1 - a) * fake).requires_grad_(True)
    out = critic(mix, g, d)
    grad, = torch.autograd.grad(out.sum(), mix, create_graph=True)
    return (grad.flatten(1).norm(dim=1) - 1).pow(2).mean()
