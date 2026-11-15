# -*- coding: utf-8 -*-
"""Gloss-conditioned motion VAE.

Why a CVAE and not a diffusion model or a large transformer: roughly 20 usable
clips per gloss. At that scale a big model memorises. A small conditional VAE
with a strong prior is the right capacity, and it buys something a lookup table
cannot give you:

  1. Sampling. Each rendering of a sign is a new draw, not the same clip
     replayed, so repeated signs in a sentence do not look copy-pasted.
  2. A continuous latent space. Transitions between signs can be interpolated
     in LATENT space rather than in joint space. Linear blending of raw joint
     positions ignores limb length and makes elbows drift; latent interpolation
     passes through poses the decoder considers plausible. This is the direct
     answer to the stitching problem.
  3. Duration control, by conditioning on duration explicitly.

Architecture is deliberately small: 1D convolutions over time, a 32-dimensional
latent, and gloss conditioning by embedding concatenation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_JOINTS = 75
IN_DIM = N_JOINTS * 3


class Encoder(nn.Module):
    def __init__(self, n_gloss, latent=32, emb=32, hidden=256, seq_len=48,
                 in_dim=IN_DIM):
        super().__init__()
        self.emb = nn.Embedding(n_gloss, emb)
        self.net = nn.Sequential(
            nn.Conv1d(in_dim + emb + 1, hidden, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, stride=2, padding=1),
            nn.GELU(),
        )
        self.to_mu = nn.Linear(hidden * (seq_len // 8), latent)
        self.to_lv = nn.Linear(hidden * (seq_len // 8), latent)

    def forward(self, x, g, d):
        B, T, _ = x.shape
        e = self.emb(g)[:, None, :].expand(B, T, -1)
        dd = d[:, None, None].expand(B, T, 1)
        h = torch.cat([x, e, dd], dim=2).transpose(1, 2)
        h = self.net(h).flatten(1)
        return self.to_mu(h), self.to_lv(h)


class Decoder(nn.Module):
    """n_style > 0 adds a style embedding shared ACROSS glosses (GAN v4).

    Style is a property of the recording source, not the sign: the 60
    dictionary-style signs are ~4x slower and ~8x smoother than WLPSL. Each
    gloss has one style, so the style id is looked up from the gloss
    (`gloss_style` buffer, saved in the state dict) and callers keep the
    (z, g, d) signature. The point of a shared embedding is pooling: "smooth"
    is learned from all 240 dictionary clips, not from 4 per sign.
    """

    def __init__(self, n_gloss, latent=32, emb=32, hidden=256, seq_len=48,
                 in_dim=IN_DIM, n_style=0, style_emb=8):
        super().__init__()
        self.seq_len = seq_len
        self.emb = nn.Embedding(n_gloss, emb)
        self.n_style = n_style
        if n_style:
            self.style = nn.Embedding(n_style, style_emb)
            self.register_buffer("gloss_style",
                                 torch.zeros(n_gloss, dtype=torch.long))
        self.fc = nn.Linear(latent + emb + 1 + (style_emb if n_style else 0),
                            hidden * (seq_len // 8))
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.ConvTranspose1d(hidden, hidden, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(hidden, hidden, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(hidden, hidden, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, in_dim, 5, padding=2),
        )

    def forward(self, z, g, d):
        parts = [z, self.emb(g), d[:, None]]
        if self.n_style:
            parts.append(self.style(self.gloss_style[g]))
        h = torch.cat(parts, dim=1)
        h = self.fc(h).view(-1, self.hidden, self.seq_len // 8)
        return self.net(h).transpose(1, 2)


class MotionCVAE(nn.Module):
    def __init__(self, n_gloss, latent=32, seq_len=48, in_dim=IN_DIM):
        super().__init__()
        self.latent = latent
        self.enc = Encoder(n_gloss, latent, seq_len=seq_len, in_dim=in_dim)
        self.dec = Decoder(n_gloss, latent, seq_len=seq_len, in_dim=in_dim)

    def forward(self, x, g, d):
        mu, lv = self.enc(x, g, d)
        std = torch.exp(0.5 * lv)
        z = mu + std * torch.randn_like(std)
        return self.dec(z, g, d), mu, lv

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


def loss_fn(recon, x, mu, lv, beta=0.002, vel_w=2.0):
    """Reconstruction + KL + velocity matching.

    The velocity term is the important one. Position-only MSE is happy with
    output that is right on average but jitters frame to frame, which looks
    like a twitching signer. Matching first differences penalises exactly that.
    """
    rec = F.mse_loss(recon, x)
    vel = F.mse_loss(recon[:, 1:] - recon[:, :-1], x[:, 1:] - x[:, :-1])
    kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
    return rec + vel_w * vel + beta * kl, {
        "recon": rec.item(), "vel": vel.item(), "kl": kl.item()}


def weighted_loss_fn(recon, x, mu, lv, anat, beta=0.002, vel_w=2.0,
                     angle_w=0.5, attach_w=5.0):
    """v2 loss: joint-weighted recon and velocity, plus elbow angle and
    wrist-attachment matching.

    Same structure as loss_fn, but face and elbows are up-weighted and body
    depth noise is ignored (see model/joints.py), and the elbow ANGLE and the
    body-wrist to hand-wrist offset are matched directly. Without the offset
    term the up-weighted body wrist drifts away from the separately predicted
    hand, and the hand floats off the end of the arm. The GAN gets the same
    weighting, and its critic sees the same angles and offsets, so differences
    between the two are down to the training objective, not to what each was
    told to care about.
    """
    rec = anat.weighted_mse(recon, x)
    vel = anat.weighted_mse(recon[:, 1:] - recon[:, :-1], x[:, 1:] - x[:, :-1])
    ang = F.l1_loss(anat.elbow_angles(recon), anat.elbow_angles(x))
    att = F.l1_loss(anat.wrist_offsets(recon), anat.wrist_offsets(x))
    kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
    total = rec + vel_w * vel + angle_w * ang + attach_w * att + beta * kl
    return total, {"recon": rec.item(), "vel": vel.item(), "angle": ang.item(),
                   "attach": att.item(), "kl": kl.item()}
