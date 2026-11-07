# GAN v2: gloss-conditioned sign motion GAN, and comparison with the CVAE

This document covers the second GAN trained for stage 2 (gloss → pose motion):
what data and joints it uses, how it is built and trained, how it was
evaluated, and how it compares with the two CVAEs and the first GAN. All
numbers come from `outputs/model_comparison.csv` and can be regenerated with
the commands in section 8.

---

## 1. Summary

| | CVAE v1 | CVAE v2 | GAN v1 | **GAN v2** |
| --- | --- | --- | --- | --- |
| Objective | recon + KL | weighted recon + KL + anatomy | WGAN-GP | WGAN-GP + anti-collapse + accel critic |
| Joints | 75 (raw) | 61 refined | 61 refined | 61 refined |
| Training | 300 epochs | 300 epochs | 3000 steps | 6000 steps |
| Metrics won (of 19) | 2 | 1 | 0 | **16** |

GAN v2 is the best generator on fidelity, realism, recognisability, diversity
and motion dynamics. Its main weakness is **anatomical consistency**: limbs
change length more than in real data, and the hand drifts further from the end
of the arm. Section 6 explains why this matters and what to do about it.

---

## 2. Data and joints

**Dataset.** WLPSL skeleton data (MediaPipe Pose + Hands), 49 usable glosses.
Signer-independent split: signers P1–P4 train (533 clips, ~11 per sign), signer
P5 is held out (159 clips) and never seen during training or model selection.
Clips are resampled to 48 frames; the original duration is kept as a
conditioning input.

**Joints: the refined 61-joint set** (`model/joints.py`). Every face, arm and
hand joint the dataset has is used:

| Group | Joints | Count | Share of loss / critic weight |
| --- | --- | --- | --- |
| Face | nose, eyes (inner/centre/outer ×2), ears ×2, mouth corners ×2 | 11 | 20% |
| Elbows | left, right | 2 | 15% |
| Wrists | left, right (body model) | 2 | 15% |
| Torso | shoulders ×2, hips ×2 | 4 | 10% |
| Hands | 21 landmarks × 2 hands (wrist, every finger joint and tip) | 42 | 40% |

Excluded on purpose:

* **Legs (10 joints).** The signer is filmed from the waist up; MediaPipe
  guesses these points and they are pure noise.
* **6 coarse hand points from the pose model** (pinky/index/thumb ×2). The
  21-point hand model covers the same points more accurately. When rendering
  they are pinned to the wrist.

**Face limitation.** WLPSL ships MediaPipe *Pose* only, so "face" means the 11
points above: head orientation and coarse mouth movement. There are no
eyebrow or cheek landmarks. Eyebrow-based non-manual markers (questions,
negation) cannot be learned from this data; that would need re-extraction of
a face mesh from the original videos.

**Why weight by group.** With uniform weights, the 42 hand joints dominate and
the 2 elbows contribute almost nothing. Group shares give each elbow roughly
8× the weight of a finger joint. Body depth (z) is ignored because its
frame-to-frame jitter exceeds its real motion; hand depth is kept.

---

## 3. Model

### Generator

Layer-for-layer identical to the CVAE decoder (`model/cvae.py: Decoder`), so
any difference from the CVAE is due to the training objective, not the
architecture.

```
z (32) ⊕ gloss embedding (32) ⊕ duration (1)
  → Linear → 256 × 6
  → 3 × [ConvTranspose1d(stride 2) + GELU]     6 → 12 → 24 → 48 frames
  → Conv1d → 183 channels (61 joints × xyz)
```

1.12 M parameters. The final model is an exponential moving average (EMA,
0.999) of the generator weights.

### Critic (WGAN-GP with projection conditioning)

Per frame, the critic sees:

| Feature | Why |
| --- | --- |
| positions × √weight | face/elbow errors are as visible as in the CVAE loss |
| velocities × √weight | catches jittery or damped motion |
| **accelerations × √weight** (new in v2) | catches over-smoothed strokes (v1 had ⅓ of real jerk) |
| elbow angle cosines | arm configuration as an explicit feature |
| body-wrist → hand-wrist offsets | a hand floating off the arm is visible |
| duration | conditioning |
| **minibatch std-dev** (new in v2) | a batch of near-identical samples is visible, which discourages mode collapse |

Then 3 strided Conv1d layers + LeakyReLU, a linear head and a projection term
(the gloss embedding dotted with the features). No batch norm, because it
breaks the per-sample gradient penalty. 0.59 M parameters.

### Generator loss

```
L_G = −D(G(z, g, d))  +  λ_ms · 1 / ( mean|G(z1) − G(z2)| / mean|z1 − z2| )
```

The second term is the **mode-seeking regulariser** (Mao et al. 2019, λ_ms = 1):
two latents for the same sign must give different motions.

### Critic loss

```
L_D = D(fake) − D(real) + 10 · GP + 0.001 · D(real)²
```

---

## 4. Training

```
python -m model.train_gan --iters 6000 --accel --mbstd --ms 1.0 \
    --out checkpoints/gan_v2.pt --history outputs/train_history_gan_v2.json \
    --snapshot-every 2000
```

| Setting | Value |
| --- | --- |
| Generator steps | 6000 (v1: 3000) |
| Critic steps per generator step | 2 |
| Learning rates | G 1e-4, D 3e-4 (two-timescale rule), Adam β = (0, 0.9) |
| Batch | 64 |
| Augmentation | scale jitter, small translation, time warp. **No mirroring**: handedness is lexical in sign languages |
| Checkpoint | final EMA weights; P5 is never used to choose a checkpoint |
| Hardware / time | CPU (4 threads), 3 h 34 min |
| Seed | 0 (one run) |

![training curves](../outputs/figures/gan_training.png)

The critic's Wasserstein estimate fell from ~170 to ~64 and was still
drifting down at step 6000, so more training may help further. The gradient
penalty stayed stable around 2–3 throughout. GAN v1 had a spike near step 2000;
v2 had none.

---

## 5. Evaluation protocol

All four models are scored by `model/compare.py` on the same 61 joints, the
same held-out signer, and the same classifiers. For every real P5 clip, 5
samples are generated with that clip's gloss and duration. Image plane (x, y)
only.

| Family | Metric | Meaning |
| --- | --- | --- |
| Fidelity | DTW error | time-aligned distance to the nearest real clip of the same sign |
| Coverage | DTW best-of-5 | can the model produce something close to *each* real execution |
| Realism | Motion FID | distribution distance in a real-trained classifier's feature space |
| Recognisability | classifier accuracy | real-trained classifier on generated clips |
| Usefulness | TSTR | classifier trained **only on generated** clips, tested on real P5 |
| Diversity | APD ratio | within-sign sample variety ÷ real variety (1.0 ideal) |
| Motion | jerk / speed ratio | generated ÷ real (1.0 ideal) |
| Elbow | angle W1, velocity W1, range-of-motion ratio | elbow configuration realism |
| Face | face speed ratio | head/face motion energy, generated ÷ real |
| Anatomy | bone-length CV, wrist-hand gap | closeness to real values |

---

## 6. Results

### 6.1 Full table (held-out signer P5)

| Metric | Better | CVAE v1 | CVAE v2 | GAN v1 | **GAN v2** | Real |
| --- | --- | --- | --- | --- | --- | --- |
| DTW error | low | 0.144 | 0.152 | 0.142 | **0.138** | — |
| DTW best-of-5 | low | 0.134 | 0.144 | 0.137 | **0.132** | — |
| Motion FID | low | 845 | 872 | 1742 | **807** | 990 |
| Classifier acc top-1 | high | 0.48 | 0.55 | 0.31 | **0.77** | 0.41 |
| Classifier acc top-5 | high | 0.82 | 0.85 | 0.71 | **0.96** | 0.70 |
| TSTR top-1 | high | 0.19 | 0.24 | 0.17 | **0.29** | 0.41 |
| TSTR top-5 | high | 0.51 | 0.54 | 0.53 | **0.64** | 0.70 |
| Diversity (all) | 1.0 | 0.78 | 0.73 | 0.61 | **0.80** | 1.0 |
| Diversity (face) | 1.0 | 0.61 | 0.63 | 0.42 | **0.69** | 1.0 |
| Diversity (elbows) | 1.0 | 0.56 | 0.60 | 0.38 | **0.64** | 1.0 |
| Diversity (hands) | 1.0 | 0.80 | 0.74 | 0.64 | **0.81** | 1.0 |
| Jerk ratio | 1.0 | 0.46 | 0.23 | 0.33 | **0.75** | 1.0 |
| Speed ratio | 1.0 | 0.62 | 0.45 | 0.46 | **0.85** | 1.0 |
| Elbow angle W1 (deg) | low | 20.8 | 24.9 | 27.2 | **20.8** | 0 |
| Elbow velocity W1 | low | **6.76** | 9.19 | 9.25 | 7.93 | 0 |
| Elbow range-of-motion | 1.0 | 0.88 | 0.80 | 0.81 | **0.97** | 1.0 |
| Face speed ratio | 1.0 | 0.36 | 0.34 | 0.29 | **0.64** | 1.0 |
| Bone-length CV | = real | **0.212** | 0.215 | 0.286 | 0.386 | 0.205 |
| Wrist-hand gap | = real | 0.108 | **0.085** | 0.072 | 0.140 | 0.082 |

Spread: classifier accuracy ±0.01–0.04 and TSTR ±0.01–0.02 over 3 classifier
seeds. DTW 95% CI for GAN v2 is [0.136, 0.140], which does not overlap CVAE v1
[0.141, 0.147] or CVAE v2 [0.149, 0.155].

![key metrics](../outputs/figures/comparison_key.png)
![ratios](../outputs/figures/comparison_ratios.png)

### 6.2 Per joint group (DTW error, lower is better)

| Group | CVAE v1 | CVAE v2 | GAN v1 | GAN v2 | GAN v2 speed ratio |
| --- | --- | --- | --- | --- | --- |
| Face | **0.036** | 0.036 | 0.037 | 0.039 | 0.64 |
| Elbows | **0.082** | 0.084 | 0.097 | 0.091 | 0.73 |
| Wrists | 0.133 | 0.144 | 0.126 | **0.115** | 0.92 |
| Torso | **0.040** | 0.042 | 0.054 | 0.055 | 1.05 |
| Hands | 0.179 | 0.190 | 0.175 | **0.168** | 0.86 |

![per group](../outputs/figures/dtw_by_group.png)

Side-by-side animations (real P5 clip, then each model):
`outputs/compare4_BOOK.gif`, `outputs/compare4_DOCTOR.gif`.

### 6.3 Interpretation

1. **The GAN now solves the CVAE's main problem, over-smoothing.** The CVAEs
   produce motion at 45–62% of real speed and 23–46% of real jerk: a
   reconstruction loss on ~11 clips per sign rewards the average trajectory.
   GAN v2 reaches 85% of real speed and 75% of real jerk. Face motion nearly
   doubles (0.34 → 0.64) and elbow range of motion is almost real (0.97).
2. **The three v2 fixes turned the GAN from the worst model into the best.**
   GAN v1 had partial mode collapse (diversity 0.61) and the worst FID (1742).
   GAN v2 has the highest diversity of all four models (0.80) and the best FID
   (807). Only one training run was done, so the contribution of each fix
   (acceleration channel, minibatch-std, mode-seeking loss, longer training)
   is not separated. An ablation would be needed to claim which one mattered.
3. **TSTR is the most trustworthy win.** A classifier trained only on GAN v2
   output recognises 29% of real P5 clips, versus 24% for the best CVAE (the
   gap is larger than the seed spread). That requires samples that are both
   correct and varied.
4. **Do not read classifier accuracy 0.77 as "better than real" (0.41).**
   The generator and the classifier were trained on the same four signers, so
   generated motion sits inside the training distribution while P5 does not.
   Accuracy above real measures shared signer bias. The same caveat applies to
   FID below the real train-vs-test value.
5. **GAN v2 trades anatomical consistency for motion energy.** Bone-length
   variation is 0.39 versus 0.21 in real data, so forearms and fingers visibly
   stretch and shrink. The hand sits 0.14 from the arm's wrist versus 0.08 in
   real data. The CVAE gets these right because its loss directly matches
   positions; the critic sees the wrist offset only as one feature among
   hundreds. This is a visible defect and must be fixed before GAN v2 is used
   in the final pipeline (see 7).
6. **Face and elbow position fidelity is still best in the CVAE.** GAN v2 wins
   on wrists and hands but is slightly worse on face, elbow and torso DTW. The
   GAN moves these joints more (as real signers do); when the movement is not
   exactly the real one, DTW penalises it more than a still average. With ~11
   clips per sign, no objective can add face detail the data lacks.

### 6.4 Verdict

**For the final system: use GAN v2 for generation**, because it is the only
model whose motion has near-real energy and variety, and it is the most
useful by TSTR. **Pair it with the bone-space stitching** from stage 3, which
holds bone lengths constant during transitions, and add a bone-length / wrist
attachment term before the final run (next section). Report the CVAE as the
baseline: more anatomically consistent, but over-smoothed.

---

## 7. Limitations and next steps

| Issue | Suggested fix |
| --- | --- |
| Limbs stretch (bone CV 0.39 vs 0.21) | add a small generator term matching per-clip mean bone lengths and the wrist offset to real statistics, or project output onto fixed bone lengths after generation (reuse `pose/stitch.py` bone-space code) |
| Hand drifts off the arm (0.14 vs 0.08) | as above; or snap the hand-model wrist to the body wrist at render time |
| One training seed per model | train 3 seeds of GAN v2 and CVAE v2 and report mean ± sd |
| Effect of each v2 fix unknown | ablation: v1 + 6000 steps; + accel; + mbstd; + mode-seeking |
| Critic estimate still falling at 6000 | try 9000–12000 steps (≈ 5–6 h on CPU) |
| Classifier metrics share signer bias | evaluate with a classifier trained on a different signer split, or human ratings from a PSL signer |
| No eyebrow / face mesh data | re-extract MediaPipe Face Mesh from the WLPSL videos if available |

---

## 8. Reproducing

```
# train (≈ 3.5 h on 4 CPU threads)
python -m model.train_gan --iters 6000 --accel --mbstd --ms 1.0 \
    --out checkpoints/gan_v2.pt --history outputs/train_history_gan_v2.json

# compare all four models (≈ 15 min)
python -m model.compare \
    --ckpts checkpoints/cvae.pt checkpoints/cvae_v2.pt checkpoints/gan.pt checkpoints/gan_v2.pt \
    --names cvae_v1 cvae_v2 gan gan_v2

# figures -> outputs/figures/
python -m scripts.plot_gan_results

# side-by-side GIFs
python -m scripts.compare_gif --gloss BOOK \
    --ckpts checkpoints/cvae.pt checkpoints/cvae_v2.pt checkpoints/gan.pt checkpoints/gan_v2.pt \
    --names "CVAE v1" "CVAE v2" "GAN v1" "GAN v2" --out outputs/compare4_BOOK.gif

# use in the pipeline
python -m pipeline.run --text "کل ڈاکٹر آئے گا" --engine generative --ckpt checkpoints/gan_v2.pt
```

| File | Content |
| --- | --- |
| `checkpoints/gan_v2.pt` | final EMA generator (+ `_it2000`, `_it4000` snapshots) |
| `outputs/train_gan_v2.log`, `train_history_gan_v2.json` | training log and curves |
| `outputs/model_comparison.csv / _by_group.csv / .json / .log` | all metrics |
| `outputs/model_comparison_prev3.csv` | previous 3-model table, for reference |
| `outputs/figures/*.png` | figures used above |
| `outputs/compare4_*.gif` | side-by-side animations |

### References

* Gulrajani et al. 2017, *Improved Training of Wasserstein GANs* (WGAN-GP)
* Miyato & Koyama 2018, *cGANs with Projection Discriminator*
* Karras et al. 2018, *Progressive Growing of GANs* (minibatch std-dev)
* Mao et al. 2019, *Mode Seeking GANs for Diverse Image Synthesis*
* Heusel et al. 2017, *GANs Trained by a Two Time-Scale Update Rule*
