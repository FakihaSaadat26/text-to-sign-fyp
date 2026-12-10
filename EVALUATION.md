# Evaluation: GAN on the full 112-sign human-recorded dataset

Checkpoint `checkpoints/gan.pt`, trained 2026-12-11 (6,000 iterations, 7 h 10 min on 4 CPU threads; final W 66, gp 2.3). Raw output: `outputs/model_comparison.csv`, figures in `outputs/figures/`.

## 1. Setup

| | |
| --- | --- |
| Data | 112 signs (S1–S112), 5 signers, 5 takes each, 2,779 sequences |
| Filter | better-tracked hand detected in ≥ 40% of frames → 2,544 kept |
| Split | signer-independent: P1–P4 train (2,026), P5 test (518) |
| Model | WGAN-GP, `--accel --mbstd --ms 1.0 --bone 1.0`, 6,000 iters, final EMA |

## 2. Metrics (held-out signer P5)

Produced by:

```
python -m model.compare --ckpts checkpoints/gan.pt --names gan
python -m scripts.plot_gan_results
```

5 samples per P5 test clip, 518 test clips, 112 classes (chance 0.009).

| Family | Metric | GAN | Real reference | Reading |
| --- | --- | --- | --- | --- |
| Fidelity | DTW MPJPE (generated → real) | 0.205 | — | shoulder widths, lower is better |
| Coverage | DTW best-of-5 | 0.186 | — | only ~10% better than a typical sample |
| Realism | FMD | 2332 | 2154 | real-train vs real-P5 floor; GAN is 8% above it |
| Recognisability | Classifier top-1 on generated | **0.417** | 0.542 | 77% of the real-P5 ceiling, 46× chance |
| Recognisability | Classifier top-5 on generated | 0.783 | 0.816 | 96% of ceiling |
| Usefulness | TSTR top-1 | 0.255 | 0.542 | classifier trained only on generated clips, tested on real P5 |
| Diversity | APD ratio (gen / real) | 0.79 | 1.0 | mild mode collapse |
| Motion | Jerk ratio | 0.85 | 1.0 | slightly over-smoothed |
| Motion | Speed ratio | 0.87 | 1.0 | slightly slow |
| Elbow | Range-of-motion ratio | 0.98 | 1.0 | good |
| Elbow | Angle W1 (deg) | 12.1 | 0 | |
| Face | Speed ratio | 1.15 | 1.0 | face slightly jittery |
| Anatomy | Bone-length CV | 0.344 | 0.207 | limbs vary 1.7× more than real |
| Anatomy | Wrist–hand gap | 0.088 | 0.038 | hands drift 2.3× further from wrists than real |

DTW error by joint group (best-of-5 in brackets): face 0.049 (0.045), torso
0.060 (0.050), elbows 0.092 (0.083), wrists 0.194 (0.173), hands 0.257 (0.233).

### Reading

- **Signs are mostly recognisable.** A classifier trained on real P1–P4 clips
  identifies generated clips 42% of the time among 112 signs, against 54% on
  real clips from the unseen signer. Unlike earlier runs, generated accuracy is
  *below* the real ceiling, so there is no sign of shared-signer inflation.
- **Realism is close to the signer-gap floor.** FMD is only 8% above the
  distance between real training and real test signers.
- **Body is good, hands are the weak point.** Face, torso and elbows are close
  to real; wrists and fingers carry most of the error. Part of this is data:
  the non-dominant hand is often undetected in the new signs.
- **Remaining defects:** diversity and jerk at ~0.8 of real (mild
  over-smoothing / mode collapse), limb lengths vary 1.7× more than real, and
  hands drift from the wrist 2.3× more than real. These are the targets for
  the next model version.
- **Generated data is not yet a substitute for real data.** Trained only on
  generated clips, a classifier reaches 0.255 on real P5 — about half of what
  real training data gives.

## 3. Per-sign results

See `outputs/model_comparison_by_group.csv`.

## 4. Caveats

- Classifier accuracy on generated clips can exceed accuracy on real P5 clips
  because the generator and the classifier share the same four training
  signers (shared-signer bias). Report it alongside the real-P5 ceiling.
- No metric here proves the output is readable; only a signer can judge that.
