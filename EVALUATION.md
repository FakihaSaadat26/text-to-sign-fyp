# Evaluation: GAN v7 on the 112-sign dataset

Current model: **v7, seed 0**, `checkpoints/gan_v7_s0.pt`, trained 2026-12-13 on
the corrected data. Raw output: `outputs/compare_v7/`. Figures:
`outputs/figures/`. Earlier models are in the appendix; their numbers come from
defective data and must not be put in one table with v7's.

## 1. Setup

| | |
| --- | --- |
| Data | `data/pose_ar`: 112 signs, 5 signers, 5 takes each, 2,779 sequences |
| Filter | better-tracked hand detected in ≥ 40% of frames, body in ≥ 50% → 2,540 kept |
| Split | signer-independent: P1–P4 train (2,022), P5 test (518) |
| Model | WGAN-GP, `--accel --mbstd --ms 1.0 --bone 3 --aug-raw`, 12,000 iterations, final EMA |
| Seeds | 0 (primary, fixed before training) and 1 |

## 2. Bone weight (training signers only)

3,000 iterations on the corrected data, scored by `scripts.pilot_gan`:

| Bone weight | Bone CV | Wrist gap | Jerk ratio | Diversity | Accuracy |
| --- | --- | --- | --- | --- | --- |
| *real P1–P4* | *0.200* | *0.042* | *1.0* | *1.0* | *0.200* |
| 1 | 0.310 | 0.052 | 0.39 | 0.49 | 0.079 |
| **3** | 0.229 | 0.043 | 0.37 | 0.53 | 0.063 |
| 10 | 0.178 | 0.056 | 0.33 | 0.54 | 0.101 |

The rule was fixed before the runs: drop weights more than 0.04 below the best
accuracy, then take the smallest combined relative error of bone CV and wrist
gap. Weight 3 was chosen; it had the lowest accuracy of the three.

## 3. Results (held-out signer P5)

```
python -m scripts.compare_v7
python -m scripts.plot_gan_results
```

5 samples per P5 test clip, 112 classes (chance 0.009). `v6b corrected` is v6b's
output with the 16:9 correction applied to S53–S112, so that the comparison does
not simply measure the data defect.

| Metric | Better | v6b corrected | v7 seed 0 | v7 seed 1 | Real reference |
| --- | --- | --- | --- | --- | --- |
| Classifier top-1 on generated | high | 0.536 | 0.575 | 0.573 | 0.483 |
| Classifier top-5 on generated | high | 0.859 | 0.869 | 0.885 | 0.803 |
| TSTR top-1 | high | 0.274 | 0.283 | 0.270 | 0.483 |
| TSTR top-5 | high | 0.586 | 0.644 | 0.591 | 0.803 |
| FMD | low | 2282 | 2248 | 2153 | 2290 |
| DTW MPJPE | low | 0.170 | 0.169 | 0.169 | — |
| DTW best-of-5 | low | 0.154 | 0.154 | 0.153 | — |
| Diversity (APD ratio) | 1.0 | 0.91 | 0.90 | 0.89 | 1.0 |
| Jerk ratio (see section 4) | 1.0 | 0.97 | 1.02 | 1.00 | 1.0 |
| Face speed ratio | 1.0 | 1.29 | 0.94 | 0.94 | 1.0 |
| Torso speed ratio | 1.0 | 2.10 | 1.36 | 1.36 | 1.0 |
| Wrist speed ratio | 1.0 | 1.15 | 1.22 | 1.22 | 1.0 |
| Hand speed ratio | 1.0 | 0.98 | 1.01 | 1.01 | 1.0 |
| Bone-length CV | real | 0.269 | 0.257 | 0.259 | 0.198 |
| Wrist–hand gap | real | 0.064 | 0.057 | 0.062 | 0.032 |

Body shape of generated clips, uncorrected, in shoulder widths:

| | v6b: S1–S52 / S53–S112 | v7 seed 0: S1–S52 / S53–S112 |
| --- | --- | --- |
| Torso height | 1.41 / 2.41 | 1.37 / 1.37 |
| Upper-arm length | 0.67 / 1.36 | 0.66 / 0.80 |

### Reading

- **Body shape is now consistent across signs**, which was the reason for v7.
- **Face and torso speed are closer to real.** The torso is still 36% too fast.
- **Recognisability is slightly higher than v6b's** (about +0.04).
- **Diversity, FMD, DTW and TSTR top-1 are about the same.** FMD differences are
  within its spread across classifier seeds (about 240).
- **The two seeds agree closely**, though two seeds are not enough for a
  confidence interval.
- **Generated data does not replace real data** (TSTR top-1 0.283 against 0.483).

## 4. Caveats

- **The overall jerk ratio hides two opposite errors.** On P5 conditions, v7's
  jerk on S1–S52 is 0.31 against 0.44 in real clips (too smooth), and on
  S53–S112 it is 0.21 against 0.08 (about 2.8× too shaky). They cancel out near 1.0.
- **The two sign sets differ in tracking noise.** Real S1–S52 clips have 5–6×
  the jerk of S53–S112 after resampling to 48 frames. The cause is not known.
  This may let a classifier tell the sets apart, for real and generated clips.
- Accuracy on generated clips exceeds accuracy on real P5 clips. This does not
  mean the output is better than real signing: the generator and the classifier
  share the same four training signers.
- Handshape is not measured directly, and some rendered hands look crumpled.
- v6b was trained with one seed. FMD values are comparable only within one run
  of the comparison, because its classifiers are retrained each time.
- No metric here proves the output is readable; only a signer can judge that.

## 5. Data defects in `data/pose`, fixed in `data/pose_ar`

Found on 2026-12-13. v7 is trained on the corrected data; v5, v6 and v6b were
trained on the defective data.

### Extended signs vertically stretched

Raw x and y are normalised by image width and height separately, and S53–S112
come from 16:9 video. Medians in shoulder widths (P1–P5):

| | S1–S52 | S53–S112 before | S53–S112 corrected |
| --- | --- | --- | --- |
| Ear-to-ear width | 0.40 | 0.40 | 0.40 |
| Torso height | 1.33 | 2.34 | 1.32 |
| Upper-arm length | 0.65 | 1.30 | 0.76 |
| Forearm length | 0.62 | 0.89 | 0.53 |

The 16:9 figure is inferred, not read from the videos. Two independent checks
support it. Torso height relative to the same signer's S1–S52 clips is 1.78×.
And the vertical factor that makes palm size independent of hand orientation is
0.53–0.58 for S53–S112 (9/16 = 0.5625), against 0.91–1.00 for S1–S52 (P4 is an
outlier at 0.76).

After correction two signs still have tall torsos, WAIT (1.65×) and FAR
(1.28×). Their shoulder width is below the signer's usual value for most
signers, which is consistent with turning the body. Not checked on video.

Figure: `outputs/figures/aspect_fix.png`.

### Missing bodies

3.8% of S1–S52 frames, in 319 clips, have no detected body. The converter
filled such gaps for hands but not for the body, so the skeleton jumped to the
origin and back. These frames are now interpolated, and clips missing the body
in more than half of their frames are dropped (4 training clips; the P5 test
set is unchanged at 518). The raw S1–S52 files were not available, so the hands
in these frames had to be interpolated too.

The ratio of torso speed in training clips to P5 clips falls from 1.79 to 1.61,
which may explain part of v7's lower torso speed (2.10 to 1.36).

## Appendix: v5, v6 and v6b on the defective data

Kept as a record of how training length, augmentation and bone weight were
studied. To reproduce, pass `--pose-dir data/pose` to `model.train_gan`,
`model.compare` and `scripts.pilot_gan`.

### A1. Setup

| | |
| --- | --- |
| Data | 112 signs (S1–S112), 5 signers, 5 takes each, 2,779 sequences |
| Filter | better-tracked hand detected in ≥ 40% of frames → 2,544 kept |
| Split | signer-independent: P1–P4 train (2,026), P5 test (518) |
| Model | WGAN-GP, `--accel --mbstd --ms 1.0`, final EMA, one seed (0) |

| Version | Iterations | Bone weight | Augmentation | Training time (4 threads) |
| --- | --- | --- | --- | --- |
| v5 | 6,000 | 1 | standardised units | 7 h 10 min |
| v6 | 12,000 | 1 | physical units (`--aug-raw`) | 4 h 18 min |
| v6b | 12,000 | 3 | physical units (`--aug-raw`) | 4 h 17 min |

v5 was trained on a different machine, and its time includes a pause of about
2.8 h. The v6 runs were interrupted by a reboot and resumed from iteration
1,001; the repeated iterations logged the same values as before.

### A2. Model selection (training signers only)

`scripts.pilot_gan` scores checkpoints against P1–P4. Its classifier is trained
on real P1–P3 and scored on clips generated for P4's glosses and durations. P5
was not used to choose the bone weight or the final model.

Bone weight at 3,000 iterations:

| Bone weight | Bone CV | Wrist gap | Jerk ratio | Diversity | Accuracy |
| --- | --- | --- | --- | --- | --- |
| *real P1–P4* | *0.216* | *0.050* | *1.0* | *1.0* | *0.324* |
| v5 snapshot (1) | 0.313 | 0.066 | 0.40 | 0.54 | 0.100 |
| 1 | 0.324 | 0.072 | 0.38 | 0.61 | 0.112 |
| 3 | 0.243 | 0.064 | 0.36 | 0.55 | 0.084 |
| 10 | 0.191 | 0.075 | 0.34 | 0.57 | 0.086 |
| 30 | 0.175 | 0.090 | 0.31 | 0.57 | 0.076 |
| 100 | 0.172 | 0.102 | 0.31 | 0.57 | 0.062 |
| 300 | 0.172 | 0.115 | 0.32 | 0.55 | 0.053 |

Weights of 10 and above make bones more rigid than real ones; from 30 upwards
the hand also drifts clearly further from the wrist. Weights 1 and 3 were
trained in full:

| Model | Iterations | Bone CV | Wrist gap | Jerk ratio | Diversity | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| v5 | 6,000 | 0.338 | 0.092 | 0.73 | 0.80 | 0.267 |
| v6 | 6,000 | 0.335 | 0.097 | 0.71 | 0.82 | 0.266 |
| v6b | 6,000 | 0.257 | 0.097 | 0.67 | 0.82 | 0.257 |
| v6b | 9,000 | 0.258 | 0.086 | 0.84 | 0.89 | 0.329 |
| v6 | 12,000 | 0.333 | 0.085 | 0.92 | 0.91 | 0.376 |
| **v6b** | 12,000 | 0.256 | 0.078 | 0.87 | 0.92 | 0.368 |

v6b was selected because its accuracy is within 0.01 of v6 and its anatomy is
clearly better.

### A3. Results (held-out signer P5)

```
python -m model.compare --ckpts checkpoints/gan.pt checkpoints/gan_v6.pt checkpoints/gan_v6b.pt --names v5 v6_b1 v6b_b3 --out outputs/compare_v6
python -m scripts.plot_gan_results
```

5 samples per P5 test clip, 518 test clips, 112 classes (chance 0.009).

| Metric | Better | v5 | v6 | v6b | Real reference |
| --- | --- | --- | --- | --- | --- |
| Classifier top-1 on generated | high | 0.419 | 0.551 | **0.564** | 0.539 |
| Classifier top-5 on generated | high | 0.782 | 0.867 | **0.872** | 0.838 |
| TSTR top-1 | high | 0.272 | 0.355 | **0.357** | 0.539 |
| TSTR top-5 | high | 0.598 | 0.645 | **0.679** | 0.838 |
| FMD | low | 1943 | 1914 | 1949 | 2098 |
| DTW MPJPE | low | **0.205** | 0.212 | 0.212 | — |
| DTW best-of-5 | low | **0.186** | 0.191 | 0.192 | — |
| Diversity (APD ratio) | 1.0 | 0.79 | 0.88 | **0.90** | 1.0 |
| Jerk ratio | 1.0 | 0.85 | 1.12 | **1.02** | 1.0 |
| Speed ratio | 1.0 | 0.87 | 1.06 | **1.02** | 1.0 |
| Face speed ratio | 1.0 | **1.15** | 1.37 | 1.36 | 1.0 |
| Torso speed ratio | 1.0 | **1.68** | 2.09 | 2.06 | 1.0 |
| Elbow angle W1 (deg) | low | 12.1 | **10.6** | 10.8 | 0 |
| Bone-length CV | real | 0.344 | 0.347 | **0.266** | 0.207 |
| Wrist–hand gap | real | 0.088 | 0.086 | **0.080** | 0.038 |

#### Reading

- **Longer training is the main improvement.** At 6,000 iterations all three
  versions score about the same (A2); accuracy rises after that.
- **The augmentation fix had no clear effect by itself.** v6 matches v5 at
  6,000 iterations.
- **Bone weight 3 reduces limb-length variation** (0.347 to 0.266) with no
  loss in recognisability.
- **Realism did not measurably change.** FMD differences between versions
  (under 40) are far below its spread across classifier seeds (about 190).
- **The body moves too much.** The overall speed and jerk ratios near 1.0 are
  dominated by the hands. The face moves 1.4× and the torso 2.1× faster than
  real, both worse than in v5.
- **Fidelity to individual clips is slightly lower** (DTW 0.212 against 0.205).
- **Generated data does not replace real data.** TSTR top-1 is 0.357 against
  0.539 for real training data.
