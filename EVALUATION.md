# Evaluation — GAN v3 on the full 109-sign vocabulary

> **Update:** GAN v4 (section 9) cuts limb stretching by 60–74% and calms the
> new signs, at no cost to recognition. It is the recommended checkpoint.
> Sections 1–8 describe v3 and are kept because v4 is measured against them.

Model: `checkpoints/gan_v3.pt` (stage 2d in the README). Every number below is
read from `outputs/eval_vocab/metrics.csv`, `metrics.json` and `per_gloss.csv`,
and can be regenerated with:

```
python -m model.evaluate_vocab --ckpt checkpoints/gan_v3.pt
```

---

## 1. What was trained and how it was tested

| | WLPSL signs | New signs (S53–S112) |
| --- | --- | --- |
| Glosses | 49 | 60 |
| Training clips | 533, real signers P1–P4 | 240, AI-generated (takes V1–V4) |
| Test clips | 159, real signer **P5**, never seen in training | 60, one **real dictionary recording** per sign (take V5) |
| Glosses actually tested | 37 (see note) | 60 |

- **One model for all 109 glosses.** GAN v2 recipe (WGAN-GP, acceleration
  critic, minibatch-std, mode-seeking loss), 6000 generator steps, 1 h 45 min
  on CPU, one training seed. Checkpoint is the EMA of the final iterate;
  nothing was selected on the test sets.
- **Joints and units.** 61 refined joints (face, shoulders, elbows, wrists,
  hips, both hands), image plane only, shoulder-width units.
- **Protocol.** For each real test clip, 5 samples with the same gloss and
  duration. Classifier metrics are averaged over 3 classifier seeds.
- **The two subsets are never pooled.** Pooled numbers would let one subset
  hide a failure in the other.
- **Note on 37 of 49.** 12 WLPSL glosses have no usable P5 clip after the
  hand-visibility filter, so they are trained but cannot be tested: ALLOW,
  FIGHT, NIGHT, SAD, SAY, SCISSORS, SLEEP, SMILE, TOMORROW, TURN-OFF,
  TURN-ON, YOU.

---

## 2. Accuracy

Chance with 109 classes is **0.009**.

| Metric | What it asks | WLPSL: GAN v3 | WLPSL: real | New: GAN v3 | New: real |
| --- | --- | --- | --- | --- | --- |
| Recognition top-1 | Does a classifier trained on real data name the generated sign? | **0.70** ± 0.04 | 0.41 | **0.91** ± 0.02 | 0.97 |
| Recognition top-5 | Is the right sign in its top 5? | 0.93 | 0.73 | 0.99 | 1.00 |
| TSTR top-1 | Train a classifier ONLY on generated clips; test it on real clips | **0.30** ± 0.05 | 0.41 | **0.84** ± 0.02 | 0.97 |
| TSTR top-5 | Same, top 5 | 0.57 | 0.73 | 0.96 | 1.00 |

"Real" is the same classifier recipe trained on real (or, for new signs,
AI) training clips and tested on real test clips. It is the ceiling for TSTR.

**How to read it**

1. **TSTR is the honest number.** Generated WLPSL clips teach a classifier
   73% as well as real clips do (0.30 vs 0.41), at 33× chance. GAN v2 scored
   0.29 against the same 0.41 ceiling, but on a 49-way task; GAN v3 matches
   it on a 109-way task.
2. **Recognition above real (0.70 vs 0.41) is not a win.** It is the
   shared-signer bias described in the README: the generator and the
   classifier learn from the same training signers, so generated clips sit
   inside the training distribution while P5 does not. Never quote 0.70
   without this sentence.
3. **The new-sign numbers (0.91 / 0.84) are optimistic.** See section 4
   before quoting them.

---

## 3. Full metric suite

| Family | Metric | Better | WLPSL: GAN v3 | WLPSL: real | New: GAN v3 | New: real |
| --- | --- | --- | --- | --- | --- | --- |
| Fidelity | DTW error, all joints | low | 0.131 | — | 0.083 | — |
| | DTW best of 5 (coverage) | low | 0.127 | — | 0.074 | — |
| | DTW face | low | 0.039 | — | 0.017 | — |
| | DTW elbows | low | 0.091 | — | 0.052 | — |
| | DTW wrists | low | 0.121 | — | 0.084 | — |
| | DTW hands | low | 0.159 | — | 0.107 | — |
| | DTW torso | low | 0.054 | — | 0.020 | — |
| Realism | Motion FID | low | 1197 | — | 391 | — |
| Diversity | Within-sign spread vs real | 1.0 | 0.83 | 1.0 | 1.35 | 1.0 |
| Motion | Speed vs real | 1.0 | 0.69 | 1.0 | 1.93 | 1.0 |
| | Jerk vs real | 1.0 | 0.57 | 1.0 | 2.81 | 1.0 |
| Elbow | Elbow angle W1 (degrees) | low | 18.9 | 0 | 5.3 | 0 |
| | Elbow range of motion vs real | 1.0 | 0.95 | 1.0 | 0.98 | 1.0 |
| Face | Head motion vs real | 1.0 | 0.52 | 1.0 | 12.3 | 1.0 |
| Anatomy | Bone-length CV | ≈ real | 0.353 | 0.193 | 0.368 | 0.197 |
| | Wrist-to-hand gap | ≈ real | 0.064 | 0.038 | 0.055 | 0.031 |

DTW 95% bootstrap intervals: WLPSL [0.129, 0.133], new [0.081, 0.086]. They
bootstrap over correlated samples (5 per test clip), so they are optimistic.

Motion FID depends on the classifier that defines its feature space. Compare
it only between models scored in the same run, never with the README's
49-class FID values.

---

## 4. The new-sign test set is not independent of its training data

Same-sign DTW distance between clips (model-free, from the raw data):

| Pair | DTW | Meaning |
| --- | --- | --- |
| Real signer P1 → real signer P2 | 0.138 | how much two real people differ |
| WLPSL training signers → P5 | 0.145 | the WLPSL test gap |
| **AI take → its real V5 recording** | **0.046** | the new-sign test gap |
| AI take → another AI take of the same sign | 0.031 | variation inside the AI training data |

The AI takes sit **3× closer to their test recording than one real signer
sits to another**, and the four AI takes of a sign are near-copies. The AI
takes were almost certainly generated from the V5 dictionary recordings
themselves. Consequences:

- **New-sign accuracy and DTW measure "reproduces the reference recording",
  not "generalises to a new signer".** Report them as an upper bound, with
  this table attached.
- **There is no real-signer test for the 60 new signs yet.** The only fix is
  to record a few real people signing them, even 1–2 signers × 2 takes.
- **The AI training data has almost no variation.** The model can learn
  only one version of each new sign. The diversity ratio of 1.35 does not
  contradict this: see section 5.

---

## 5. The new signs come in a different motion "style"

| Clips | Speed | Jerk | Head motion |
| --- | --- | --- | --- |
| WLPSL training signers | 0.158 | 0.472 | 0.046 |
| WLPSL P5 | 0.160 | 0.464 | 0.042 |
| New: AI training takes | 0.037 | 0.053 | 0.009 |
| New: real V5 | 0.041 | 0.072 | 0.001 |

The dictionary-style clips move about **4× slower and are 7–9× smoother**
than the WLPSL recordings: calmer signing and cleaner tracking. One generator
serves both styles, so it carries WLPSL's livelier, noisier motion into the
new signs. That is where the new-sign speed (1.9×), jerk (2.8×) and diversity
(1.35×) ratios come from.

The 12× head-motion ratio is large only because its denominator is almost
zero: the V5 head is nearly still (0.001). The generated head motion (~0.016)
is still less than half of normal WLPSL head motion.

**Fix, in order of effort:**

1. Smooth new-sign output with the One-Euro filter already in
   `pose/smooth.py`.
2. Condition the generator on the source style (WLPSL vs dictionary), so
   it can produce each style on demand.

---

## 6. Per-sign results

Recognition accuracy of generated clips, from `per_gloss.csv`:

| | Weakest | Strongest | Never recognised |
| --- | --- | --- | --- |
| WLPSL (37) | FUTURE 0.00, DRINK 0.10, COME 0.25, DOCTOR 0.44, EARLY 0.44 | BROKEN, CLOUD, DOOR, READ: 1.00 | 1 (FUTURE) |
| New (60) | MORNING 0.33, NEAR 0.53, STUDENT 0.53, RAIN / TIME / TODAY 0.67 | WHAT, WHO, WITH, WORK and others: 1.00 | 0 |

- **NOW (S92)**, the weakest new sign in the data (its hand is visible in ~5%
  of frames in every AI take), is recognised 100% of the time. Its arm motion
  carries the sign. Its handshape is essentially unlearned, and no metric here
  checks handshape directly.
- **FUTURE and DRINK are the WLPSL signs to inspect first.** Render them with
  `scripts.compare_gif` before using them in a demo sentence.
- Per-sign numbers for new signs rest on **one** real test clip each.

---

## 7. Against GAN v2 (49 signs only)

| Metric | GAN v2 (README 2c) | GAN v3, WLPSL subset |
| --- | --- | --- |
| TSTR top-1 (real ceiling 0.41) | 0.29 (49-way) | 0.30 (109-way) |
| DTW error | 0.138 | 0.131 |
| Diversity vs real | 0.80 | 0.83 |
| Elbow angle W1 (degrees) | 20.8 | 18.9 |
| Speed vs real | 0.85 | 0.69 |
| Jerk vs real | 0.75 | 0.57 |
| Head motion vs real | 0.64 | 0.52 |
| Bone-length CV (real ≈ 0.19–0.21) | 0.386 | 0.353 |

**This is not a controlled comparison.** The GAN v2 checkpoint is not on this
machine, so it could not be re-scored. The data loader has also changed: hands
are now anchored to the wrist when undetected. The classification task is also
109-way instead of 49-way.

What it does support: **adding 60 signs did not cost accuracy or fidelity on
the original 49.** What it suggests: GAN v3 is somewhat **smoother and slower**
than v2 on WLPSL. That is plausible, because a third of its training clips now
come from the much calmer dictionary style. To make it a fair test, retrain
GAN v2 on the new loader and score both with `model.compare` in one run.

---

## 8. What can and cannot be claimed

**Can claim**

- One GAN generates all 109 signs.
- On the 37 testable WLPSL signs, generated clips teach a classifier 73% as
  well as real clips (TSTR 0.30 vs 0.41) on an unseen signer.
- Elbow and arm configuration is close to real (elbow range of motion
  0.95–0.98 of real).

**Cannot claim**

- That the 60 new signs generalise to real signers (section 4).
- That any output is readable by a Deaf signer. No metric here measures that;
  only a user study can.
- Ranking against GAN v2 (section 7).

**Known weaknesses**

- Limbs change length about 1.8× more than in real data (bone CV 0.35 vs
  0.19).
- Hands sit a little further from the wrist than in real data.
- WLPSL motion is under-energised (speed 0.69).
- New-sign motion is over-energised (speed 1.93).

---

## 9. GAN v4 versus GAN v3

```
python -m model.train_gan --iters 6000 --accel --mbstd --ms 1.0 --style --bone 3.0 \
    --labels dataset/sign_labels.csv dataset/sign_labels_ai.csv \
    --provenance dataset/ai_takes_provenance.csv --out checkpoints/gan_v4.pt
python -m model.evaluate_vocab --ckpt checkpoints/gan_v4.pt --out outputs/eval_vocab_v4
python -m scripts.compare_vocab_runs --runs outputs/eval_vocab outputs/eval_vocab_v4 --names gan_v3 gan_v4
```

v4 is v3 plus two changes aimed at the weaknesses in sections 5 and 8. Same
data, recipe, 6000 steps and seed.

1. **Style embedding** (`--style`). A WLPSL-vs-dictionary style vector is
   added to the generator input and as a projection term in the critic. Style
   is fixed per gloss, so in principle the gloss embedding already carries it.
   The shared vector lets "dictionary motion is calm" be learned from all 240
   dictionary clips at once, instead of from 4 near-identical clips per sign.
2. **Bone-length variation matching** (`--bone 3.0`). The generator matches
   the batch-average per-bone length variation of the real clips. The target
   is the real variation, not zero: 2D bone lengths change legitimately under
   foreshortening, which is why a constant-length penalty was rejected
   earlier. The weight was set by measurement. At 1.0 the bone gradient was
   ~6× smaller than the adversarial one; 3.0 makes it about half.

**Fairness.** Both runs use the same evaluation code, classifier seeds and
data. `scripts/compare_vocab_runs.py` asserts that every real-data reference
number is identical between the two runs, and it is. One training seed per
model.

### What it was built to fix

| Metric | Subset | v3 | v4 | Real | Change |
| --- | --- | --- | --- | --- | --- |
| Bone-length CV | WLPSL | 0.353 | **0.258** | 0.193 | excess over real cut by **60%** |
| Bone-length CV | new | 0.368 | **0.242** | 0.197 | excess over real cut by **74%** |
| Speed vs real | new | 1.93 | **1.42** | 1.0 | much closer, still too lively |
| Jerk vs real | new | 2.81 | **1.67** | 1.0 | much closer, still too lively |
| Head motion vs real | new | 12.3 | 9.8 | 1.0 | better; denominator still ~0 (§5) |
| Diversity vs real | new | 1.35 | 1.22 | 1.0 | closer |
| Speed vs real | WLPSL | 0.69 | 0.73 | 1.0 | **barely moved: not fixed** |
| Jerk vs real | WLPSL | 0.57 | 0.59 | 1.0 | **barely moved: not fixed** |

### What it must not have broken

| Metric | Subset | v3 | v4 | Reading |
| --- | --- | --- | --- | --- |
| TSTR top-1 | WLPSL | 0.296 ± 0.054 | 0.300 ± 0.008 | same |
| Recognition top-1 | WLPSL | 0.70 ± 0.04 | 0.71 ± 0.01 | same |
| DTW error, all joints | WLPSL | 0.131 [0.129, 0.133] | 0.131 [0.129, 0.134] | same |
| Elbow angle W1 (deg) | WLPSL | 18.9 | 19.6 | slightly worse |
| Wrist-to-hand gap (real 0.038) | WLPSL | 0.064 | 0.069 | slightly worse |
| Motion FID | WLPSL | 1197 | 1249 | slightly worse |
| TSTR top-1 | new | 0.84 ± 0.02 | 0.87 ± 0.03 | same to slightly better |
| DTW error, all joints | new | 0.083 [0.081, 0.086] | **0.077** [0.075, 0.079] | better, CIs do not overlap |
| Motion FID | new | 391 | **294** | better |

### Reading it honestly

- **The anatomy fix worked, and it is the largest effect here.** Limb-length
  variation fell most of the way to real on both subsets, without hurting
  recognition. This was v3's main anatomical weakness.
- **The style fix half-worked.** New signs are much calmer and closer to their
  real recordings on every fidelity metric. The DTW improvement is outside the
  confidence interval. But they are still ~1.4× too fast, and WLPSL signs are
  still too calm (0.73). A style flag alone does not undo the pull between two
  very different motion styles inside one small generator.
- **Small WLPSL regressions** (elbow +0.7°, wrist gap +0.005, FID +4%) are
  within what one training seed can move. Treat them as "no clear change",
  not as a cost.
- **The 28–12 win count is not the claim.** Many of those 40 rows differ in
  the third decimal place. The claim is the two tables above.
- **New-sign numbers keep the section 4 caveat.** They measure closeness to
  the reference recording the AI takes were made from.
- **One frame does not show it.** Middle frames of
  `outputs/gan_v3_vs_v4_{MOTHER,BOOK}.gif` do not make v4 visibly better;
  timing differs between samples. Watch the full GIFs before claiming a visual
  improvement.

**Still to fix:** WLPSL under-energy (try style-specific speed matching or
more critic weight on acceleration), and the remaining new-sign over-energy.
One-Euro smoothing (`pose/smooth.py`) on new-sign output is the cheap interim
fix.

**Training note.** The v4 run took 4 h 17 min of wall time for ~1 h 45 min
of compute. Three times it slowed ~25× for up to an hour while still burning
~5 cores, and it recovered when py-spy briefly paused the process. That points
to CPU threads spin-waiting on each other, but this was not confirmed. Before
the next long CPU run, try `OMP_WAIT_POLICY=PASSIVE` and `--threads 4`, and
keep the laptop on mains power.

## 10. Files

| File | Contents |
| --- | --- |
| `outputs/eval_vocab/metrics.csv` | Section 3 table, per subset, with real references |
| `outputs/eval_vocab/per_gloss.csv` | Accuracy and DTW for every tested sign |
| `outputs/eval_vocab/metrics.json` | All of the above, plus data check, data summary and protocol |
| `outputs/eval_vocab.log` | Evaluation console output |
| `outputs/train_gan_v3.log`, `outputs/train_history_gan_v3.json` | Training log and loss curve data |
| `outputs/gan_v3_{MOTHER,WHAT,BOOK}.gif` | Real versus generated, side by side |
| `checkpoints/gan_v3_it{1000..5000}.pt` | Training snapshots; not used for any number above |
| `outputs/eval_vocab_v4/` | The same three files for GAN v4 |
| `outputs/eval_vocab_compare.csv` | v3 vs v4, every metric per subset, with the closer-to-real model |
| `outputs/train_gan_v4.log`, `outputs/train_history_gan_v4.json` | v4 training log, including the bone-loss curve |
| `outputs/gan_v3_vs_v4_{MOTHER,BOOK}.gif` | Real, v3 and v4 side by side |
