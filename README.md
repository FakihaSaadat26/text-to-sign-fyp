# PSL Generator — Stage 1: Urdu text to PSL gloss

Final-year project. This repository currently implements **stage 1 (text to
gloss)** plus the **pose data preparation** that stages 2 to 4 will build on.

```
python -m eval.run_gloss_eval --split heldout     # evaluate the translator
python -m pose.convert_psl_pose --src PSL_Pose --out data/pose
python -m pose.quality_report --pose data/pose --out outputs
```

## The dataset

WLPSL (Naz, Salman, Ayub et al., *Computer Vision and Image Understanding* 260).
52 Urdu signs, 5 signers, 5 repetitions, 1279 sequences, skeleton only. Sign
labels come from Table 2 of that paper. Cite it, and check its licence before
publishing anything built on it.

## Read this before quoting any number

The evaluation results in `outputs/` are **development metrics, not research
results.** Three specific reasons, all of which must be stated in your report:

1. **The gold glosses are unverified.** `dataset/reference_sentences.csv` was
   authored from published descriptions of sign-language grammar, not by a
   fluent PSL signer. During development, seven gold entries were found to be
   wrong and corrected. A set that needed correcting once will need it again.
2. **The lexicon was built alongside the test set,** so vocabulary coverage is
   optimistic. Real input will contain words the 52-sign inventory does not have.
3. **The held-out split was not held out in practice.** Rules were iterated
   while the full set was visible. The 0.95 held-out exact match is therefore
   contaminated and should be treated as an upper bound.

None of this makes the system worthless — it makes the numbers provisional. The
fix is the same in all three cases: get an interpreter to build and verify a
fresh 300-sentence set, freeze 100 of it, and never look at those 100 until the
final evaluation. Until then, quote the numbers as "development set" and say why.

## Results as of this build

**Exact match is 1.000 on the development set. This is not a good result — it is a broken measurement.**

The reference sentences were authored by the developer, then corrected when they
disagreed with the system, then the rules were tuned until the disagreements
went away. A test set built that way cannot fail. The 1.000 tells you the
implementation does what its author intended; it tells you nothing about whether
the system translates Urdu into PSL.

What to do about it, in this order:

1. Have an interpreter write 300 sentences **without seeing the system output**.
2. Freeze 100 as held-out. Nobody opens them until the final evaluation.
3. Re-run. Expect a large drop. That drop is your real result.

Report the current number only as "development set, self-authored, n=60" with
this paragraph attached. An examiner who sees 1.000 unqualified will assume you
do not understand evaluation; one who sees it explained will assume the opposite.

## Architecture of stage 1

```
Urdu text
  -> urdu_norm.normalise      character folding, diacritic strip, digit unify
  -> urdu_norm.tokenise
  -> morphology.analyse       suffix stripping, postposition and auxiliary ID
  -> lexicon.lookup           exact -> stem -> variant cascade
  -> GlossToken list
  -> 9 ordered grammar rules
  -> gloss sequence + non-manual marker tags + duration hints
```

Nine rules, each an independent testable class:

| Rule | Does |
| --- | --- |
| r01 | Drops postpositions and copula/auxiliary verbs |
| r02 | Enforces verb-final order |
| r03 | Fronts a place noun as topic |
| r04 | Fronts time reference, converts tense into a time sign |
| r05 | Moves wh-words to the end |
| r06 | Moves negation after the verb |
| r07 | Expands numerals into NUM glosses |
| r08 | Attaches brow and headshake non-manual markers |
| r09 | Drops the addressee pronoun in imperatives — **retired**, see below |

Because rules are separable, `run_gloss_eval.py` produces an ablation table by
disabling each in turn. That table is the evidence that each rule earns its
place, and it belongs in the results chapter.

## Two findings worth putting in the report

**Urdu is structurally close to PSL.** Rule r02 (verb-final reordering) almost
never fires, because Urdu is already SOV. An English-source system needs heavy
reordering; an Urdu-source system does not. That is an argument for Urdu as the
input language, not merely a convenience.

**The dominant error source was morphology, not syntax.** The single largest
accuracy jump came from allowing one-letter verb roots during suffix stripping.
Urdu's most frequent verbs (آ come, جا go, دے give, لے take) have roots of one
or two letters, and a naive minimum-stem guard silently discards them.

## The generative model (stage 2, learned)

A gloss-conditioned motion CVAE trained on this dataset alone. It replaces the
database lookup: given a gloss id and a duration, it samples a pose sequence.

```
python -m model.train --epochs 300
python -m model.evaluate --ckpt checkpoints/cvae.pt
python -m pipeline.run --text "کل ڈاکٹر آئے گا" --engine generative
```

Trained signer-independent: P1-P4 train, P5 held out. 49 glosses, 533 training
clips, **about 11 clips per sign**. 2.1M parameters.

| Metric | Value | Reading |
| --- | --- | --- |
| Recon error per joint | 0.690 | in shoulder-width units, on the unseen signer |
| DTW, generated to real | 7.57 | report as a trend across versions, not an absolute |
| Jerk, real clips | 2.045 | — |
| Jerk, generated | 0.595 | **3.4x smoother than real motion** |
| Classifier acc, train (real) | 0.996 | — |
| Classifier acc, held-out signer (real) | 0.296 | the ceiling |
| Classifier acc, generated | 0.551 | — |
| Chance | 0.020 | 49 classes |

### Three findings, and none of them is "it works"

**1. The generator over-smooths, badly.** Generated motion has 3.4x less jerk
than real signing. A VAE decoder trained with a reconstruction loss on 11
examples per class learns the average trajectory and discards the sharp
accelerations at the start and end of a stroke. Those accelerations are not
noise; in sign languages they carry stress and can distinguish signs. You can
see it directly by comparing the lexicon and generative GIFs of the same
sentence: the generated signer's hands travel a shorter distance.

**2. Generated clips score HIGHER than real held-out clips, and that is a
warning, not a win.** The classifier recognises generated signs 55% of the time
but real clips from the unseen signer only 30% of the time. This does not mean
generation beats reality. The generator and the classifier were trained on the
same four signers, so generated motion sits inside the training distribution
while a genuinely new signer sits outside it. The ratio above 1 is measuring
shared signer bias. Any paper reporting a recognisability ratio without this
control is reporting an artefact — say so explicitly in your evaluation chapter.

**3. Cross-signer generalisation is the real bottleneck, not generation.** A
classifier at 0.996 on training signers and 0.296 on a held-out signer is the
dominant problem in this dataset. Until that gap closes, no generative metric
computed on it can be trusted. Closing it is a more valuable contribution than
improving the VAE.

### What the model buys you that a lookup table does not

- **Sampling.** A sign repeated in a sentence is not the identical clip replayed.
- **Duration control** without resampling artefacts.
- **Latent-space stitching.** `model/generate.py` interpolates between signs in
  latent space rather than blending joint positions. Linear blending of raw
  coordinates ignores limb length and drifts the elbow; a latent path decodes
  only poses the model considers plausible. This is the direct answer to your
  stitching problem and is the part worth writing up.

### Honest recommendation

Keep both engines. Use the lexicon for fidelity and the generative model for
transitions, and report the comparison. With 11 clips per sign, a generative
model that matched retrieval on fidelity would be a surprising result; what you
have instead is a real, measurable trade-off, which is a better story than an
unqualified win.

## Stage 2b — face/elbow-weighted CVAE v2 versus a GAN

```
python -m model.train --epochs 300 --joints refined --weighted --select final --out checkpoints/cvae_v2.pt
python -m model.train_gan --iters 3000 --out checkpoints/gan.pt
python -m model.compare --ckpts checkpoints/cvae.pt checkpoints/cvae_v2.pt checkpoints/gan.pt --names cvae_v1 cvae_v2 gan
python -m scripts.compare_gif --gloss BOOK --ckpts checkpoints/cvae.pt checkpoints/cvae_v2.pt checkpoints/gan.pt --names "CVAE v1" "CVAE v2" GAN
python -m pipeline.run --text "کل ڈاکٹر آئے گا" --engine generative --ckpt checkpoints/gan.pt
```

**What changed.** Both new models use a refined 61-joint set (face, shoulders,
elbows, wrists, hips, hands; legs dropped) with a group-balanced loss: face 20%,
elbows 15%, wrists 15%, hands 40%, torso 10%. All 11 face landmarks the data has
are used — WLPSL has no face mesh, so this is head pose and mouth corners, not
eyebrows. The GAN is a conditional WGAN-GP whose generator is layer-for-layer
the CVAE decoder; only the objective differs. Neither model selects a
checkpoint on the held-out signer.

**Data finding: body-landmark depth is noise.** For every pose landmark, z
jitters more frame-to-frame (~1.18) than it moves within a clip (~0.96). The v2
models ignore body z and all comparison metrics are image-plane only. This also
inflates real-clip jerk, so v1's "3.4x smoother than real" figure above is
partly an artefact of noisy depth; in 2D the ratio is 0.46 (about 2.2x).

**Results** (`outputs/model_comparison.csv`; held-out signer P5, 5 samples per
test clip, 3 classifier seeds, one training seed per model):

| Metric | better | CVAE v1 | CVAE v2 | GAN | real |
| --- | --- | --- | --- | --- | --- |
| DTW error, all joints | low | 0.144 | 0.152 | **0.142** | — |
| DTW best-of-5 (coverage) | low | **0.134** | 0.144 | 0.137 | — |
| Motion FID | low | **845** | 872 | 1742 | 990 (train vs test) |
| Classifier acc, generated | high | 0.48 | **0.55** | 0.31 | 0.41 |
| TSTR acc (train on generated, test on real) | high | 0.19 | **0.24** | 0.17 | 0.41 |
| Diversity vs real | 1.0 | **0.78** | 0.73 | 0.61 | 1.0 |
| Jerk vs real | 1.0 | **0.46** | 0.23 | 0.33 | 1.0 |
| Speed vs real | 1.0 | **0.62** | 0.45 | 0.46 | 1.0 |
| Elbow angle W1 (deg) | low | **20.8** | 24.9 | 27.2 | 0 |
| Face motion vs real | 1.0 | **0.36** | 0.34 | 0.29 | 1.0 |
| Wrist-hand attachment | ≈ real | 0.108 | **0.085** | 0.072 | 0.082 |

**Reading it honestly.**

1. **The GAN did not fix over-smoothing.** Its motion is as slow as CVAE v2's
   and less diverse than either CVAE, which is the small-data GAN failure mode
   (partial mode collapse). Its FID is double the CVAEs'. Its one win, overall
   DTW, comes from the hands and wrists; it is clearly worse on elbows and
   torso. After 3000 generator steps on CPU the critic's Wasserstein estimate
   was still falling (202 → 69), so the GAN is undertrained, not converged.
2. **CVAE v2 is the most recognisable model** — best TSTR (0.24 vs 0.19, outside
   the classifier spread of ±0.02) and best real-classifier accuracy — and it
   fixed hand attachment. But it is smoother than v1: moving loss weight from
   the hands to face and elbows let finger and wrist motion average out.
3. **Up-weighting face and elbows did not improve face or elbow fidelity.**
   Face DTW is identical across models, and elbow metrics are best in v1. With
   ~11 clips per sign, loss weighting cannot add information the data lacks.
4. **Hands floated off the arm** in the first v2 run: the up-weighted body
   wrist and the separately predicted hand-model wrist drifted apart. A
   wrist-attachment loss (CVAE) and critic feature (GAN) fixed it. That is why
   `wrist_attach` is in the metric suite.
5. The DTW confidence intervals bootstrap over generated samples, which are
   correlated (5 per test clip), so they are optimistic. Differences in the
   second decimal place between models should not be read as a ranking.

## Stage 2c — GAN v2: the GAN that beats the CVAE

Full write-up: [docs/GAN_TRAINING.md](docs/GAN_TRAINING.md).

```
python -m model.train_gan --iters 6000 --accel --mbstd --ms 1.0 --out checkpoints/gan_v2.pt --history outputs/train_history_gan_v2.json
python -m model.compare --ckpts checkpoints/cvae.pt checkpoints/cvae_v2.pt checkpoints/gan.pt checkpoints/gan_v2.pt --names cvae_v1 cvae_v2 gan gan_v2
python -m scripts.plot_gan_results
```

Same generator as the CVAE decoder, same 61 joints (all 11 face landmarks,
elbows, wrists, shoulders, hips, all 42 hand joints), same held-out signer.
Three changes aimed at GAN v1's measured failures: the critic sees
accelerations (over-smoothing), a minibatch-std feature plus a mode-seeking
loss (mode collapse), and 6000 instead of 3000 steps.

| Metric | better | CVAE v1 | CVAE v2 | GAN v1 | GAN v2 | real |
| --- | --- | --- | --- | --- | --- | --- |
| DTW error | low | 0.144 | 0.152 | 0.142 | **0.138** | — |
| Motion FID | low | 845 | 872 | 1742 | **807** | 990 |
| TSTR acc | high | 0.19 | 0.24 | 0.17 | **0.29** | 0.41 |
| Diversity vs real | 1.0 | 0.78 | 0.73 | 0.61 | **0.80** | 1.0 |
| Jerk vs real | 1.0 | 0.46 | 0.23 | 0.33 | **0.75** | 1.0 |
| Speed vs real | 1.0 | 0.62 | 0.45 | 0.46 | **0.85** | 1.0 |
| Face motion vs real | 1.0 | 0.36 | 0.34 | 0.29 | **0.64** | 1.0 |
| Elbow angle W1 (deg) | low | 20.8 | 24.9 | 27.2 | **20.8** | 0 |
| Bone-length CV | ≈ real | **0.212** | 0.215 | 0.286 | 0.386 | 0.205 |
| Wrist-hand gap | ≈ real | 0.108 | **0.085** | 0.072 | 0.140 | 0.082 |

GAN v2 is best on 16 of 19 metrics and largely fixes over-smoothing. Its
weakness is anatomy: limbs stretch and the hand drifts off the arm, which a
bone-length term or bone-space post-processing should fix. One seed per model;
see the doc for caveats (shared-signer bias in classifier accuracy).

## Stage 3 — stitching and smoothing

```
python -m scripts.compare_stitching
python -m pipeline.run --text "..." --stitch bonespace --smooth one_euro
```

Four assembly methods, compared on all 60 reference sentences against the
statistics of real isolated clips:

| Method | Smoothing | Transition bone CV | Jerk | Hand travel |
| --- | --- | --- | --- | --- |
| concat | none | — | 1.213 | 191.5 |
| crossfade | none | 0.1265 | 1.030 | 191.5 |
| **bonespace** | none | **0.0712** | 1.067 | 193.2 |
| crossfade | one_euro | 0.1253 | 0.765 | 153.6 |
| **bonespace** | **one_euro** | **0.0628** | 0.792 | 155.4 |
| *real isolated clips* | — | *0.1667* | *1.278* | — |

### The headline result

**Bone-space interpolation reduces limb stretching in transitions by 44%**
against coordinate cross-fading (0.0712 vs 0.1265). Blending joint COORDINATES
averages two wrist positions without regard for the forearm's fixed length, so
the limb visibly shortens mid-transition and springs back. Bone-space
interpolation SLERPs bone directions and holds lengths constant, so limbs
cannot stretch by construction. Transitions also follow a minimum-jerk timing
curve rather than a linear ramp, reproducing the bell-shaped velocity profile
of human reaching, and transition length scales with how far the pose must
travel.

### The filter defaults were tuned, not guessed

The textbook One-Euro default (min_cutoff=1.0) removes about **80% of hand
travel** on this data — it flattens signing into unreadable mush. Tuned to 20.0,
the filter retains ~80% of real jerk and ~82% of real hand travel. **Report
this.** It is a concrete example of a published default being wrong for a
specific domain, and the sweep is one figure.

### Two honest caveats

There is no ground-truth continuous PSL to compare against, because the dataset
contains only isolated signs. Every metric here is intrinsic (does the motion
obey the constraints a real body obeys) or relative (how do transitions compare
with real signing). None proves the output is readable — only a signer can
judge that.

The transition-jerk ratio of ~0.09 says transitions are far smoother than the
signs themselves. That partly reflects real clips carrying tracking noise that
synthetic transitions do not, so the metric is confounded. Do not report it as
evidence of quality without that caveat.

## What the 52-sign inventory cannot express

This is the most important constraint on the whole project, and it is a property
of the sign set, not of the software:

| Missing | Consequence |
| --- | --- |
| First and third person pronouns | Only YOU exists. No sentence can have an "I" or "he/she" subject |
| Any negative sign | Negation survives only as a headshake, which this dataset cannot render |
| Question words | No WHAT, WHERE, WHEN, WHO. Questions are brow-marked only |
| Numerals | Digits must be fingerspelled |
| Past time reference | FUTURE exists (S33) but nothing for past. Past tense is dropped |

Three further signs have no usable clip at all because of missing hand data, so
the working lexicon is **49 glosses, not 52**: BABY (S7), BANK (S8), CHILDREN (S14).

r09 was retired for this inventory. YOU is the only pronoun sign, and with no
spatial indexing implemented, dropping the addressee loses information that
cannot be recovered. It remains in the repo and is reported as an ablation.

## Known limitations

- No face landmarks in the pose data, so non-manual markers are emitted as tags
  but cannot yet be rendered.
- `میں` is both "I" and the postposition "in"; disambiguated by position, which
  a real parser would do better.
- `کل` means both yesterday and tomorrow; disambiguated by the auxiliary tense.
- Imperative detection is heuristic, not parsed.
- 49 usable glosses. Everything outside them is fingerspelled.
- Stage 3 is naive cross-fade concatenation, not real stitching. Linear blending of joint positions ignores limb length, so elbows drift during transitions.
