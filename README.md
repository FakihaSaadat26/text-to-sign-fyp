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

**Extended vocabulary (S53–S112).** 60 further signs, five takes each under
pseudo-signer P99: four AI-generated takes for training and one real
dictionary recording for testing. Labels in `dataset/sign_labels_ai.csv`,
per-take source and split in `dataset/ai_takes_provenance.csv`. Together with
the 49 usable WLPSL signs this gives **109 glosses**. See stage 2d.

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
| r06 | Signs NO after the predicate (dropped it before the extended vocabulary) |
| r07 | Expands numerals into NUM glosses |
| r08 | Attaches brow and headshake non-manual markers |
| r09 | Drops the addressee pronoun in imperatives — **off by default**, see below |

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

## Stage 2d — GAN v3: the full 109-sign vocabulary

Full metrics and their reading: [EVALUATION.md](EVALUATION.md).

```
python -m pose.convert_psl_pose --src ../PSL_Pose --out data/pose --workers 8
python -m model.train_gan --iters 6000 --accel --mbstd --ms 1.0 \
    --labels dataset/sign_labels.csv dataset/sign_labels_ai.csv \
    --provenance dataset/ai_takes_provenance.csv \
    --out checkpoints/gan_v3.pt --history outputs/train_history_gan_v3.json
python -m model.evaluate_vocab --ckpt checkpoints/gan_v3.pt
```

**The extended vocabulary.** `PSL_Pose` now also holds 60 new signs, S53–S112
(`dataset/sign_labels_ai.csv`): pronouns (I, WE, HE-SHE), question words (WHAT,
WHEN, WHO, HOW), NO, time words (TODAY, NOW, MORNING, EVENING), family, places,
food and common verbs. They fill most of the gaps listed under "What the
52-sign inventory cannot express" below. All are under one pseudo-signer, P99,
five takes each: **V1–V4 are AI-generated, V5 is a real dictionary recording**
(`dataset/ai_takes_provenance.csv`).

**Split.** WLPSL as before (P1–P4 train, P5 held out). New signs train on
their four AI takes and are tested on their one real take. GAN v3 is the GAN
v2 recipe unchanged, trained on all 109 glosses at once: 773 training clips
(533 recorded, 240 AI), 219 test clips (159 P5, 60 real dictionary takes).

**Data problems found and fixed on the way in** (`model/data.py`):

1. **Hands are mostly undetected in the new clips** — the better hand is
   missing in ~74% of frames (median), in the AI takes and the real
   recordings alike. At rest the hands sit below the camera frame. The WLPSL
   filter (both hands present in ≥60% of frames) rejected all 300 new clips,
   so they get their own rule: the better-tracked hand present in ≥5% of
   frames. All 300 pass.
2. **Undetected hands floated off the arm.** Interpolation froze a missing
   hand at its nearest detected pose while the arm moved on. Undetected hand
   frames are now moved onto the body-model wrist, keeping their shape. This
   applies to WLPSL clips too, so stage 2d WLPSL numbers are not strictly
   comparable with the 2b/2c tables above.
3. **NOW (S92) is the weakest sign**: the hand is visible in only ~5% of
   frames in all four AI takes. It is trained, and flagged in the evaluation.

**Read the new-sign numbers carefully.** The generator learns those signs
from AI-generated motion only; the one real take per sign is the only check
against real signing, so per-sign results for them rest on one example.

**Results** (`outputs/eval_vocab/`; chance = 0.009 with 109 classes; 5
samples per test clip, 3 classifier seeds, one training seed):

| Metric | better | WLPSL: GAN v3 | WLPSL: real | New: GAN v3 | New: real |
| --- | --- | --- | --- | --- | --- |
| TSTR top-1 | high | **0.30** | 0.41 | 0.84 | 0.97 |
| Recognition top-1 | high | 0.70 | 0.41 | 0.91 | 0.97 |
| DTW error, all joints | low | 0.131 | — | 0.083 | — |
| Diversity vs real | 1.0 | 0.83 | 1.0 | 1.35 | 1.0 |
| Speed vs real | 1.0 | 0.69 | 1.0 | 1.93 | 1.0 |
| Jerk vs real | 1.0 | 0.57 | 1.0 | 2.81 | 1.0 |
| Elbow angle W1 (deg) | low | 18.9 | 0 | 5.3 | 0 |
| Bone-length CV | ≈ real | 0.353 | 0.193 | 0.368 | 0.197 |
| Wrist-hand gap | ≈ real | 0.064 | 0.038 | 0.055 | 0.031 |

**Reading it honestly.**

1. **Adding 60 signs did not cost the original ones.** On the 37 testable
   WLPSL signs, TSTR is 0.30 against a 0.41 ceiling: GAN v2 managed 0.29 on
   a 49-way task, GAN v3 matches it on a 109-way task. Not a controlled
   comparison (no v2 checkpoint here; the loader changed). EVALUATION.md §7.
2. **The new-sign test is not independent.** AI takes sit 3× closer to their
   real V5 recording (DTW 0.046) than one real signer sits to another
   (0.138). They were almost certainly generated from V5 itself. Read 0.84 /
   0.91 as "reproduces the reference recording", an upper bound, until real
   signers record these signs. EVALUATION.md §4.
3. **Two motion styles, one generator.** The dictionary-style clips move ~4×
   slower and ~8× smoother than WLPSL. GAN v3 is too calm on WLPSL (speed
   0.69) and too lively on the new signs (1.93). Style conditioning or
   One-Euro smoothing of new-sign output is the next fix. EVALUATION.md §5.
4. Recognition above real (0.70 vs 0.41) is shared-signer bias, as in 2b.
   Never quote it without TSTR beside it.
5. Weakest signs: FUTURE (0.00) and DRINK (0.10) in WLPSL; MORNING (0.33) in
   the new set. NOW is recognised despite its sparse hand data.

## Stage 2e — GAN v4: style embedding and limb-length matching

Full comparison: [EVALUATION.md §9](EVALUATION.md#9-gan-v4-versus-gan-v3).
**v4 is the recommended checkpoint.**

```
python -m model.train_gan --iters 6000 --accel --mbstd --ms 1.0 --style --bone 3.0 \
    --labels dataset/sign_labels.csv dataset/sign_labels_ai.csv \
    --provenance dataset/ai_takes_provenance.csv \
    --out checkpoints/gan_v4.pt --history outputs/train_history_gan_v4.json
python -m model.evaluate_vocab --ckpt checkpoints/gan_v4.pt --out outputs/eval_vocab_v4
python -m scripts.compare_vocab_runs --runs outputs/eval_vocab outputs/eval_vocab_v4 --names gan_v3 gan_v4
python -m pipeline.run --text "میں کل ڈاکٹر کے پاس جاؤں گا" --engine generative --ckpt checkpoints/gan_v4.pt
```

GAN v3 plus two opt-in changes, aimed at the two weaknesses its evaluation
measured:

- **`--style`**: a recording-style embedding (WLPSL vs dictionary) shared
  across glosses, in the generator and as a critic projection.
- **`--bone W`**: the generator matches the real clips' bone-length
  variation. The target is real variation, not zero, because of
  foreshortening (the reason a constant-length penalty was rejected earlier).

| Metric | Subset | v3 | v4 | Real |
| --- | --- | --- | --- | --- |
| Bone-length CV | WLPSL | 0.353 | **0.258** | 0.193 |
| Bone-length CV | new | 0.368 | **0.242** | 0.197 |
| Speed vs real | new | 1.93 | **1.42** | 1.0 |
| Jerk vs real | new | 2.81 | **1.67** | 1.0 |
| Speed vs real | WLPSL | 0.69 | 0.73 | 1.0 |
| TSTR top-1 | WLPSL | 0.296 | 0.300 | 0.41 |
| DTW error | new | 0.083 | **0.077** | — |

1. **Limb stretching cut by 60–74%** (excess over real) on both subsets,
   with recognition unchanged.
2. **New signs much calmer** and closer to their real recordings, but still
   ~1.4× too fast.
3. **WLPSL signs are still too calm (0.73).** Not fixed.
4. One training seed per model. The 28-of-40 metric win count includes
   many third-decimal differences, so quote the table, not the count.

**CPU training stalls.** The v4 run slowed ~25× three times, for up to an hour
each, while still using ~5 cores. This is probably threads spin-waiting
(unconfirmed). For long CPU runs, try `OMP_WAIT_POLICY=PASSIVE` and
`--threads 4`, and stay on mains power.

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

## Stage 4 — 3D avatar (steps 1–2: motion export and mannequin viewer)

```
python -m scripts.export_motion --demo                    # 10 demo sentences -> outputs/avatar/motion.json
python -m scripts.export_motion --text "میں دودھ نہیں پیتا" --out outputs/avatar/mine.json
python -m scripts.build_avatar                            # -> outputs/avatar/psl_avatar.html
```

Open `outputs/avatar/psl_avatar.html` by double-clicking it. It is one
self-contained file with three.js (r128, MIT, vendored in `avatar/vendor/`)
and the motion inlined, so it needs no server and no internet: safe for a
defence room. "Load motion…" (or drag and drop) plays any other exported JSON.
URL options open a fixed moment, e.g. `psl_avatar.html#s=3&cam=three&f=190`
(sentence, camera `front|three|side`, frame).

**What it shows.** A 3D mannequin driven directly by the 75 keypoints:
- head oriented from nose and ears, with the eye and mouth points visible
- torso spanning shoulders and hips
- jointed arms
- both hands with all 21 joints (left and right colour-coded, toggleable)

Alongside it: the Urdu sentence, the English, the gloss strip with the current
sign highlighted, and the non-manual markers (brow, headshake) as text. Controls:
play/pause, speed 0.25–1.5×, scrubber, frame stepping (arrow keys), camera
presets, and drag to orbit.

**Depth recovery** (`scripts/export_motion.py`, tested in
`tests/test_export_motion.py`). Body depth in the data is noise, so 3D is
rebuilt from geometry:
1. **Arm lengths** are fixed at their real-data values (upper 0.885, forearm
   0.855 shoulder widths, 98th percentile of real projected length). A
   segment whose 2D projection is shorter is placed at depth
   `sqrt(L² − d²)` toward the camera.
2. **Stretched segments** (2D longer than the real length, i.e. leftover GAN
   stretching) are shortened back, and the hand moves with them: 36–60 frames
   per demo sentence.
3. **A rest prior** keeps an arm in the body plane while its wrist is at hip
   height. From one view, a hanging arm and a forward-reaching arm can
   project identically.
4. **Face** points get fixed anatomical depths. **Hands** keep their own
   (usable) depth.

Arm segments have constant 3D length by construction.

**Limitations, in order of how much they matter:**
- **It is a mannequin, not a character.** Bones are placed from positions,
  not driven by a rig, so there is no skin deformation. A rigged VRM
  character is step 6.
- **Fingers are only as good as the hand data.** Many new signs have sparse
  hand detection (EVALUATION.md §5), and a never-detected hand collapses to
  a point and is hidden.
- **Non-manual markers are captions only.** The face points move, but brow
  raise and headshake are not animated.
- **Depth is a heuristic.** The forward-or-backward ambiguity is resolved by
  assuming signing happens in front of the body, which is usually true.
- **The neck looks long**, because MediaPipe's face points sit high above the
  shoulders. Kept as data, not hidden.
- **No live text box yet.** Translation runs in Python, so sentences are
  exported ahead of time. A small local server is step 5, as is saving video.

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

**Update — the extended vocabulary closes most of these gaps, in both stages:**
I, WE and HE-SHE (pronouns), NO (negation), WHAT, WHEN, WHO and HOW
(questions), and TODAY, NOW, MORNING and EVENING (time). Still missing:
numerals, a past-time sign, WHERE and WHY. See "Stage 1 with the extended
vocabulary" below.

r09 stays off by default. The new pronouns remove one reason it was retired
(YOU was the only pronoun), but not the other: there is still no spatial
indexing or eye gaze to show who is addressed, so dropping YOU loses
information the avatar cannot recover. Its imperative detection has been
fixed (it used to delete YOU from declaratives such as تم کتاب پڑھتے ہو),
and it can be enabled with
`Translator(enabled_rules={"r09_imperative_subject_drop"})` once an
interpreter confirms PSL drops the pronoun.

## Stage 1 with the extended vocabulary

```
python -m scripts.build_vocabulary          # regenerates dataset/vocabulary.csv
python -m pytest -q tests                   # 30 tests, 20 for the new signs
python -m pipeline.run --text "میں کل ڈاکٹر کے پاس جاؤں گا" --engine generative --ckpt checkpoints/gan_v3.pt
```

All 60 new signs are reachable from Urdu text: 90 new surface forms in
`scripts/build_vocabulary.py` (`LOOKUP_NEW`), marked `verified=AI_SET` in
`dataset/vocabulary.csv` so they are never confused with the paper's 52.
The original 77 entries and `sign_labels.csv` are unchanged, and the 60
reference sentences still score 1.000 (none of them uses a new word, so
this is a regression check, not new evidence).

| Urdu | Gloss |
| --- | --- |
| میں کل ڈاکٹر کے پاس جاؤں گا | TOMORROW I DOCTOR GO |
| ہم آج بازار جائیں گے | TODAY MARKET WE GO |
| میں دودھ نہیں پیتا | I MILK DRINK NO (+ headshake) |
| تم کیا کھاتے ہو؟ | YOU EAT WHAT (+ brow down) |
| مجھے کتاب دو | I BOOK GIVE |
| میں والد کے ساتھ مسجد گیا | MOSQUE I FATHER WITH GO |
| کل میں ہسپتال گیا تھا | HOSPITAL I GO |

**Collisions the new signs introduced, and how each is resolved** (all in
`text2gloss/translate.py` and `morphology.py`, each pinned by a test in
`tests/test_extended_vocab.py`):

| Collision | Resolution |
| --- | --- |
| دینا is GIVE and also the light verb in دستک دینا | Absorbed only after a compound host (`LIGHT_VERB_HOSTS`: KNOCK, ALLOW, WORK, HELP…); otherwise GIVE |
| کیا is WHAT and also "did" | Clause-final کیا with no question mark is "did" |
| کے ساتھ was dropped as a postposition | Now signed as WITH |
| گیا is GO and also aspect (ہو گیا, سو گیا) | After a verb or auxiliary it only marks past tense; چلا گیا is GO |
| کل is yesterday or tomorrow | Past tense (auxiliary, نے, گیا, -یا verb) drops it; there is no YESTERDAY sign, and TOMORROW would invert the meaning |
| طالب علم is two words | Joined before lookup |
| چلا is "walked" (WALK) and the root of چلانا (TURN-ON) | چلا alone is WALK; چلاؤ / چلاتا stay TURN-ON |

**Still open:** کھانا is both "eat" and "food" (میں نے کھانا کھایا → EAT EAT);
آئے is both honorific past and subjunctive, so کل والد آئے is read as
future; بس is read as BUS, never "enough"; یہ ("this") is signed as HE-SHE
(pointing) and needs an interpreter's check. All 90 new surface forms are
authored by the developer and unverified.

**There is no evaluation set for the new signs yet.** The examples above are
the system's intended output, not interpreter-verified PSL. Step 3 of the
roadmap (an interpreter writes ~100 sentences mixing old and new signs,
without seeing system output) is what turns this into a result.

## Known limitations

- No face landmarks in the pose data, so non-manual markers are emitted as tags
  but cannot yet be rendered.
- `میں` is both "I" and the postposition "in"; disambiguated by position, which
  a real parser would do better.
- `کل` means both yesterday and tomorrow; disambiguated by tense (auxiliary,
  ergative نے, or a perfective verb). In the past reading it is dropped, as
  there is no YESTERDAY sign.
- Imperative detection is heuristic, not parsed: last verb ending plus no
  auxiliary.
- 109 usable glosses (49 WLPSL + 60 extended). Everything outside them is
  fingerspelled.
- The default `--engine lexicon` path (`pose/build_lexicon.py`) still covers
  only the WLPSL signs; use `--engine generative --ckpt checkpoints/gan_v3.pt`
  for sentences with the new signs.
- Stage 3 is naive cross-fade concatenation, not real stitching. Linear blending of joint positions ignores limb length, so elbows drift during transitions.
