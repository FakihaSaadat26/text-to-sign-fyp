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

**Extended vocabulary (S53–S112).** 60 further signs recorded by the same
five signers (P1–P5), five takes each, 1,500 sequences, same keypoint format.
Raw keypoints go in `data/raw/PSL_Pose/` (git-ignored); convert into
`data/pose/`. Labels for all **112 signs** are in `dataset/sign_labels.csv`.
In total: 2,779 sequences.

**Known data defect: the 60 extended signs are stretched vertically.** Raw
keypoints are normalised separately by image width and height, and the
extended signs appear to come from widescreen video. Body widths agree between
the two sets, but the median torso height is 2.1–2.5 shoulder widths in S53–S112
against 1.2–1.4 in S1–S52, for every signer (about 1.78×, i.e. 16/9). In
addition, about 4% of S1–S52 frames have no detected body and collapsed to a
point. Both are fixed in `data/pose_ar/`, built with:

```
python -m pose.convert_psl_pose --src data/raw/PSL_Pose --aspect 16:9 --merge data/pose --out data/pose_ar
```

Every current checkpoint, including v6b, was trained on the old `data/pose/`.
See [EVALUATION.md](EVALUATION.md), section 5.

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

## Stage 2 — gloss-conditioned motion GAN

A WGAN-GP generator that, given a gloss id and a duration, samples a pose
sequence (48 frames, refined joint set). Trained signer-independent on the
full 112-sign, five-signer dataset: **P1–P4 train, P5 held out.**

```
# v6b, the current model; ~4.3 h on 4 CPU threads. Add --resume after an interruption.
python -m model.train_gan --iters 12000 --accel --mbstd --ms 1.0 --bone 3 --aug-raw --out checkpoints/gan_v6b.pt --history outputs/train_history_gan_v6b.json
python -m model.compare --ckpts checkpoints/gan.pt checkpoints/gan_v6.pt checkpoints/gan_v6b.pt --names v5 v6_b1 v6b_b3 --out outputs/compare_v6
python -m pipeline.run --text "میں کل ڈاکٹر کے پاس جاؤں گا" --engine generative --ckpt checkpoints/gan_v6b.pt
```

| | |
| --- | --- |
| Sequences after filtering | 2,544 of 2,779 |
| Train / test clips | 2,026 (P1–P4) / 518 (P5) |
| Glosses | 112 |
| Clips per gloss (train) | ~18 |

Clip filter: the better-tracked hand must be detected in at least 40% of
frames (`model/data.py`). Many signs are one-handed and the other hand is
often out of frame, so requiring both hands would discard most of them.

**Results** (held-out signer P5, 5 samples per test clip; full table and
reading in [EVALUATION.md](EVALUATION.md)):

| Metric | v5 | v6b (current) | Real P5 |
| --- | --- | --- | --- |
| Classifier top-1 / top-5 on generated | 0.419 / 0.782 | 0.564 / 0.872 | 0.539 / 0.838 |
| FMD (realism; no measurable change) | 1943 | 1949 | 2098 (signer-gap floor) |
| DTW error (shoulder widths) | 0.205 | 0.212 | — |
| Diversity / jerk ratio | 0.79 / 0.85 | 0.90 / 1.02 | 1.0 / 1.0 |
| Bone-length CV / wrist gap | 0.344 / 0.088 | 0.266 / 0.080 | 0.207 / 0.038 |

Accuracy above the real-P5 figure does not mean better than real signing: the
generator and the classifier share the same training signers. Each model was
trained with one seed.

Chance is 0.009 (112 classes). Previous results (49 WLPSL signs plus the
AI-generated extended set) were removed; they are in git history.

Training notes: GAN critic sees accelerations (`--accel`) and a minibatch-std
feature (`--mbstd`) against over-smoothing and mode collapse; `--ms` is the
mode-seeking regulariser; `--bone` matches real bone-length variation;
`--aug-raw` augments in physical units before standardising. Hyperparameters
are chosen on the training signers only, with `scripts.pilot_gan`. The
final EMA generator is kept: there is no held-out loss to select on, and
selecting on a P5 metric would tune on the test signer. For long CPU runs set
`OMP_WAIT_POLICY=PASSIVE`.

## Stage 3 — stitching and smoothing

```
python -m scripts.compare_stitching
python -m pipeline.run --text "..." --stitch bonespace --smooth one_euro
```

Four assembly methods, compared on all 60 reference sentences against the
statistics of real isolated clips. *Numbers below are from the earlier
52-sign lexicon; re-run `scripts.compare_stitching` on the rebuilt lexicon.*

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
   stretching) are shortened back, and the hand moves with them. This currently
   affects about half of all arm segments in the demo sentences (v5 and v6b
   alike), because the fixed lengths come from S1–S52 and the extended signs
   are vertically stretched (see "The dataset").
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
- **Fingers are only as good as the hand data.** In many new signs the
  non-dominant hand is rarely detected, and a never-detected hand collapses to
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
python -m pytest -q tests
python -m pipeline.run --text "میں کل ڈاکٹر کے پاس جاؤں گا" --engine generative --ckpt checkpoints/gan_v6b.pt
```

All 60 new signs are reachable from Urdu text: 90 new surface forms in
`scripts/build_vocabulary.py` (`LOOKUP_NEW`), marked `verified=AUTHOR` in
`dataset/vocabulary.csv` so they are never confused with the paper's 52.
The original 77 entries are unchanged, and the 60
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
- 112 glosses (52 WLPSL + 60 extended). Everything outside them is
  fingerspelled.
- Stage 3 is naive cross-fade concatenation, not real stitching. Linear blending of joint positions ignores limb length, so elbows drift during transitions.
