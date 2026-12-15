# PSL Generator — Urdu text to Pakistan Sign Language

Final-year project in four stages: Urdu text to PSL gloss, gloss to motion
(GAN), stitching signs into sentences, and a 3D avatar viewer.

```
python -m eval.run_gloss_eval --split heldout     # evaluate the translator
python -m pose.convert_psl_pose --src data/raw/PSL_Pose --aspect 16:9 --merge data/pose --out data/pose_ar
python -m pose.quality_report --pose data/pose_ar --out outputs
```

## Setup

Developed on Windows with Python 3.14 (CPU only).

1. `pip install -r requirements.txt`
2. Check it works:

```
python -m pytest -q
python -m pipeline.run --text "میں کل ڈاکٹر کے پاس جاؤں گا" --engine generative
```

This writes `outputs/demo.gif`. The final v7 models (`checkpoints/`) and the
sign lexicon (`data/lexicon/`) are in git, so the demos work straight after
cloning. To build the avatar, run `python -m scripts.export_motion --demo` and
`python -m scripts.build_avatar`, then open `outputs/avatar/psl_avatar.html` in
a browser.

To retrain or evaluate, you also need the corrected dataset, `data/pose_ar/`
(317 MB, not in git). Get `psl_handover.zip` from a team member and extract it
into the repository root. If Windows reports a
`UnicodeEncodeError`, set `PYTHONUTF8=1` first (PowerShell: `$env:PYTHONUTF8=1`).
The data files store Windows-style paths, so macOS and Linux need them converted.

## The dataset

WLPSL (Naz, Salman, Ayub et al., *Computer Vision and Image Understanding* 260).
52 Urdu signs, 5 signers, 5 repetitions, 1279 sequences, skeleton only. Sign
labels come from Table 2 of that paper. Cite it, and check its licence before
publishing anything built on it.

**Extended vocabulary (S53–S112).** 60 further signs recorded by the same
five signers (P1–P5), five takes each, 1,500 sequences, same keypoint format.
Raw keypoints go in `data/raw/PSL_Pose/` (git-ignored); convert into
`data/pose_ar/`. Labels for all **112 signs** are in `dataset/sign_labels.csv`.
In total: 2,779 sequences.

**Use `data/pose_ar/`, not `data/pose/`.** The older `data/pose/` has two
defects: S53–S112 are 1.78× too tall (16:9 video, with x and y normalised
separately), and about 4% of S1–S52 frames have no detected body and collapse
to a point. `data/pose_ar/` fixes both and is the default everywhere. It is
built from the raw S53–S112 files plus the already converted S1–S52 in
`data/pose/`, so keep that folder unless you have the raw S1–S52 files:

```
python -m pose.convert_psl_pose --src data/raw/PSL_Pose --aspect 16:9 --merge data/pose --out data/pose_ar
```

**The two sets still differ in tracking noise.** Lexicon clips of S1–S52 have
about 10× the jerk of S53–S112 (1.24 against 0.12). The cause is not known.
Details in [EVALUATION.md](EVALUATION.md), sections 4 and 5.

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
# v7, the current model; ~4 h on 4 CPU threads. Add --resume after an interruption.
python -m model.train_gan --iters 12000 --accel --mbstd --ms 1.0 --bone 3 --aug-raw --seed 0 --out checkpoints/gan_v7_s0.pt --history outputs/train_history_gan_v7_s0.json
python -m scripts.compare_v7
python -m pipeline.run --text "میں کل ڈاکٹر کے پاس جاؤں گا" --engine generative
```

| | |
| --- | --- |
| Sequences after filtering | 2,540 of 2,779 |
| Train / test clips | 2,022 (P1–P4) / 518 (P5) |
| Glosses | 112 |
| Clips per gloss (train) | ~18 |

Clip filter: the better-tracked hand must be detected in at least 40% of
frames, and the body in at least 50% (`model/data.py`). Many signs are one-handed and the other hand is
often out of frame, so requiring both hands would discard most of them.

**Results** (held-out signer P5, 5 samples per test clip; full table and
reading in [EVALUATION.md](EVALUATION.md)):

| Metric | v6b, shape-corrected | v7 seed 0 (current) | v7 seed 1 | Real P5 |
| --- | --- | --- | --- | --- |
| Classifier top-1 / top-5 on generated | 0.536 / 0.859 | 0.575 / 0.869 | 0.573 / 0.885 | 0.483 / 0.803 |
| DTW error (shoulder widths) | 0.170 | 0.169 | 0.169 | — |
| Diversity ratio | 0.91 | 0.90 | 0.89 | 1.0 |
| Face / torso speed ratio | 1.29 / 2.10 | 0.94 / 1.36 | 0.94 / 1.36 | 1.0 / 1.0 |
| Bone-length CV / wrist gap | 0.269 / 0.064 | 0.257 / 0.057 | 0.259 / 0.062 | 0.198 / 0.032 |

Accuracy above the real-P5 figure does not mean better than real signing: the
generator and the classifier share the same training signers. Results for v5
and v6 on the old data are not comparable with these.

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

Four assembly methods; three are compared here, on the 57 of 60 reference
sentences that have at least two signs to join,
against the isolated clips of the signs those sentences use. None of the
sentences uses an extended sign (S53–S112), so stitching between the two sets is
untested. Full table: `outputs/stitching_comparison.csv`.

| Method | Smoothing | Transition bone CV | Jerk | Hand travel |
| --- | --- | --- | --- | --- |
| concat | none | — | 1.159 | 181.0 |
| crossfade | none | 0.1275 | 0.985 | 181.0 |
| **bonespace** | none | **0.0695** | 1.020 | 182.6 |
| crossfade | one_euro | 0.1263 | 0.731 | 144.4 |
| **bonespace** | **one_euro** | **0.0610** | 0.757 | 146.0 |
| *real isolated clips* | — | *0.1664* | *1.245* | — |

### The headline result

**Bone-space interpolation reduces limb stretching in transitions by 45%**
against coordinate cross-fading (0.0695 vs 0.1275). Blending joint COORDINATES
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
the filter retains 74% of the jerk and 80% of the hand travel of the unfiltered
bone-space output. It was tuned on the 52-sign lexicon. **Report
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

**Motion clean-up** (`pose/polish.py`, `model/generate.py: sentence`). Raw GAN
output vibrates, so each sign is played at its typical real duration, low-passed
at 2.5 Hz, trimmed of its rest pose and joined in bone space; finger bones and
torso size are held constant. Vibration above 4 Hz in the 10 demo sentences
falls by 81% at the wrists and 84% in the fingers. On P5 conditions, classifier
top-1 is 0.580 before, 0.580 after the low-pass, and 0.535 with rigid fingers
as well (real P5 clips: 0.483; the torso step was not scored).

**Depth recovery** (`scripts/export_motion.py`, tested in
`tests/test_export_motion.py`). Body depth in the data is noise, so 3D is
rebuilt from geometry:
1. **Arm lengths** are fixed at their real-data values (upper 0.885, forearm
   0.855 shoulder widths, 98th percentile of real projected length). A
   segment whose 2D projection is shorter is placed at depth
   `sqrt(L² − d²)` toward the camera.
2. **Stretched segments** (2D longer than the real length, i.e. leftover GAN
   stretching) are shortened back, and the hand moves with them. This
   affects about 10% of arm segments in the demo sentences.
3. **A rest prior** keeps an arm in the body plane while its wrist is at hip
   height. From one view, a hanging arm and a forward-reaching arm can
   project identically.
4. **Face** points get fixed anatomical depths. **Hands** keep their own
   (usable) depth.

Recovered depth is smoothed at 1.5 Hz, because the square root turns tiny
changes in a nearly straight arm into large depth jumps. Arm length is therefore
nearly, not exactly, constant.

**Limitations, in order of how much they matter:**
- **It is a mannequin, not a character.** Bones are placed from positions,
  not driven by a rig, so there is no skin deformation. A rigged VRM
  character is step 6.
- **Fingers are only as good as the hand data.** In many new signs the
  non-dominant hand is rarely detected, and a never-detected hand collapses to
  a point and is hidden.
- **Finger shapes can be crumpled**, e.g. in DOCTOR. No metric here measures
  handshape directly.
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
python -m pipeline.run --text "میں کل ڈاکٹر کے پاس جاؤں گا" --engine generative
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
- Generated motion is cleaned up before display (`pose/polish.py`), so the demo
  and avatar look steadier than the raw GAN output scored in EVALUATION.md.
