# Sign labelling session

For each S*.gif in this folder, play the animation and ask the signer what sign it is.

Fill in `labelling_sheet.csv`:

- `urdu` — the Urdu word, as the signer says it
- `english` — the English equivalent
- `signer_confident` — yes / unsure / cannot tell
- `notes` — anything relevant: regional variant, two possible readings, sign looks incomplete

Rules for the session, which matter for the validity of everything downstream:

1. Do not suggest words. Show the animation and wait. A prompted label is not evidence.
2. Record `unsure` honestly. A guessed label will silently corrupt your lexicon and your evaluation set.
3. Rows marked LOW in `confidence_warning` have mostly missing hand data. Show them last, and do not be surprised if they are unnameable.
4. If possible, run the session with two signers independently and compare. Agreement between them is a number you can report; it is the inter-annotator agreement for your vocabulary.
