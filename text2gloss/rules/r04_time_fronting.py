# -*- coding: utf-8 -*-
"""R04: front time reference, and re-express tense as a time sign.

PSL, like most sign languages, establishes a time frame at the start of the
utterance and then signs the rest in that frame. Two cases:
  1. An explicit time adverb exists (آج، کل، اب) -> move it to the front.
  2. No time adverb, but R01 recorded a past or future auxiliary -> insert the
     corresponding time gloss at the front.
Present tense inserts nothing, which is correct: the unmarked frame is present.

Note the کل ambiguity. Urdu کل means both yesterday and tomorrow; the tense
recorded by R01 disambiguates it. This is a good example to cite in the report
of why a morphology-aware pipeline beats naive word substitution.
"""
from .base import Rule
from .base import GlossToken

# The WLPSL inventory has FUTURE (S33) but no past-time sign at all. Past tense
# therefore cannot be expressed lexically and is dropped, which is a genuine
# expressive limitation of the sign set, not a bug. Report it.
TENSE_GLOSS = {"future": "FUTURE"}

# Glosses that carry time reference wherever they come from. جلدی and روزانہ
# arrive through the lexicon rather than the morphology time table, so without
# this set they would never be fronted.
TIME_GLOSSES = {"TOMORROW", "DAILY", "EARLY", "FUTURE",
                # extended vocabulary
                "TODAY", "NOW", "MORNING", "EVENING"}
KAL = "\u06A9\u0644"      # کل: yesterday OR tomorrow
AMBIGUOUS = {}


class TimeFronting(Rule):
    name = "r04_time_fronting"
    description = "Move time reference to the front; insert tense marker"

    def apply(self, tokens, ctx):
        for t in tokens:
            if t.gloss_id in AMBIGUOUS:
                t.gloss_id = AMBIGUOUS[t.gloss_id][ctx.tense]

        # کل with a past auxiliary means "yesterday". There is no sign for
        # it, and emitting TOMORROW would invert the meaning, so it is
        # dropped. The past tense itself is also unexpressed (see above).
        if ctx.tense == "past":
            tokens = [t for t in tokens
                      if not (t.gloss_id == "TOMORROW" and t.source_words == [KAL])]

        for t in tokens:
            if t.gloss_id in TIME_GLOSSES:
                t.role = "time"

        times = [t for t in tokens if t.role == "time"]
        if times:
            rest = [t for t in tokens if t.role != "time"]
            return times + rest

        # Do not insert a tense sign if the sentence already contains it
        # lexically (تم مستقبل میں... would otherwise emit FUTURE twice).
        if ctx.tense in TENSE_GLOSS and \
                TENSE_GLOSS[ctx.tense] not in {t.gloss_id for t in tokens}:
            marker = GlossToken(
                gloss_id=TENSE_GLOSS[ctx.tense],
                source_words=["<tense>"], role="time", pos="ADV",
            )
            return [marker] + tokens
        return tokens
