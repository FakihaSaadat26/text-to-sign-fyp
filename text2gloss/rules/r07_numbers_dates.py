# -*- coding: utf-8 -*-
"""R07: expand numerals into number glosses.

Digits surviving normalisation are converted into NUM-n glosses. Numbers above
the lexicon's range are decomposed into digit sequences, which is how a signer
would fingerspell an unfamiliar figure such as a room or token number.
"""
from .base import Rule
from .base import GlossToken

DIRECT = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 100}


class NumbersDates(Rule):
    name = "r07_numbers_dates"
    description = "Convert digits into NUM glosses"

    def apply(self, tokens, ctx):
        out = []
        for t in tokens:
            if t.role != "number":
                out.append(t)
                continue
            raw = t.source_words[0]
            if not raw.isdigit():
                out.append(t)
                continue
            n = int(raw)
            if n in DIRECT:
                t.gloss_id = f"NUM-{n}"
                out.append(t)
            else:
                for ch in raw:
                    out.append(GlossToken(
                        gloss_id=f"NUM-{int(ch)}", source_words=[ch],
                        role="number", pos="NUM", is_fingerspelled=True,
                    ))
        return out
