# -*- coding: utf-8 -*-
"""Fingerspelling fallback for out-of-vocabulary Urdu words.

Any word the lexicon cannot map is spelled letter by letter using the PSL
manual alphabet. In a 52-sign closed vocabulary this fires often, so the
fingerspelling rate is a headline coverage metric, not an edge case: it tells
you directly how much of your test input the sign inventory actually covers.

Names and places should always be fingerspelled even once the lexicon grows,
which is why this stays in the pipeline permanently.
"""
from typing import List

from .rules.base import GlossToken

# Urdu alphabet -> manual alphabet gloss id. Letters that share a handshape in
# PSL are mapped to the same gloss, which is why several entries repeat.
URDU_LETTERS = [
    "\u0627", "\u0628", "\u067E", "\u062A", "\u0679", "\u062B", "\u062C",
    "\u0686", "\u062D", "\u062E", "\u062F", "\u0688", "\u0630", "\u0631",
    "\u0691", "\u0632", "\u0698", "\u0633", "\u0634", "\u0635", "\u0636",
    "\u0637", "\u0638", "\u0639", "\u063A", "\u0641", "\u0642", "\u06A9",
    "\u06AF", "\u0644", "\u0645", "\u0646", "\u06BA", "\u0648", "\u06C1",
    "\u06BE", "\u06CC", "\u06D2",
]
LETTER_GLOSS = {ch: f"FS-{i:02d}" for i, ch in enumerate(URDU_LETTERS)}


def spell(word: str) -> List[GlossToken]:
    """Return one fingerspelled GlossToken per recognised letter."""
    out = []
    for ch in word:
        gid = LETTER_GLOSS.get(ch)
        if gid is None:
            continue
        out.append(GlossToken(
            gloss_id=gid,
            source_words=[ch],
            is_fingerspelled=True,
            duration_hint=0.45,
            pos="FS",
        ))
    if not out:
        out.append(GlossToken(gloss_id="UNKNOWN", source_words=[word],
                              is_fingerspelled=True, pos="FS"))
    return out


def fingerspell_rate(token_lists) -> float:
    total = sum(len(t) for t in token_lists)
    fs = sum(1 for toks in token_lists for t in toks if t.is_fingerspelled)
    return fs / total if total else 0.0
