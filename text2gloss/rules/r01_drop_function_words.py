# -*- coding: utf-8 -*-
"""R01: drop Urdu function words that PSL does not realise as separate signs.

Urdu marks case with postpositions (نے کو سے کا میں پر) and tense with
auxiliaries (ہے تھا گا). PSL expresses neither as a manual sign: case is carried
by spatial agreement and tense by a time sign or an established time frame.
Dropping them is therefore not information loss, provided the tense they carried
is recorded in the context for R04 to re-express.
"""
from .base import Rule


class DropFunctionWords(Rule):
    name = "r01_drop_function_words"
    description = "Remove postpositions and copula/auxiliary verbs"

    def apply(self, tokens, ctx):
        return [t for t in tokens if t.gloss_id not in ("_DROP_",)]
