# -*- coding: utf-8 -*-
"""Urdu -> PSL gloss. The public entry point for stage 1.

Pipeline inside this module:
    normalise -> tokenise -> morphological analysis -> lexicon lookup
             -> build GlossTokens -> run ordered rules -> emit

Everything upstream should call translate() and nothing else.
"""
from typing import List, Optional

from . import urdu_norm, morphology
from .lexicon import Lexicon
from .fingerspell import spell
from .rules.base import GlossToken, Context
from .rules.r01_drop_function_words import DropFunctionWords
from .rules.r02_reorder_sov import ReorderSOV
from .rules.r03_topic_comment import TopicComment
from .rules.r04_time_fronting import TimeFronting
from .rules.r05_question_final import QuestionFinal
from .rules.r06_negation_postverbal import NegationPostverbal
from .rules.r07_numbers_dates import NumbersDates
from .rules.r08_nmm_tags import NMMTags

# Order matters. Dropping runs first so later rules see a clean token list;
# NMM assignment runs last so it sees the final order.
RULE_PIPELINE = [
    DropFunctionWords(),
    NumbersDates(),
    TimeFronting(),
    ReorderSOV(),
    TopicComment(),
    QuestionFinal(),
    NegationPostverbal(),
    NMMTags(),
]

ALL_RULE_NAMES = [r.name for r in RULE_PIPELINE]


class Translator:
    def __init__(self, lexicon: Optional[Lexicon] = None,
                 disabled_rules: Optional[set] = None):
        self.lex = lexicon or Lexicon()
        self.disabled = set(disabled_rules or ())
        self.rules = [r for r in RULE_PIPELINE if r.name not in self.disabled]

    # -- stage 1a: text to raw tokens ----------------------------------------
    def _to_tokens(self, text: str):
        ctx = Context(had_question_mark=urdu_norm.has_question_mark(text))
        raw = urdu_norm.tokenise(text)
        raw = morphology.collapse_multiword_postpositions(raw)

        tokens: List[GlossToken] = []
        prev_is_noun = False
        for tok in raw:
            # Only a preceding NOUN licenses the postposition reading of میں.
            # A time adverb or pronoun before it does not: in کل میں ڈاکٹر سے
            # ملوں گا the میں is still the pronoun "I".
            m = morphology.analyse(tok, prev_is_content=prev_is_noun)

            if m.is_postposition or " " in tok:
                continue                      # R01 handles these by omission
            if m.aux_tense:
                if m.aux_tense in ("past", "future"):
                    ctx.tense = m.aux_tense
                continue
            if m.is_negator:
                tokens.append(GlossToken(gloss_id="NOT", source_words=[tok],
                                         role="negation", pos="PART"))
                continue
            if m.is_question_word:
                # Sentence-initial کیا is a yes/no particle, not a wh-word.
                if tok == "\u06A9\u06CC\u0627" and not tokens:
                    ctx.had_question_mark = True
                    continue
                tokens.append(GlossToken(
                    gloss_id=morphology.QUESTION_WORDS[tok],
                    source_words=[tok], role="question", pos="PRON"))
                continue
            if m.is_time_word:
                tokens.append(GlossToken(
                    gloss_id=morphology.TIME_WORDS[tok],
                    source_words=[tok], role="time", pos="ADV"))
                continue
            if urdu_norm.is_ascii_number(tok):
                tokens.append(GlossToken(gloss_id=f"NUM-{tok}", source_words=[tok],
                                         role="number", pos="NUM"))
                continue

            # Absorb the light verb of a compound predicate: if the previous
            # token already produced a gloss, کرنا/دینا/ہونا carry no meaning.
            variants = morphology.stem_variants(m.surface, m.stem)
            if tokens and (morphology.is_light_verb(m.surface, m.stem)
                           or any(v in morphology.LIGHT_VERB_STEMS
                                  for v in variants)):
                continue

            gid, how = self.lex.lookup(m.surface, m.stem, variants)
            if gid is None:
                tokens.extend(spell(tok))     # out of vocabulary -> fingerspell
                prev_is_noun = False
                continue
            pos = self.lex.pos_of(gid)
            tokens.append(GlossToken(gloss_id=gid, source_words=[tok], pos=pos))
            prev_is_noun = (pos == "NOUN")
        return tokens, ctx

    # -- stage 1b: apply grammar ---------------------------------------------
    def translate(self, text: str):
        tokens, ctx = self._to_tokens(text)
        for rule in self.rules:
            tokens = rule(tokens, ctx)
        # Final gate: a gloss with no sign cannot be rendered by stage 2, so it
        # is marked rather than silently passed downstream. Fingerspelled
        # tokens are exempt; they are rendered from the manual alphabet.
        inv = self.lex.inventory()
        for t in tokens:
            t.in_inventory = t.is_fingerspelled or t.gloss_id in inv
        return tokens, ctx

    def gloss_string(self, text: str) -> str:
        tokens, _ = self.translate(text)
        return " ".join(t.gloss_id for t in tokens)


_default = None


def translate(text: str):
    """Module-level convenience wrapper using a cached default Translator."""
    global _default
    if _default is None:
        _default = Translator()
    return _default.translate(text)


def gloss_string(text: str) -> str:
    global _default
    if _default is None:
        _default = Translator()
    return _default.gloss_string(text)
