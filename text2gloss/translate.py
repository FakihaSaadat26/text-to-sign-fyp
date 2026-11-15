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
from .rules.r09_imperative_subject_drop import ImperativeSubjectDrop

KYA = urdu_norm.normalise("\u06A9\u06CC\u0627")        # کیا
# Imperative verb endings: -و (پڑھو), -یں (polite, پڑھیں), -یے (پڑھیے), or the
# bare stem. Only counted when no tense auxiliary is present.
IMPERATIVE_ENDINGS = {"", urdu_norm.normalise("\u0648"),
                      urdu_norm.normalise("\u06CC\u06BA"),
                      urdu_norm.normalise("\u06CC\u06D2")}


NE = urdu_norm.normalise("نے")               # ergative ne
PERF_YA = urdu_norm.normalise("یا")          # perfective -ya
CHALA = {urdu_norm.normalise(w) for w in               # chala / chali / chale
         ("چلا", "چلی", "چلے")}


def _only_aux_after(raw, i):
    """True if every token after position i is a tense auxiliary."""
    for t in raw[i + 1:]:
        if not morphology.analyse(t).aux_tense:
            return False
    return True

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

# Rules that exist but are off by default. r09 (drop YOU in imperatives) stays
# off: the extended vocabulary added I / WE / HE-SHE, but there is still no
# spatial indexing or eye gaze to show who is addressed, so dropping YOU loses
# information the avatar cannot recover. Turn it on with
# Translator(enabled_rules={"r09_imperative_subject_drop"}) once an
# interpreter confirms PSL drops it. Inserted before NMM tagging.
OPTIONAL_RULES = [ImperativeSubjectDrop()]


class Translator:
    def __init__(self, lexicon: Optional[Lexicon] = None,
                 disabled_rules: Optional[set] = None,
                 enabled_rules: Optional[set] = None):
        self.lex = lexicon or Lexicon()
        self.disabled = set(disabled_rules or ())
        extra = [r for r in OPTIONAL_RULES if r.name in set(enabled_rules or ())]
        rules = RULE_PIPELINE[:-1] + extra + RULE_PIPELINE[-1:]   # NMM last
        self.rules = [r for r in rules if r.name not in self.disabled]

    # -- stage 1a: text to raw tokens ----------------------------------------
    def _to_tokens(self, text: str):
        ctx = Context(had_question_mark=urdu_norm.has_question_mark(text))
        raw = urdu_norm.tokenise(text)
        raw = morphology.collapse_multiword_postpositions(raw)

        tokens: List[GlossToken] = []
        prev_is_noun = False
        prev_was_verb = False       # last content token was a verb / light verb
        had_aux = False
        last_verb_suffix = None     # ending stripped from the last verb
        for i, tok in enumerate(raw):
            # Compound postpositions that carry a sign of their own (کے ساتھ).
            if tok in morphology.MULTIWORD_GLOSS:
                tokens.append(GlossToken(
                    gloss_id=morphology.MULTIWORD_GLOSS[tok],
                    source_words=[tok], pos="ADV"))
                prev_is_noun = prev_was_verb = False
                continue

            # Only a preceding NOUN licenses the postposition reading of میں.
            # A time adverb or pronoun before it does not: in کل میں ڈاکٹر سے
            # ملوں گا the میں is still the pronoun "I".
            m = morphology.analyse(tok, prev_is_content=prev_is_noun)

            if m.is_postposition or " " in tok:
                # Ergative نے marks a perfective (past) clause, which can
                # never be an imperative: میں نے کام کیا.
                if tok == NE:
                    had_aux = True
                    if ctx.tense == "present":
                        ctx.tense = "past"
                continue                      # R01 handles these by omission
            if m.aux_tense:
                had_aux = True
                # An auxiliary closes a verb group, so a following گیا is
                # aspect: in بیمار ہو گیا, ہو is read as an auxiliary here.
                prev_was_verb = True
                if m.aux_tense in ("past", "future"):
                    ctx.tense = m.aux_tense
                continue
            # گیا after a verb is aspect (ہو گیا, سو گیا), not "go": past
            # tense only. The exception is چلا گیا "went away", where چلا
            # alone reads as WALK (or TURN-ON), but the pair means GO.
            if tok in morphology.GAYA and prev_was_verb:
                had_aux = True
                ctx.tense = "past"
                if (tokens and tokens[-1].gloss_id in ("TURN-ON", "WALK")
                        and tokens[-1].source_words[0] in CHALA):
                    tokens[-1].gloss_id = "GO"
                continue
            if m.is_negator:
                tokens.append(GlossToken(gloss_id="NO", source_words=[tok],
                                         role="negation", pos="PART"))
                continue
            if m.is_question_word:
                if tok == KYA:
                    # Sentence-initial کیا is a yes/no particle, not a wh-word.
                    if not tokens:
                        ctx.had_question_mark = True
                        continue
                    # Clause-final کیا with no question mark is the past of
                    # کرنا ("did"): میں نے کام کیا. Treat it as a light verb.
                    if not ctx.had_question_mark and _only_aux_after(raw, i):
                        prev_was_verb = True
                        last_verb_suffix = ""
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

            # Light verbs. After a compound host (دستک دو, کام کرو) they are
            # semantically empty and absorbed. With no host, دینا means GIVE;
            # the others (do, be, take) carry no sign and are dropped.
            variants = morphology.stem_variants(m.surface, m.stem)
            if (morphology.is_light_verb(m.surface, m.stem)
                    or any(v in morphology.LIGHT_VERB_STEMS for v in variants)):
                prev_was_verb = True
                last_verb_suffix = m.stripped[0] if m.stripped else ""
                if tokens and tokens[-1].gloss_id in morphology.LIGHT_VERB_HOSTS:
                    continue
                if (m.stem in morphology.GIVE_STEMS
                        or m.surface in morphology.GIVE_STEMS):
                    tokens.append(GlossToken(gloss_id="GIVE", source_words=[tok],
                                             pos="VERB"))
                prev_is_noun = False
                continue

            gid, how = self.lex.lookup(m.surface, m.stem, variants)
            if gid is None:
                tokens.extend(spell(tok))     # out of vocabulary -> fingerspell
                prev_is_noun = prev_was_verb = False
                continue
            pos = self.lex.pos_of(gid)
            tokens.append(GlossToken(gloss_id=gid, source_words=[tok], pos=pos))
            prev_is_noun = (pos == "NOUN")
            prev_was_verb = (pos == "VERB")
            if pos == "VERB":
                last_verb_suffix = m.stripped[0] if m.stripped else ""
                # A perfective main verb with no auxiliary is past tense:
                # گیا (went), آیا / کھایا (came / ate). Needed so that کل in
                # کل میں اسکول گیا reads as "yesterday", not TOMORROW.
                if (tok in morphology.GAYA or last_verb_suffix == PERF_YA) \
                        and ctx.tense == "present":
                    ctx.tense = "past"

        ctx.is_imperative = (
            last_verb_suffix in IMPERATIVE_ENDINGS and not had_aux
            and not ctx.had_question_mark
            and not any(t.role == "question" for t in tokens))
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
