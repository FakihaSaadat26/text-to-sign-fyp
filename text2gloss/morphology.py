# -*- coding: utf-8 -*-
"""Lightweight Urdu morphology.

Purpose: reduce an inflected surface form to something the gloss lexicon can
match, and report what was stripped, because the stripped material carries the
grammatical information PSL expresses through separate signs and non-manual
markers (tense, number, negation scope).

This is deliberately a rule-based suffix stripper, not a statistical lemmatiser.
With a 52-sign closed vocabulary, precision matters far more than coverage, and
a stripper is inspectable and debuggable by the team. If you later add Stanza's
Urdu model, keep this as the fallback and compare the two in the report.
"""
from dataclasses import dataclass, field
from typing import List

# --- verb inflection ---------------------------------------------------------
# Urdu verbs inflect for gender, number and aspect. The infinitive ends in -نا.
# Common finite endings, longest first so that greedy stripping is correct.
VERB_SUFFIXES = [
    "\u06CC\u06BA\u06AF\u06CC",   # یںگی
    "\u06CC\u06BA\u06AF\u06D2",   # یںگے
    "\u0648\u06BA\u06AF\u0627",   # وںگا
    "\u0648\u06BA\u06AF\u06CC",   # وںگی
    "\u062A\u06CC\u06BA",          # تیں
    "\u062A\u06D2",                # تے
    "\u062A\u06CC",                # تی
    "\u062A\u0627",                # تا
    "\u0646\u0627",                # نا  (infinitive)
    "\u0646\u06D2",                # نے
    "\u0646\u06CC",                # نی
    "\u06CC\u06BA",                # یں
    "\u0648\u06BA",                # وں
    "\u06D2",                      # ے
    "\u06CC\u0627",                # یا
    "\u06A9\u0631",                # کر (conjunctive participle)
    "\u0627",                      # ا
    "\u06CC",                      # ی
    "\u0648",                      # و
]

# Future-tense auxiliaries: separate tokens in Urdu orthography.
FUTURE_AUX = {"\u06AF\u0627", "\u06AF\u06CC", "\u06AF\u06D2"}          # گا گی گے
# Past auxiliaries.
PAST_AUX = {"\u062A\u06BE\u0627", "\u062A\u06BE\u06CC",
            "\u062A\u06BE\u06D2", "\u062A\u06BE\u06CC\u06BA"}          # تھا تھی تھے تھیں
# Present copula / auxiliaries.
PRESENT_AUX = {"\u06C1\u06D2", "\u06C1\u06CC\u06BA", "\u06C1\u0648\u06BA",
               "\u06C1\u0648", "\u06C1\u0648\u062A\u0627",
               "\u06C1\u0648\u062A\u06CC", "\u06C1\u0648\u062A\u06D2"}  # ہے ہیں ہوں ہو ...

# Perfective marker often written separately.
PERF_AUX = {"\u0686\u06A9\u0627", "\u0686\u06A9\u06CC", "\u0686\u06A9\u06D2",
            "\u0631\u06C1\u0627", "\u0631\u06C1\u06CC", "\u0631\u06C1\u06D2"}  # چکا رہا ...

# --- noun inflection ---------------------------------------------------------
# Oblique/plural endings. Applied only if the stem stays >= 2 characters.
NOUN_SUFFIXES = [
    "\u0648\u06BA",   # وں  oblique plural
    "\u06CC\u0627\u06BA",  # یاں plural
    "\u06D2",          # ے   oblique / plural
    "\u06CC\u06BA",   # یں  plural
    "\u0627\u06BA",   # اں  plural
]

# --- postpositions and function words ---------------------------------------
AMBIGUOUS_POSTPOSITION = {"\u0645\u06CC\u06BA"}  # میں: pronoun "I" or postposition "in"

POSTPOSITIONS = {
    "\u0646\u06D2",          # نے   ergative
    "\u06A9\u0648",          # کو   accusative/dative
    "\u0633\u06D2",          # سے   instrumental/ablative
    "\u06A9\u0627", "\u06A9\u06CC", "\u06A9\u06D2",  # کا کی کے genitive
    "\u067E\u0631",          # پر   on
    "\u062A\u06A9",          # تک   until
    "\u06A9\u06CC\u0644\u06CC\u06D2",  # کیلیے
}

MULTIWORD_POSTPOSITIONS = [
    ("\u06A9\u06D2", "\u0644\u06CC\u06D2"),      # کے لیے
    ("\u06A9\u06D2", "\u0633\u0627\u062A\u06BE"),  # کے ساتھ
    ("\u06A9\u06CC", "\u0637\u0631\u0641"),        # کی طرف
    ("\u06A9\u06D2", "\u067E\u0627\u0633"),        # کے پاس
    ("\u06A9\u06D2", "\u0628\u0639\u062F"),        # کے بعد
    ("\u06A9\u06D2", "\u067E\u06C1\u0644\u06D2"),  # کے پہلے
]

NEGATORS = {"\u0646\u06C1\u06CC\u06BA", "\u0646\u06C1", "\u0645\u062A", "\u0646\u0627"}  # نہیں نہ مت نا

QUESTION_WORDS = {
    "\u06A9\u06CC\u0627": "WHAT",        # کیا
    "\u06A9\u0648\u0646": "WHO",          # کون
    "\u06A9\u06C1\u0627\u06BA": "WHERE",  # کہاں
    "\u06A9\u0628": "WHEN",               # کب
    "\u06A9\u06CC\u0648\u06BA": "WHY",    # کیوں
    "\u06A9\u06CC\u0633\u06D2": "HOW",    # کیسے
    "\u06A9\u062A\u0646\u0627": "HOW-MUCH",   # کتنا
    "\u06A9\u062A\u0646\u06CC": "HOW-MUCH",
    "\u06A9\u062A\u0646\u06D2": "HOW-MUCH",
    "\u06A9\u0648\u0646\u0633\u0627": "WHICH",  # کونسا
}

# Time adverbs, which PSL fronts. Only words with a sign: the extended
# vocabulary (S53-S112) added TODAY, NOW, MORNING and EVENING. There is still
# no past-time sign, so کل in a past-tense sentence is dropped by R04 rather
# than mistranslated as TOMORROW.
TIME_WORDS = {
    "\u06A9\u0644": "TOMORROW",          # کل
    "\u0622\u062C": "TODAY",             # آج
    "\u0627\u0628": "NOW",               # اب
    "\u0627\u0628\u06BE\u06CC": "NOW",  # ابھی
    "\u0635\u0628\u062D": "MORNING",     # صبح
    "\u0634\u0627\u0645": "EVENING",     # شام
}

# Multiword postpositions that now carry a sign of their own. کے ساتھ was
# dropped like any postposition until WITH (S83) existed.
MULTIWORD_GLOSS = {
    "\u06A9\u06D2 \u0633\u0627\u062A\u06BE": "WITH",   # کے ساتھ
}

# Two-word lexical items, joined before lookup. Urdu also writes طالبعلم as
# one word, so the joined form is the one the lexicon stores.
MULTIWORD_WORDS = {
    ("\u0637\u0627\u0644\u0628", "\u0639\u0644\u0645"):
        "\u0637\u0627\u0644\u0628\u0639\u0644\u0645",   # طالب علم
}

# Past forms of جانا. After a verb they are aspect ("ہو گیا" became, "سو گیا"
# fell asleep), not motion, and only mark past tense.
GAYA = {"\u06AF\u06CC\u0627", "\u06AF\u06CC\u06CC",
        "\u06AF\u06CC\u06D2"}                              # گیا گیی گیے (normalised)


@dataclass
class Morph:
    """What the stripper found for one token."""
    surface: str
    stem: str
    stripped: List[str] = field(default_factory=list)
    is_postposition: bool = False
    is_negator: bool = False
    is_question_word: bool = False
    is_time_word: bool = False
    aux_tense: str = ""          # "", "past", "future", "present"


def _strip_longest(tok: str, suffixes, min_stem=2):
    for suf in suffixes:
        if tok.endswith(suf) and len(tok) - len(suf) >= min_stem:
            return tok[: -len(suf)], suf
    return tok, ""


def analyse(tok: str, prev_is_content: bool = False) -> Morph:
    """Classify one normalised token and recover a candidate stem.

    `prev_is_content` disambiguates میں, which is the first-person pronoun "I"
    utterance-initially but the locative postposition "in" after a noun. Urdu
    orthography does not distinguish them, so position is the only cue available
    without a full parser. This single ambiguity accounts for a large share of
    early translation errors, so it is worth naming in the report.
    """
    m = Morph(surface=tok, stem=tok)

    if tok in AMBIGUOUS_POSTPOSITION:
        if prev_is_content:
            m.is_postposition = True
        return m

    if tok in POSTPOSITIONS:
        m.is_postposition = True
        return m
    if tok in NEGATORS:
        m.is_negator = True
        return m
    if tok in QUESTION_WORDS:
        m.is_question_word = True
        return m
    if tok in TIME_WORDS:
        m.is_time_word = True
        return m
    if tok in PAST_AUX:
        m.aux_tense = "past"
        return m
    if tok in FUTURE_AUX:
        m.aux_tense = "future"
        return m
    if tok in PRESENT_AUX:
        m.aux_tense = "present"
        return m
    if tok in PERF_AUX:
        m.aux_tense = "past"
        return m

    stem, suf = _strip_longest(tok, VERB_SUFFIXES, min_stem=1)
    if suf:
        m.stem, m.stripped = stem, [suf]
        return m
    stem, suf = _strip_longest(tok, NOUN_SUFFIXES)
    if suf:
        m.stem, m.stripped = stem, [suf]
    return m


def collapse_multiword_postpositions(tokens: List[str]) -> List[str]:
    """Join compound postpositions (with a space) and two-word lexical items
    (without one), so each is a single token downstream."""
    out, i = [], 0
    while i < len(tokens):
        pair = tuple(tokens[i:i + 2])
        if pair in MULTIWORD_WORDS:
            out.append(MULTIWORD_WORDS[pair])
            i += 2
        elif i + 1 < len(tokens) and pair in MULTIWORD_POSTPOSITIONS:
            out.append(tokens[i] + " " + tokens[i + 1])
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


def stem_variants(tok: str, stem: str):
    """Candidate stems to try against the lexicon, most specific first.

    Urdu verb inflection inserts a hamza carrier before vowel-initial endings
    (جانا -> جائیں), so stripping the ending leaves جائ rather than جا. Rather
    than enumerate every inflected form, generate a short cascade of plausible
    roots and let the lexicon decide.
    """
    cands = [stem, tok]
    for base in (stem, tok):
        b = base
        for trailing in ("\u0626", "\u06CC", "\u06D2", "\u0627", "\u0648"):
            if b.endswith(trailing) and len(b) > 1:
                cands.append(b[:-1])
        if b.endswith("\u0626") and len(b) > 1:
            cands.append(b[:-1] + "\u0627")
    for c in list(cands):
        if 1 <= len(c) <= 4:
            cands.append(c + "\u06D2")   # ے
            cands.append(c + "\u0627")   # ا
    seen, out = set(), []
    for c in cands:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


# Urdu light verbs. Six of the 52 WLPSL signs are compound verbs whose meaning
# sits in the noun and whose verb is semantically empty: اجازت دینا (allow),
# تعریف کرنا (appreciate), ناکام ہونا (fail), دستک دینا (knock), پاس کرنا
# (pass), بند کرنا (turn off). The light verb must be absorbed, or it is
# fingerspelled letter by letter and wrecks the output.
LIGHT_VERB_STEMS = {
    "\u06A9\u0631",   # کر  do
    "\u062F\u06D2",   # دے  give
    "\u06C1\u0648",   # ہو  be
    "\u0644\u06D2",   # لے  take
    "\u06A9\u06CC",   # کی  (inflected کرنا)
    "\u062F\u06CC",   # دی
}


def is_light_verb(surface: str, stem: str) -> bool:
    return stem in LIGHT_VERB_STEMS or surface in LIGHT_VERB_STEMS


# Glosses that head a compound predicate, so a following light verb is empty.
# Absorption used to fire after ANY gloss, which was harmless while no light
# verb had a sign of its own. GIVE (S77) is دینا, the same verb as the light
# verb in دستک دینا: کتاب دو must keep it (BOOK GIVE), دستک دو must not.
LIGHT_VERB_HOSTS = {
    "ALLOW", "APPRECIATE", "FAIL", "KNOCK", "PASS", "TURN-OFF", "ORDER",
    "TRY", "START", "USE", "REST", "WORK", "HELP", "WAIT", "NEED",
}

# A light verb with no host: دے/دی/دو mean "give"; the rest (do, be, take)
# carry no sign and are dropped rather than fingerspelled.
GIVE_STEMS = {"\u062F\u06D2", "\u062F\u06CC", "\u062F"}      # دے دی د(و)


def _normalise_tables():
    """Fold every table key the way urdu_norm folds input text.

    Input tokens are normalised (e.g. ئ -> ی) before they reach this module,
    so a key typed with a hamza would never match. Normalise once at import.
    """
    from . import urdu_norm as un
    n = un.normalise
    for name in ("QUESTION_WORDS", "TIME_WORDS", "MULTIWORD_GLOSS"):
        tbl = globals()[name]
        globals()[name] = {n(k): v for k, v in tbl.items()}
    globals()["MULTIWORD_WORDS"] = {
        (n(a), n(b)): n(v) for (a, b), v in MULTIWORD_WORDS.items()}
    for name in ("NEGATORS", "POSTPOSITIONS", "GAYA", "LIGHT_VERB_STEMS",
                 "GIVE_STEMS", "FUTURE_AUX", "PAST_AUX", "PRESENT_AUX",
                 "PERF_AUX", "AMBIGUOUS_POSTPOSITION"):
        globals()[name] = {n(k) for k in globals()[name]}
    globals()["MULTIWORD_POSTPOSITIONS"] = [
        (n(a), n(b)) for a, b in MULTIWORD_POSTPOSITIONS]


_normalise_tables()
