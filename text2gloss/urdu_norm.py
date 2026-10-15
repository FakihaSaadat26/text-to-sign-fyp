# -*- coding: utf-8 -*-
"""Urdu text normalisation and tokenisation.

Urdu text from the wild is inconsistent: Arabic vs Urdu Yeh/Kaf, optional
diacritics, Arabic-Indic vs Eastern-Arabic vs ASCII digits, zero-width joiners.
Every downstream module assumes text has passed through `normalise()` first.
"""
import re
import unicodedata

# --- character folding -------------------------------------------------------
# Arabic codepoints that have Urdu-preferred equivalents.
CHAR_MAP = {
    "\u064A": "\u06CC",  # Arabic Yeh          -> Farsi/Urdu Yeh
    "\u0649": "\u06CC",  # Alef Maksura        -> Urdu Yeh
    "\u0643": "\u06A9",  # Arabic Kaf          -> Keheh
    "\u0629": "\u06C1",  # Teh Marbuta         -> Heh Goal
    "\u0647": "\u06C1",  # Arabic Heh          -> Heh Goal
    "\u06C3": "\u06C1",
    "\u0624": "\u0648",  # Waw with hamza      -> Waw
    "\u0626": "\u06CC",  # Yeh with hamza      -> Yeh
    "\u200B": "",        # zero-width space
    "\u200C": "",        # ZWNJ
    "\u200D": "",        # ZWJ
    "\u200E": "",
    "\u200F": "",
    "\uFEFF": "",
}

# Urdu diacritics (harakat) carry no information for gloss lookup.
DIACRITICS = re.compile(
    "[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]"  # tanween..superscript alef, tatweel
)

# Eastern Arabic-Indic (Urdu) digits and Arabic-Indic digits -> ASCII
DIGIT_MAP = {}
for i, ch in enumerate("\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9"):
    DIGIT_MAP[ch] = str(i)
for i, ch in enumerate("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"):
    DIGIT_MAP[ch] = str(i)

PUNCT = "\u060C\u061B\u061F\u06D4.,;:!?\u2018\u2019\u201C\u201D\"'()[]{}\u2014\u2013-"
PUNCT_RE = re.compile("[" + re.escape(PUNCT) + "]")

# Sentence-final question mark, Urdu and ASCII. Detected BEFORE punctuation strip.
QUESTION_RE = re.compile("[\u061F?]\\s*$")


def normalise(text: str) -> str:
    """Fold characters, strip diacritics, unify digits, collapse whitespace."""
    text = unicodedata.normalize("NFC", text)
    for src, dst in CHAR_MAP.items():
        text = text.replace(src, dst)
    text = DIACRITICS.sub("", text)
    for src, dst in DIGIT_MAP.items():
        text = text.replace(src, dst)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def has_question_mark(text: str) -> bool:
    return bool(QUESTION_RE.search(text.strip()))


def strip_punctuation(text: str) -> str:
    return re.sub(r"\s+", " ", PUNCT_RE.sub(" ", text)).strip()


def tokenise(text: str):
    """Whitespace tokenisation after normalisation and punctuation removal.

    Urdu is space-delimited, so this is adequate. Compound postpositions
    ("کے لیے", "کی طرف") are handled later by the multiword pass in lexicon.py,
    not here, so that token offsets stay simple.
    """
    text = strip_punctuation(normalise(text))
    return [t for t in text.split(" ") if t]


def is_ascii_number(tok: str) -> bool:
    return tok.isdigit()
