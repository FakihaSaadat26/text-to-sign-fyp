# -*- coding: utf-8 -*-
"""Gloss lexicon: Urdu surface form or stem -> gloss id.

Two lookup tables, deliberately kept separate:
  exact  matched against the full normalised token
  stem   matched against the output of morphology.analyse().stem

Keeping them apart resolves the ambiguity where one Urdu string is both a
standalone word and the stem of another word. For example سو is the numeral
"hundred" on its own but the stem of سونا "to sleep". Exact lookup catches the
numeral; stem lookup catches the verb; neither shadows the other.
"""
import csv
import os
from typing import Dict, Optional, Tuple

from . import urdu_norm

DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "dataset", "vocabulary.csv",
)


class Lexicon:
    def __init__(self, path: str = DEFAULT_PATH):
        self.path = path
        self.exact: Dict[str, str] = {}
        self.stem: Dict[str, str] = {}
        self.meta: Dict[str, dict] = {}
        self._load()

    def _load(self):
        with open(self.path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                surface = urdu_norm.normalise(row["surface"].strip())
                if not surface:
                    continue
                gid = row["gloss_id"].strip()
                table = self.exact if row["match_type"].strip() == "exact" else self.stem
                table[surface] = gid
                self.meta.setdefault(gid, {
                    "english": row.get("english", ""),
                    "pos": row.get("pos", ""),
                    "sign_id": row.get("sign_id", ""),
                    "verified": row.get("verified", "NO"),
                })

    def lookup(self, surface: str, stem: str, variants=None) -> Tuple[Optional[str], str]:
        """Return (gloss_id, how) where how is 'exact', 'stem', 'variant' or 'oov'.

        Exact match is tried first so that a standalone word is never shadowed
        by its being the stem of a different word.
        """
        if surface in self.exact:
            return self.exact[surface], "exact"
        if stem in self.stem:
            return self.stem[stem], "stem"
        if surface in self.stem:
            return self.stem[surface], "stem"
        for v in (variants or []):
            if v in self.stem:
                return self.stem[v], "variant"
            if v in self.exact:
                return self.exact[v], "variant"
        return None, "oov"

    def inventory(self):
        """Gloss ids that have a sign_id, i.e. that stage 2 can actually render."""
        return {g for g, m in self.meta.items() if m.get("sign_id")}

    def pos_of(self, gloss_id: str) -> str:
        return self.meta.get(gloss_id, {}).get("pos", "")

    def unmapped_signs(self):
        """Gloss ids with no sign_id assigned yet. Drives the coverage report."""
        return sorted(g for g, m in self.meta.items() if not m.get("sign_id"))

    def __len__(self):
        return len(set(list(self.exact.values()) + list(self.stem.values())))
