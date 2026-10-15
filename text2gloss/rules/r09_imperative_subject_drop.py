# -*- coding: utf-8 -*-
"""R09: drop the addressee pronoun in imperatives.

Urdu imperatives frequently keep the subject pronoun (آپ لائن میں کھڑے ہوں).
PSL does not sign it: the addressee is identified by eye gaze and by directing
the sign toward the person, which is spatial rather than lexical. Keeping YOU
would produce a redundant sign that a signer would not make.

Detected heuristically: no question, no explicit first- or third-person subject,
and the sentence has a verb. Heuristic rather than parsed, which is a limitation
worth stating in the report.
"""
from .base import Rule


class ImperativeSubjectDrop(Rule):
    name = "r09_imperative_subject_drop"
    description = "Remove the YOU pronoun in imperative clauses"

    def apply(self, tokens, ctx):
        if ctx.is_wh_question or ctx.is_yn_question or ctx.had_question_mark:
            return tokens
        if not any(t.pos == "VERB" for t in tokens):
            return tokens
        gids = [t.gloss_id for t in tokens]
        if "I" in gids or "HE-SHE" in gids or "WE" in gids:
            return tokens
        if "YOU" not in gids:
            return tokens
        return [t for t in tokens if t.gloss_id != "YOU"]
