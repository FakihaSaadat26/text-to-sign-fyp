# -*- coding: utf-8 -*-
"""R09: drop the addressee pronoun in imperatives.

Urdu imperatives frequently keep the subject pronoun (آپ لائن میں کھڑے ہوں).
PSL does not sign it: the addressee is identified by eye gaze and by directing
the sign toward the person, which is spatial rather than lexical. Keeping YOU
would produce a redundant sign that a signer would not make.

Detected heuristically by translate(): the last verb has an imperative
ending (-و, -یں, -یے or the bare stem) and there is no tense auxiliary and no
question. The earlier check (any sentence with YOU and a verb) also fired on
declaratives such as تم کتاب پڑھتے ہو and deleted their subject. Heuristic
rather than parsed, which is a limitation worth stating in the report.

OFF by default (translate.OPTIONAL_RULES): with no spatial indexing, dropping
YOU loses information the avatar cannot recover.
"""
from .base import Rule


class ImperativeSubjectDrop(Rule):
    name = "r09_imperative_subject_drop"
    description = "Remove the YOU pronoun in imperative clauses"

    def apply(self, tokens, ctx):
        if not ctx.is_imperative:
            return tokens
        gids = [t.gloss_id for t in tokens]
        if "I" in gids or "HE-SHE" in gids or "WE" in gids:
            return tokens
        if "YOU" not in gids:
            return tokens
        return [t for t in tokens if t.gloss_id != "YOU"]
