# -*- coding: utf-8 -*-
"""R06: negation follows the verb.

Urdu places نہیں before the verb; PSL places the negative sign after the
predicate, accompanied by a headshake spanning the negated constituent. The
headshake is attached by R08, not here, so that all non-manual assignment lives
in one place.
"""
from .base import Rule


class NegationPostverbal(Rule):
    name = "r06_negation_postverbal"
    description = "Move the negator after the verb"

    def apply(self, tokens, ctx):
        negs = [t for t in tokens if t.role == "negation"]
        if not negs:
            return tokens
        ctx.is_negated = True
        # WLPSL had no negative sign, so this rule used to drop the manual
        # token and leave negation to a headshake the pose data cannot render.
        # The extended vocabulary has NO (S68): it is now signed after the
        # predicate, and R08 still adds the headshake for the face channel.
        rest = [t for t in tokens if t.role != "negation"]
        verb_idx = None
        for i, t in enumerate(rest):
            if t.pos == "VERB":
                verb_idx = i
        if verb_idx is None:
            return rest + negs
        return rest[: verb_idx + 1] + negs + rest[verb_idx + 1:]
