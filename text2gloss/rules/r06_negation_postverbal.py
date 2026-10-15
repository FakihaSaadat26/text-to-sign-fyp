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
        # WLPSL has no negative sign. In sign languages a headshake alone is a
        # grammatical negator, so the marker is kept and the manual token
        # dropped. This is linguistically sound but UNRENDERABLE from this
        # dataset, which carries no face landmarks. Flag it loudly.
        ctx.needs_face_channel = True
        return [t for t in tokens if t.role != "negation"]
        rest = [t for t in tokens if t.role != "negation"]
        verb_idx = None
        for i, t in enumerate(rest):
            if t.pos == "VERB":
                verb_idx = i
        if verb_idx is None:
            return rest + negs
        return rest[: verb_idx + 1] + negs + rest[verb_idx + 1:]
