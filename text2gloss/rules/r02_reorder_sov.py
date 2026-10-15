# -*- coding: utf-8 -*-
"""R02: enforce verb-final order.

Urdu is already SOV, so this rule usually fires only on fragments and on
sentences where auxiliary removal has left the verb non-final. PSL is likewise
predominantly verb-final, so the transformation is a normalisation rather than
a reordering. Reporting how rarely this rule fires is itself a finding: it is
evidence that Urdu is a structurally closer source language for PSL than
English is, which is worth a paragraph in the report.
"""
from .base import Rule


class ReorderSOV(Rule):
    name = "r02_reorder_sov"
    description = "Move the main verb to the end of the clause"

    def apply(self, tokens, ctx):
        verbs = [t for t in tokens if t.pos == "VERB"]
        if len(verbs) != 1:
            return tokens
        verb = verbs[0]
        if tokens[-1] is verb:
            return tokens
        rest = [t for t in tokens if t is not verb]
        return rest + [verb]
