# -*- coding: utf-8 -*-
"""R08: attach non-manual markers.

Non-manual markers are grammatical in sign languages, not decoration: brow
position distinguishes a yes/no question from a statement, and a headshake
carries negation scope. They are emitted as tags on gloss tokens so that the
pose and video stages can drive facial keypoints from them.

Runs last so that it sees the final token order.
"""
from .base import Rule


class NMMTags(Rule):
    name = "r08_nmm_tags"
    description = "Attach brow and headshake markers"

    def apply(self, tokens, ctx):
        if not tokens:
            return tokens
        if ctx.is_wh_question:
            for t in tokens:
                if "BROW_DOWN" not in t.nmm:
                    t.nmm.append("BROW_DOWN")
            ctx.fired.append(self.name)
        elif ctx.is_yn_question:
            for t in tokens:
                if "BROW_UP" not in t.nmm:
                    t.nmm.append("BROW_UP")
            ctx.fired.append(self.name)
        if ctx.is_negated:
            for t in tokens:
                if t.role == "negation" or t.pos == "VERB":
                    if "HEADSHAKE" not in t.nmm:
                        t.nmm.append("HEADSHAKE")
            ctx.fired.append(self.name)
        tokens[-1].duration_hint = round(tokens[-1].duration_hint * 1.25, 3)
        return tokens
