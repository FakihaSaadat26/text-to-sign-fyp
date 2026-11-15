# -*- coding: utf-8 -*-
"""R03: topic-comment restructuring.

Sign languages commonly establish a location or a topic first, then comment on
it. Where the sentence contains a place noun together with a pronominal subject,
the place is fronted so that the signing space is set up before the predicate.
Conservative by design: it fires only when both conditions hold, because
over-eager topicalisation produces unnatural output and is hard to justify to
an examiner.
"""
from .base import Rule

PLACE_GLOSSES = {"HOME", "BANK", "DOOR",
                 # extended vocabulary
                 "SCHOOL", "HOSPITAL", "MARKET", "MOSQUE", "OFFICE"}


class TopicComment(Rule):
    name = "r03_topic_comment"
    description = "Front a place noun to establish the topic"

    def apply(self, tokens, ctx):
        if len(tokens) < 2:
            return tokens
        has_subject = any(t.pos in ("PRON", "NOUN") for t in tokens)
        places = [t for t in tokens if t.gloss_id in PLACE_GLOSSES]
        if not (has_subject and len(places) == 1):
            return tokens
        place = places[0]
        # The time frame is established before anything else, so topicalisation
        # inserts after any leading time tokens rather than ahead of them.
        lead = 0
        while lead < len(tokens) and tokens[lead].role == "time":
            lead += 1
        if tokens[lead:lead + 1] == [place]:
            return tokens
        rest = [t for t in tokens if t is not place]
        place.role = "topic"
        return rest[:lead] + [place] + rest[lead:]
