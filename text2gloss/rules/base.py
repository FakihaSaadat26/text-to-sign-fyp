# -*- coding: utf-8 -*-
"""Rule interface and the GlossToken structure every rule operates on.

Design note for the report: each rule is an independent, named, testable unit
that transforms a list of GlossToken and records that it fired. This gives two
things a monolithic translator cannot: a per-rule error breakdown in the
evaluation chapter, and an ablation study obtained by disabling one rule at a
time without touching any other code.
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class GlossToken:
    gloss_id: str
    source_words: List[str] = field(default_factory=list)
    nmm: List[str] = field(default_factory=list)      # non-manual markers
    duration_hint: float = 1.0
    is_fingerspelled: bool = False
    rule_trace: List[str] = field(default_factory=list)
    pos: str = ""
    role: str = ""          # "", "time", "question", "negation", "number"
    in_inventory: bool = True   # False if no sign exists for this gloss

    def to_dict(self):
        return {
            "gloss_id": self.gloss_id,
            "source_words": self.source_words,
            "nmm": self.nmm,
            "duration_hint": self.duration_hint,
            "is_fingerspelled": self.is_fingerspelled,
            "rule_trace": self.rule_trace,
            "pos": self.pos,
            "role": self.role,
            "in_inventory": self.in_inventory,
        }


@dataclass
class Context:
    """Sentence-level state that rules read and write."""
    had_question_mark: bool = False
    tense: str = "present"        # present | past | future
    is_negated: bool = False
    is_wh_question: bool = False
    is_yn_question: bool = False
    needs_face_channel: bool = False
    # Set by translate(): a verb is present, no tense auxiliary was seen, and
    # the last verb carries an imperative ending (-و, -یں, -یے) or none.
    is_imperative: bool = False
    fired: List[str] = field(default_factory=list)


class Rule:
    name = "unnamed"
    description = ""

    def apply(self, tokens: List[GlossToken], ctx: Context) -> List[GlossToken]:
        raise NotImplementedError

    def __call__(self, tokens, ctx):
        before = [t.gloss_id for t in tokens]
        out = self.apply(tokens, ctx)
        after = [t.gloss_id for t in out]
        if before != after:
            ctx.fired.append(self.name)
            for t in out:
                if self.name not in t.rule_trace:
                    t.rule_trace.append(self.name)
        return out
