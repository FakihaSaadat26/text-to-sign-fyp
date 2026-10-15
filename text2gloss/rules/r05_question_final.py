# -*- coding: utf-8 -*-
"""R05: sentence-final question words, with the matching non-manual marker.

Wh-questions in PSL place the question sign at the end and are accompanied by
furrowed brows across the whole utterance. Yes/no questions have no question
sign at all; they are marked by raised brows, which is why Urdu sentence-initial
کیا is dropped rather than translated.
"""
from .base import Rule


class QuestionFinal(Rule):
    name = "r05_question_final"
    description = "Move wh-words to the end and mark question type"

    def apply(self, tokens, ctx):
        qs = [t for t in tokens if t.role == "question"]
        if qs:
            ctx.is_wh_question = True
            rest = [t for t in tokens if t.role != "question"]
            return rest + qs
        if ctx.had_question_mark:
            ctx.is_yn_question = True
        return tokens
