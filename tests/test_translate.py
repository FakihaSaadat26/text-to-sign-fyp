# -*- coding: utf-8 -*-
"""Tests for stage 1 against the 52-sign WLPSL inventory."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from text2gloss.translate import Translator

t = Translator()

def g(s): return t.gloss_string(s)

def test_topic_fronting_and_verb_final():
    assert g("والد گھر آئے") == "HOME FATHER COME"

def test_time_fronting_from_lexicon():
    # جلدی reaches the rule through the lexicon, not the morphology time table
    assert g("تم جلدی آؤ").startswith("EARLY")

def test_future_auxiliary_becomes_time_sign():
    assert g("تم پاس کرو گے") == "FUTURE YOU PASS"

def test_future_not_duplicated_when_lexical():
    assert g("تم کل آؤ گے").count("FUTURE") == 0

def test_light_verb_absorbed():
    # بند کرنا is one sign; کرو must not be fingerspelled
    assert g("دروازہ بند کرو") == "DOOR TURN-OFF"
    assert g("والد اجازت دیں گے") == "FUTURE FATHER ALLOW"

def test_copula_dropped():
    assert g("بھائی خوش ہے") == "BROTHER HAPPY"

def test_negation_signed_after_verb():
    # The extended vocabulary has NO (S68): signed after the predicate, with
    # the headshake still attached for the face channel
    toks, ctx = t.translate("بچہ نہیں سوتا")
    assert [x.gloss_id for x in toks] == ["CHILD", "SLEEP", "NO"]
    assert ctx.is_negated and all(x.in_inventory for x in toks)
    assert "HEADSHAKE" in toks[-1].nmm

def test_question_word_has_no_sign():
    toks, _ = t.translate("ڈاکٹر کہاں ہے؟")
    where = [x for x in toks if x.gloss_id == "WHERE"]
    assert where and not where[0].in_inventory

def test_oov_is_fingerspelled():
    toks, _ = t.translate("زقموں")
    assert all(x.is_fingerspelled for x in toks)

def test_postposition_meyn_dropped_after_noun():
    assert "FS" not in g("تم گھر میں آؤ")
