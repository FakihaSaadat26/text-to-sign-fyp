# -*- coding: utf-8 -*-
"""Tests for stage 1 with the extended vocabulary (S53-S112).

Each test pins one construction the 60 new signs made possible, or one
collision they introduced. Expected glosses are the system's intended output,
not interpreter-verified PSL.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from text2gloss.translate import Translator

t = Translator()
t9 = Translator(enabled_rules={"r09_imperative_subject_drop"})


def g(s): return t.gloss_string(s)


# --- pronouns ---------------------------------------------------------------

def test_first_person_pronoun():
    assert g("میں کل ڈاکٹر کے پاس جاؤں گا") == "TOMORROW I DOCTOR GO"

def test_meyn_still_postposition_after_noun():
    assert g("میں اسکول میں ہوں") == "SCHOOL I"

def test_we_and_today():
    assert g("ہم آج بازار جائیں گے") == "TODAY MARKET WE GO"

def test_third_person_and_possessive():
    assert g("وہ بیمار ہے") == "HE-SHE SICK"
    assert g("میری ماں استاد ہے") == "I MOTHER TEACHER"


# --- questions --------------------------------------------------------------

def test_wh_words_now_have_signs():
    for text, gloss in [("تم کیا کھاتے ہو؟", "YOU EAT WHAT"),
                        ("وہ کون ہے؟", "HE-SHE WHO"),
                        ("تم کیسے ہو؟", "YOU HOW")]:
        toks, ctx = t.translate(text)
        assert " ".join(x.gloss_id for x in toks) == gloss
        assert all(x.in_inventory for x in toks)
        assert "BROW_DOWN" in toks[0].nmm

def test_yes_no_particle_still_dropped():
    toks, ctx = t.translate("کیا تم مصروف ہو؟")
    assert [x.gloss_id for x in toks] == ["YOU", "BUSY"]
    assert ctx.is_yn_question

def test_clause_final_kya_is_did_not_what():
    assert g("میں نے کام کیا") == "I WORK"


# --- negation ---------------------------------------------------------------

def test_negation_after_verb_and_predicate():
    assert g("میں دودھ نہیں پیتا") == "I MILK DRINK NO"
    assert g("میں بیمار نہیں ہوں") == "I SICK NO"


# --- light verbs and GIVE ---------------------------------------------------

def test_give_is_kept_without_a_compound_host():
    assert g("مجھے کتاب دو") == "I BOOK GIVE"

def test_light_verb_absorbed_after_host():
    assert g("دستک دو") == "KNOCK"
    assert g("ہمیں دوائی کی ضرورت ہے") == "WE MEDICINE NEED"
    assert g("انتظار کرو") == "WAIT"


# --- multiword items --------------------------------------------------------

def test_ke_saath_is_signed_as_with():
    assert g("میں والد کے ساتھ مسجد گیا") == "MOSQUE I FATHER WITH GO"

def test_two_word_student():
    assert g("وہ طالب علم ہے") == "HE-SHE STUDENT"


# --- gaya: motion versus aspect ---------------------------------------------

def test_gaya_after_verb_is_aspect():
    assert g("میں بیمار ہو گیا") == "I SICK"
    assert g("وہ سو گیا") == "HE-SHE SLEEP"

def test_chala_gaya_is_go():
    assert g("وہ چلا گیا") == "HE-SHE GO"


# --- tense and kal ----------------------------------------------------------

def test_kal_dropped_in_past_tense():
    # no YESTERDAY sign; TOMORROW would invert the meaning
    assert g("کل میں ہسپتال گیا تھا") == "HOSPITAL I GO"
    assert g("کل میں اسکول گیا") == "SCHOOL I GO"

def test_kal_kept_in_future_tense():
    assert g("کل ڈاکٹر آئے گا") == "TOMORROW DOCTOR COME"

def test_new_time_words_fronted():
    assert g("صبح بارش ہوئی") == "MORNING RAIN"


# --- r09 (optional) ---------------------------------------------------------

def test_r09_off_by_default():
    assert g("تم کتاب پڑھو") == "YOU BOOK READ"

def test_r09_drops_you_only_in_imperatives():
    assert t9.gloss_string("تم کتاب پڑھو") == "BOOK READ"
    assert t9.gloss_string("تم کتاب پڑھتے ہو") == "YOU BOOK READ"
    assert t9.gloss_string("تم کب آؤ گے؟") == "FUTURE YOU COME WHEN"


# --- coverage ---------------------------------------------------------------

def test_every_new_sign_is_reachable():
    """All 60 new glosses appear in the lexicon with a sign id."""
    import csv
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "dataset", "sign_labels.csv"),
              encoding="utf-8-sig") as f:
        new = {r["gloss_id"] for r in csv.DictReader(f)
               if int(r["sign_id"][1:]) > 52}
    assert len(new) == 60
    assert new <= t.lex.inventory()
